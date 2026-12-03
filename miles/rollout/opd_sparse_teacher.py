"""Teacher rows for ``--loss-type sparse_reverse_kl``, as the ``--custom-rm-path`` reward function.

``sample.metadata["opd_calls"]`` lists the native student calls as ``[call_index, start, end]``: call ``call_index``
(counted from 0 over the input sample's calls) generated ``tokens[start:end]``, and together these spans are exactly the
sample's loss-mask ones. Each call is one prefill of ``tokens[:end]`` on the teacher at ``--rm-url``, or, for an
attempt with an odd source index, on its replica at ``--opd-teacher-replica-url`` if set: an SGLang patched by the
rollout pipeline's ``tools/vollbestand_logits/prefix-runtime.py``, which returns for every target its Top-512 logprobs,
the logprobs of the special IDs and, in their repeated last slot, the logprob of the rest of the vocabulary.
The rows land on the sample in loss-mask order and the reward is 0: the trainer distills against the rows. Every
answered request logs one ``opd_teacher_call {json}`` line. A request the teacher answers with a 4xx, such as one
longer than its context, logs one ``opd_teacher_rejection {json}`` line and fails its whole attempt, whose chains then
stay in the batch as short rows without targets (``drop_targets``); a 5xx, a timeout or a lost connection is retried
and, once the tries are spent, fails the rollout, as does an answer or a chain that breaks the rows' contract.
"""

import asyncio
import base64
import functools
import json
import logging
import time
from argparse import Namespace
from typing import Any

import aiohttp
import numpy as np
import orjson

from miles.backends.training_utils.loss.hub.sparse_reverse_kl import SPECIAL_IDS, TOP_K
from miles.rollout.on_policy_distillation import _teacher_url_for_sample
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.retry_utils import NonRetryableError, retry
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# the patched teacher reads the repeated first special ID as the tail
TAIL_SLOT = [*SPECIAL_IDS, SPECIAL_IDS[0]]
EMPTY_ROWS = (
    np.empty((0, TOP_K), np.int32),
    np.empty((0, TOP_K), np.float32),
    np.empty((0, len(TAIL_SLOT)), np.float32),
)
# tries of a request that meets a 5xx, a timeout or a lost connection
TEACHER_TRIES = 6


class SparseTeacherConfig(BaseConfig):
    opd_teacher_replica_url: A[
        str | None,
        Arg(
            help=(
                "A replica of the teacher at --rm-url, as its full /generate URL: it scores the attempts with an odd "
                "source index, every call and try of an attempt on one teacher, each teacher with "
                "--opd-teacher-concurrency attempts at once."
            )
        ),
    ] = None


@functools.cache
def _teacher_slots(url: str, concurrency: int) -> asyncio.Semaphore:
    """This process's attempts scored at once on the teacher at ``url``; an attempt's calls go one after another, so
    each reuses the previous one's prefix."""
    return asyncio.Semaphore(concurrency)


async def reward_func(args: Namespace, sample: Sample | list[Sample], **kwargs: Any) -> float | list[float]:
    # the samples one generate call returns arrive together: the chains of one attempt
    chains = sample if isinstance(sample, list) else [sample]
    try:
        # one teacher scores all chains and tries of an attempt; a replica, if any, the odd source indices
        replica = args.opd_teacher_replica_url
        odd = chains[0].lineage.source_sample_index % 2
        url = replica if replica and odd else _teacher_url_for_sample(args, chains[0])
        async with _teacher_slots(url, args.opd_teacher_concurrency):
            for chain in chains:
                if not await _score_chain(args, chain, url):
                    # a teacher 4xx is a technical failure of the whole attempt: none of its chains trains
                    for chain in chains:
                        drop_targets(chain)
                    break
    except NonRetryableError:
        raise
    except Exception as error:
        # a broken contract breaks every later attempt the same way: the rollout loop ends the run only on a
        # NonRetryableError, and draws replacements on any other error
        attempt = chains[0].lineage.source_sample_index
        raise NonRetryableError(f"attempt {attempt}: {type(error).__name__}: {error}") from error
    return [0.0] * len(chains) if isinstance(sample, list) else 0.0


reward_func.config_class = SparseTeacherConfig


def drop_targets(sample: Sample) -> None:
    """Keeps ``sample`` in the batch as a short row without targets or teacher rows: its attempt still counts toward
    the rollout's one update, and it trains nothing."""
    sample.tokens, sample.response, sample.response_length, sample.loss_mask = [0, 0], "", 1, [0]
    sample.metadata = {**sample.metadata, "opd_calls": []}
    sample.status, sample.remove_sample = Sample.Status.FAILED, True
    sample.teacher_top_ids, sample.teacher_top_log_probs, sample.teacher_extra_log_probs = EMPTY_ROWS


async def _score_chain(args: Namespace, sample: Sample, url: str) -> bool:
    """Sets the sample's teacher rows in loss-mask order; False if the teacher rejects a call with a 4xx."""
    prompt_length = len(sample.tokens) - sample.response_length
    targets = [prompt_length + j for j, mask in enumerate(sample.loss_mask) if mask]
    calls = sample.metadata["opd_calls"]
    if [p for _, start, end in calls for p in range(start, end)] != targets:
        raise ValueError(f"attempt {sample.lineage.source_sample_index}: its calls' tokens are not its loss-mask ones")

    rows = [EMPTY_ROWS]
    for call in calls:
        if (call_rows := await _score_call(args, sample, url, *call)) is None:
            return False
        rows.append(call_rows)
    sample.teacher_top_ids, sample.teacher_top_log_probs, sample.teacher_extra_log_probs = (
        np.concatenate(column) for column in zip(*rows, strict=True)
    )
    return True


async def _score_call(
    args: Namespace, sample: Sample, url: str, call_index: int, start: int, end: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The teacher rows of the targets ``tokens[start:end]``: Top-512 IDs and logprobs, special and tail logprobs;
    None if the teacher rejects the call with a 4xx."""
    attempt = sample.lineage.source_sample_index
    tokens = sample.tokens[:end]
    payload = {
        "input_ids": tokens,
        "sampling_params": {"max_new_tokens": 0, "temperature": 1.0, "top_p": 1.0},
        "return_logprob": True,
        # the distribution predicting target p comes from input position p - 1
        "logprob_start_len": start - 1,
        "top_logprobs_num": TOP_K,
        "token_ids_logprob": TAIL_SLOT,
        "return_flat_raw_top_logprobs": True,
        "return_flat_raw_top_logprobs_b64": True,
        # one prefix cache namespace per attempt
        "cache_salt": str(attempt),
    }
    timeout = aiohttp.ClientTimeout(total=args.sglang_router_request_timeout_secs)

    async def request(_try: int) -> tuple[aiohttp.ClientResponse, bytes, float, float, float]:
        t_send = time.time()
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                url,
                data=orjson.dumps(payload),
                headers={"Content-Type": "application/json"},
            ) as response:
                t_headers = time.time()
                body = await response.read()
                # a 5xx is retried, a 4xx is the request's own
                if response.status >= 500:
                    response.raise_for_status()
                return response, body, t_send, t_headers, time.time()

    try:
        response, body, t_send, t_headers, t_done = await retry(request, max_attempts=TEACHER_TRIES)
    except Exception as error:
        # the teacher fails, not the attempt: the rollout loop ends the run only on a NonRetryableError
        message = f"attempt {attempt} call {call_index}: the teacher failed {TEACHER_TRIES} tries"
        raise NonRetryableError(message) from error
    if response.status >= 400:
        logger.warning(
            "opd_teacher_rejection %s",
            json.dumps(
                {
                    "sample_index": attempt,
                    "family": sample.metadata.get("family"),
                    "call_index": call_index,
                    "status": response.status,
                    "reason": response.reason,
                    "tokens": end,
                    "response_bytes": len(body),
                    "t_send": t_send,
                    "t_done": t_done,
                }
            ),
        )
        return None

    meta = orjson.loads(body)["meta_info"]
    first, *labels = meta["input_token_logprobs"]
    if first[0] is not None or [label[1] for label in labels] != tokens[start:]:
        raise ValueError(f"attempt {attempt} call {call_index}: the teacher's target IDs differ from the sample's")
    shape = [end - start, TOP_K]
    if meta["input_top_logprobs_shape"] != shape or meta["input_top_logprobs_null_prefix"] != 1:
        raise ValueError(f"attempt {attempt} call {call_index}: unexpected teacher Top-{TOP_K} alignment")
    top_ids = np.frombuffer(base64.b64decode(meta["input_top_logprobs_idx_flat_b64"]), "<i4").reshape(shape)
    top_logprobs = np.frombuffer(base64.b64decode(meta["input_top_logprobs_val_flat_b64"]), "<f4").reshape(shape)
    extra = meta["input_token_ids_logprobs"][1:]
    if len(extra) != len(labels) or any([entry[1] for entry in row] != TAIL_SLOT for row in extra):
        raise ValueError(f"attempt {attempt} call {call_index}: teacher special and tail rows differ from the request")
    extra_logprobs = np.asarray([[entry[0] for entry in row] for row in extra], dtype="<f4")

    # each row holds the whole distribution: its Top-512, the special IDs outside them, the tail
    special_index = top_ids - SPECIAL_IDS.start
    row, column = np.nonzero((special_index >= 0) & (special_index < len(SPECIAL_IDS)))
    outside_top = np.ones((len(labels), len(SPECIAL_IDS)), dtype=bool)
    outside_top[row, special_index[row, column]] = False
    mass = (
        np.exp(top_logprobs.astype(np.float64)).sum(axis=1)
        + (np.exp(extra_logprobs[:, :-1].astype(np.float64)) * outside_top).sum(axis=1)
        + np.exp(extra_logprobs[:, -1].astype(np.float64))
    )
    # written so that a NaN anywhere in a row fails it as well
    if not (error := float(np.abs(mass - 1).max())) <= 1e-5:
        raise ValueError(f"attempt {attempt} call {call_index}: teacher rows miss probability mass ({error})")

    logger.info(
        "opd_teacher_call %s",
        json.dumps(
            {
                "sample_index": attempt,
                "call_index": call_index,
                "family": sample.metadata.get("family"),
                "prefix_tokens": start,
                "positions": end - start,
                "response_bytes": len(body),
                "t_send": t_send,
                "t_headers": t_headers,
                "t_done": t_done,
                "t_parsed": time.time(),
                "decoded_bytes": top_ids.nbytes + top_logprobs.nbytes + extra_logprobs.nbytes,
                "request_id": meta["id"],
            }
        ),
    )
    return top_ids, top_logprobs, extra_logprobs
