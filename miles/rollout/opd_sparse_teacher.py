"""Teacher rows for ``--loss-type sparse_reverse_kl``, as the ``--custom-rm-path`` reward function.

``sample.metadata["opd_calls"]`` lists the native student calls as ``[call_index, start, end]``: call ``call_index``
(counted from 0 over the input sample's calls) generated ``tokens[start:end]``, and together these spans are exactly the
sample's loss-mask ones. Each call is one prefill of ``tokens[:end]`` on the teacher at ``--rm-url`` or on one of its
replicas at ``--opd-teacher-replica-url``, the same for all calls of an attempt: an SGLang patched by the rollout
pipeline's ``tools/vollbestand_logits/prefix-runtime.py``, which returns for every target the logprobs of its
requested Top-``TOP_K`` and of the special IDs and, in their repeated last slot, the logprob of the rest of the
vocabulary, outside both.
The rows land on the sample in loss-mask order and the reward is 0: the trainer distills against the rows. Every
answered request logs one ``opd_teacher_call {json}`` line. A request the teacher answers with a 4xx, such as one
longer than its context, logs one ``opd_teacher_rejection {json}`` line and ends its attempt there: the calls before it
train as a truncated attempt, the rejected call and all after it stay in the batch as short rows without targets
(``drop_targets``); a 5xx, a timeout or a lost connection logs one
``opd_teacher_failed_try {json}`` line and is retried and, once the tries are spent, fails the rollout, as does an
answer or a chain that breaks the rows' contract.
With ``--opd-teacher-incremental`` the generate function scores each answered call while its attempt runs
(``SourceScores``), with the same requests, and this function takes those rows, scoring only the calls still missing.
With ``--opd-teacher-catchup-block-rows`` adjacent missing calls of a chain go as one request, whose lines name them in
``block_calls``; a rejected block fails nothing itself, its calls go again one by one.
"""

import asyncio
import base64
import bisect
import contextlib
import functools
import hashlib
import json
import logging
import multiprocessing
import random
import time
import uuid
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from typing import Any

import aiohttp
import numpy as np
import orjson

from miles.backends.training_utils.loss.hub.sparse_reverse_kl import SPECIAL_IDS, TOP_K
from miles.rollout.cohort import COHORT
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
# with --opd-teacher-token-budgets, the student's context: the room an attempt scored while it runs keeps free on its
# teacher for one more, and the most it holds there
HORIZON = 131072
# with --opd-teacher-token-budgets, the fewest tokens an attempt scored while it runs holds on its teacher, about the
# median final context; as its context grows past them, it holds that context and one catch-up block more
EARLY_TOKENS = HORIZON // 2
# the processes that decode the teacher's answers off the rollout manager's event loop
DECODE_PROCESSES = 8
# the teacher and the rows of the calls scored while their attempt ran, by source index, until reward_func takes them:
# by call index (digest of the scored IDs, start, rows or None for a 4xx)
early_rows: dict[int, tuple[str, dict[int, tuple]]] = {}


class SparseTeacherConfig(BaseConfig):
    opd_teacher_replica_url: A[
        list[str] | None,
        Arg(
            type_parser=str,
            nargs="+",
            help=(
                "Replicas of the teacher at --rm-url, as their full /generate URLs, every call and try of an attempt "
                "on one teacher, with --opd-teacher-token-budgets those the rows scored while it ran miss on at most "
                "one other. Without --opd-teacher-token-budgets the teachers take the attempts in turn by source "
                "index, each with --opd-teacher-concurrency attempts at once."
            ),
        ),
    ] = None
    opd_teacher_token_budgets: A[
        list[int] | None,
        Arg(
            type_parser=int,
            nargs="+",
            help=(
                "The prefix tokens each teacher, --rm-url's and then the replicas', holds for the attempts it scores "
                "at once: an attempt holds its longest chain's tokens from its first request to its last on the "
                "teacher that, with them, stays within its budget and holds fewest, or on an idle one alone. With "
                "--opd-teacher-incremental an attempt scored while it runs holds the student's context and only "
                "where room for one more stays free, which packed attempts take first; the calls its rows miss stay "
                "on its teacher while it has room and else go to the one with most room left. With them "
                "--opd-teacher-concurrency does not apply: the budgets alone bound the attempts a teacher scores "
                "at once."
            ),
        ),
    ] = None
    opd_teacher_early_budget_promille: A[
        int,
        Arg(
            help=(
                "With --opd-teacher-token-budgets, the thousandths of each teacher's budget within which attempts "
                "scored while they run take and grow their context, the room for one more included; packed attempts "
                "take the whole budget."
            )
        ),
    ] = 1000
    opd_teacher_catchup_block_rows: A[
        int,
        Arg(
            help=(
                "Adjacent calls of a chain that no scoring while the attempt ran answered go to the teacher as one "
                "request while their rows from the first one's first target to the last one's last, those between "
                "them such as a tool's answer included, are at most this many; 0 sends each call alone."
            )
        ),
    ] = 0


@functools.cache
def _teacher_slots(url: str, concurrency: int) -> asyncio.Semaphore:
    """This process's attempts scored at once on the teacher at ``url``; an attempt's calls go one after another, so
    each reuses the previous one's prefix."""
    return asyncio.Semaphore(concurrency)


@functools.cache
def _teacher_tokens(urls: tuple[str, ...]) -> tuple[asyncio.Condition, dict[str, int], list[SimpleNamespace]]:
    """The prefix tokens this process's attempts hold on the teachers at ``urls``, by URL, and the requests waiting
    for them, the oldest rollout's first, in each rollout those of packed attempts before those of attempts scored
    while they run, packed ones with more requests left first, and each in their arrival order."""
    return asyncio.Condition(), dict.fromkeys(urls, 0), []


def _admit(
    waiting: list[SimpleNamespace], active: dict[str, int], budgets: dict[str, int], early_promille: int
) -> None:
    """Grants the waiting requests in their order each a teacher among its URLs that stays within its budget with its
    tokens, those of an attempt scored while it runs within ``early_promille`` thousandths of it, or an idle one: the
    one that scored its attempt while it ran if that one does, else the one with most budget left, and without such a
    teacher the one that holds fewest, equals in random order; a request no teacher fits leaves them to the later ones.
    Each grant logs one 'opd_teacher_admission' line, the teachers numbered in their configured order and the rollout
    null without --opd-cohort-overlap."""
    for request in waiting:
        # an attempt scored while it runs leaves room for one more context, which packed attempts may take, also on an
        # idle teacher, and the part of the budget beyond its share stays to packed attempts
        reserve, share = (HORIZON, early_promille) if request.early else (0, 1000)
        fits = [
            url
            for url in request.urls
            if active[url] + request.tokens + reserve <= budgets[url] * share // 1000
            or not (active[url] or request.early)
        ]
        if fits:
            # equals in random order, so that ties, such as idle teachers, do not all fall to the first configured one
            random.shuffle(fits)
            if request.earlier is None:
                request.url = min(fits, key=active.__getitem__)
            else:
                request.url = request.earlier if request.earlier in fits else max(
                    fits, key=lambda url: budgets[url] - active[url]
                )
            active[request.url] += request.tokens
            urls, t_admit = list(active), time.time()
            logger.info(
                "opd_teacher_admission %s",
                json.dumps(
                    {
                        "sample_index": request.source,
                        "rollout": request.rollout,
                        "early": request.early,
                        "tokens": request.tokens,
                        "t_enter": request.t_enter,
                        "t_admit": t_admit,
                        "wait_seconds": t_admit - request.t_enter,
                        "earlier_teacher": None if request.earlier is None else urls.index(request.earlier),
                        "teacher": urls.index(request.url),
                        "switched": request.earlier not in (None, request.url),
                        "grow": request.grow,
                        "blocks": request.blocks,
                    }
                ),
            )
    waiting[:] = [request for request in waiting if request.url is None]


@contextlib.asynccontextmanager
async def _teacher(
    args: Namespace,
    sample: Sample,
    url: str,
    tokens: int,
    earlier: bool = False,
    early: bool = False,
    grow: bool = False,
    blocks: int = 0,
):
    """Holds a teacher for calls and tries of one attempt and yields its URL: one of --opd-teacher-concurrency slots
    on ``url``, or, with --opd-teacher-token-budgets, ``tokens`` on the teacher that stays within its budget with them
    and holds fewest, or on an idle one, or, ``earlier``, on ``url`` while it does so and else on the one with most
    budget left, or, ``grow``, more tokens for an attempt scored while it runs on ``url`` alone; no tokens hold none.
    Under --opd-cohort-overlap with token budgets the older rollout's waiting requests go first, in it a packed
    attempt's before those of attempts scored while they run (``early``), in those the growth of a held one before a
    new one, those the teachers can take at once. Packed attempts with more ``blocks`` left, the requests they still
    send, wait before those with fewer."""
    if (cohort := COHORT.get()) is not None and cohort.teacher_gate is not None and not args.opd_teacher_token_budgets:
        # under --opd-cohort-overlap the previous rollout's teacher work ends first; shielded, so that a scoring
        # halted meanwhile leaves the gate to the others
        await asyncio.shield(cohort.teacher_gate)
    if not args.opd_teacher_token_budgets:
        async with _teacher_slots(url, args.opd_teacher_concurrency):
            yield url
        return
    if not tokens:
        yield url
        return
    urls = [_teacher_url_for_sample(args, sample), *(args.opd_teacher_replica_url or [])]
    budgets = dict(zip(urls, args.opd_teacher_token_budgets, strict=True))
    condition, active, waiting = _teacher_tokens(tuple(urls))
    rollout = None if cohort is None else cohort.rollout_id
    source = sample.index if sample.lineage is None else sample.lineage.source_sample_index
    request = SimpleNamespace(
        rollout=rollout,
        early=early,
        source=source,
        urls=[url] if grow else urls,
        earlier=url if earlier else None,
        tokens=tokens,
        grow=grow,
        blocks=blocks,
        url=None,
        t_enter=time.time(),
    )
    bisect.insort(
        waiting, request, key=lambda waiter: (waiter.rollout or 0, waiter.early, not waiter.grow, -waiter.blocks)
    )
    _admit(waiting, active, budgets, args.opd_teacher_early_budget_promille)
    try:
        async with condition:
            await condition.wait_for(lambda: request.url is not None)
    except BaseException:
        # halted while it waits or once granted: its place or its tokens go to the others, once
        if request.url is None:
            # by identity: the waiting requests of one rollout for the same tokens compare equal
            waiting[:] = [waiter for waiter in waiting if waiter is not request]
        else:
            active[request.url] -= tokens
        _admit(waiting, active, budgets, args.opd_teacher_early_budget_promille)
        async with condition:
            condition.notify_all()
        raise
    url = request.url
    try:
        yield url
    finally:
        # given back and granted to the waiting requests before the first await, so that no cancellation keeps them
        active[url] -= tokens
        _admit(waiting, active, budgets, args.opd_teacher_early_budget_promille)
        async with condition:
            condition.notify_all()


async def reward_func(args: Namespace, sample: Sample | list[Sample], **kwargs: Any) -> float | list[float]:
    # the samples one generate call returns arrive together: the chains of one attempt
    chains = sample if isinstance(sample, list) else [sample]
    try:
        source = chains[0].lineage.source_sample_index
        # taken before the first await, so that no cancellation leaves them behind
        url, early = early_rows.pop(source, (None, None))
        longest = max((len(chain.tokens) for chain in chains if chain.metadata["opd_calls"]), default=0)
        # the requests the attempt still sends, its blocks of calls not scored while it ran: a packed attempt with more
        # of them waits before the others, so that the last attempts to end are the short ones
        left = sum(
            block[0][0] not in (early or {})
            for chain in chains
            for block in _blocks(args, chain.metadata["opd_calls"], early)
        )
        # one teacher held for all calls of an attempt, so that each reuses the previous one's prefix; a call missing
        # from the rows scored while the attempt ran takes its own slot on their teacher, or, with
        # --opd-teacher-token-budgets, those calls, blocks and tries hold the longest chain's tokens there, or, while
        # it has no room for them, on the teacher with most budget left
        if early is None:
            held = _teacher(args, chains[0], teacher_url(args, chains[0], source), longest, blocks=left)
        elif args.opd_teacher_token_budgets:
            # only a call missing before the first rejected one is sent: that 4xx fails the attempt
            calls = (call[0] for chain in chains for call in chain.metadata["opd_calls"])
            missing = next((call not in early for call in calls if call not in early or early[call][2] is None), False)
            held = _teacher(args, chains[0], url, longest if missing else 0, earlier=True, blocks=left)
        else:
            held = contextlib.nullcontext(url)
        async with held as url:
            for i, chain in enumerate(chains):
                if not await _score_chain(args, chain, url, early):
                    # a teacher 4xx ends the attempt at the rejected call: the calls before it train as a truncated
                    # attempt, the later chains nothing
                    for later in chains[i + 1 :]:
                        drop_targets(later)
                    for one in chains:
                        cut = {"end_state": "truncated", "opd_class": max(one.metadata.get("opd_class", 0), 1)}
                        one.metadata = {**one.metadata, **cut}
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


def teacher_url(args: Namespace, sample: Sample, source: int) -> str:
    """The teacher of all calls and tries of source ``source``'s attempt without --opd-teacher-token-budgets: with
    replicas, the teachers take the sources in turn."""
    urls = [_teacher_url_for_sample(args, sample), *(args.opd_teacher_replica_url or [])]
    return urls[source % len(urls)]


def _digest(tokens: list[int]) -> bytes:
    return hashlib.sha256(np.asarray(tokens, np.int64).tobytes()).digest()


def _digests(tokens: list[int], ends: dict[int, int]) -> dict[int, bytes]:
    """``_digest(tokens[:end])`` for each ``key: end`` of ``ends``, whose ends ascend, in one pass over ``tokens``:
    SHA-256 hashes a stream, so each prefix's digest goes on from the previous one's."""
    digests, stream, done = {}, hashlib.sha256(), 0
    for key, end in ends.items():
        stream.update(np.asarray(tokens[done:end], np.int64).tobytes())
        digests[key], done = stream.copy().digest(), end
    return digests


class SourceScores:
    """The teacher rows of one source's calls, scored while its attempt runs (``--opd-teacher-incremental`` of
    ``examples/on_policy_distillation/native_attempt.py``) with the request, teacher and slots ``reward_func`` would
    use: one call after another as they are answered, each holding a slot only while it is scored, or, with
    --opd-teacher-token-budgets, all on the teacher on which the first holds its context and one catch-up block, at
    least ``EARLY_TOKENS`` and at most ``HORIZON``, and a later one whose context outgrows that waits there for the
    difference, all held until the scoring ends, tool waits included. A 4xx ends the scoring; an error of
    ``_score_call`` fails the rollout once ``check`` or ``halt`` raises it."""

    def __init__(self, args: Namespace, sample: Sample):
        self.args, self.sample, self.source, self.family = args, sample, sample.index, sample.metadata.get("family")
        # with --opd-teacher-token-budgets, set once the first call holds a teacher
        self.url = None if args.opd_teacher_token_budgets else teacher_url(args, sample, sample.index)
        self.rows, self.task, self.sending, self.stopped = {}, None, False, False

    def follow(self, calls) -> None:
        """Scores each call an async iterator yields as ``(call_index, tokens, start)``, targets ``tokens[start:]``."""
        self.task = asyncio.create_task(self._follow(calls))

    async def _follow(self, calls):
        async with contextlib.AsyncExitStack() as held:
            holds = 0
            async for call_index, tokens, start in calls:
                digest = await asyncio.to_thread(_digest, tokens)
                if self.args.opd_teacher_token_budgets:
                    need = min(max(len(tokens) + self.args.opd_teacher_catchup_block_rows, EARLY_TOKENS), HORIZON)
                    if need > holds:
                        url = self.url or teacher_url(self.args, self.sample, self.source)
                        self.url = await held.enter_async_context(
                            _teacher(self.args, self.sample, url, need - holds, early=True, grow=self.url is not None)
                        )
                        holds = need
                async with _teacher(self.args, self.sample, self.url, 0):
                    self.sending = True
                    try:
                        rows = await _score_call(
                            self.args, self.url, self.source, self.family, call_index, tokens, start
                        )
                    finally:
                        self.sending = False
                self.rows[call_index] = digest, start, rows
                # halted during the request, which halt waits for, or rejected
                if self.stopped or rows is None:
                    return

    def check(self) -> None:
        """Raises the error that ended the scoring, if any."""
        if self.task is not None and self.task.done() and not self.task.cancelled():
            self.task.result()

    async def halt(self) -> None:
        """Ends the scoring: a request under way finishes and keeps its rows, no other one is sent."""
        self.stopped = True
        if self.task is not None:
            if not self.sending:
                self.task.cancel()
            await asyncio.wait([self.task])
        self.check()

    @property
    def rejected(self) -> bool:
        """The teacher rejected a call with a 4xx, which ended the scoring."""
        return any(rows is None for *_, rows in self.rows.values())


def drop_targets(sample: Sample, *, teacher: bool = True) -> None:
    """Keeps ``sample`` in the batch as a short row without targets or teacher rows: its attempt still counts toward
    the rollout's one update, and it trains nothing."""
    sample.tokens, sample.response, sample.response_length, sample.loss_mask = [0, 0], "", 1, [0]
    sample.metadata = {**sample.metadata, "opd_calls": []}
    sample.status, sample.remove_sample = Sample.Status.FAILED, True
    if teacher:
        sample.teacher_top_ids, sample.teacher_top_log_probs, sample.teacher_extra_log_probs = EMPTY_ROWS


def _blocks(args: Namespace, calls: list, early: dict | None) -> list[list]:
    """The requests of a chain's calls: each call of early's alone, the missing ones in blocks, each from the first
    target of its first call."""
    blocks, first = [], None
    for call in calls:
        if early is not None and call[0] in early:
            blocks.append([call])
            first = None
        elif first is not None and call[2] - first <= args.opd_teacher_catchup_block_rows:
            blocks[-1].append(call)
        else:
            blocks.append([call])
            first = call[1]
    return blocks


async def _score_chain(args: Namespace, sample: Sample, url: str, early: dict | None) -> bool:
    """Sets the sample's teacher rows in loss-mask order, those of ``early`` where it has a call's; False if the
    teacher rejects a call with a 4xx, the sample then cut after the calls before it (``_cut``). Adjacent calls missing from ``early`` go as one request while their rows from
    the first one's first target to the last one's last are at most --opd-teacher-catchup-block-rows; the teacher
    rejecting such a block, its calls go again one by one."""
    attempt, family = sample.lineage.source_sample_index, sample.metadata.get("family")
    prompt_length = len(sample.tokens) - sample.response_length
    targets = [prompt_length + j for j, mask in enumerate(sample.loss_mask) if mask]
    calls = sample.metadata["opd_calls"]
    if [p for _, start, end in calls for p in range(start, end)] != targets:
        raise ValueError(f"attempt {attempt}: its calls' tokens are not its loss-mask ones")
    # the IDs early's calls were scored on, all in one thread hop: in loss-mask order their ends ascend
    ends = {call_index: end for call_index, _, end in calls if call_index in (early or {})}
    digests = await asyncio.to_thread(_digests, sample.tokens, ends) if ends else {}
    # rows scored early on other IDs than the chain's (a call missed while the attempt ran) are only a cache: scored again
    other = {i for i, start, _ in calls if i in ends and early[i][:2] != (digests[i], start)}
    for call_index in sorted(other):
        logger.warning(f"attempt {attempt} call {call_index}: scored on other IDs than its chain's, scoring it again")
    if other:
        early = {i: v for i, v in early.items() if i not in other}

    rows = [EMPTY_ROWS]
    for block in _blocks(args, calls, early):
        call_index, start, end = block[0]
        if early is not None and call_index in early:
            call_rows = early[call_index][2]
            if call_rows is None:
                return _cut(sample, rows, start)
            rows.append(call_rows)
            continue
        # a slot of its own, or, with --opd-teacher-token-budgets, the tokens reward_func holds, for the block and,
        # once the teacher rejects it, for its calls one by one
        async with contextlib.nullcontext() if early is None else _teacher(args, sample, url, 0):
            if len(block) > 1:
                tokens = sample.tokens[: block[-1][2]]
                block_rows = await _score_call(args, url, attempt, family, call_index, tokens, start, block)
                if block_rows is not None:
                    rows.append(block_rows)
                    continue
            for call_index, start, end in block:
                call_rows = await _score_call(args, url, attempt, family, call_index, sample.tokens[:end], start)
                if call_rows is None:
                    return _cut(sample, rows, start)
                rows.append(call_rows)
    sample.teacher_top_ids, sample.teacher_top_log_probs, sample.teacher_extra_log_probs = (
        np.concatenate(column) for column in zip(*rows, strict=True)
    )
    return True


def _cut(sample: Sample, rows: list, start: int) -> bool:
    """Keeps the sample's calls before the rejected one at target ``start`` with their teacher ``rows``, or, without
    any, drops its targets; False, the rejection."""
    calls = [call for call in sample.metadata["opd_calls"] if call[2] <= start]
    if not calls:
        drop_targets(sample)
        return False
    prompt_length = len(sample.tokens) - sample.response_length
    sample.tokens, sample.response_length = sample.tokens[: calls[-1][2]], calls[-1][2] - prompt_length
    sample.loss_mask = sample.loss_mask[: sample.response_length]
    sample.metadata = {**sample.metadata, "opd_calls": calls}
    sample.teacher_top_ids, sample.teacher_top_log_probs, sample.teacher_extra_log_probs = (
        np.concatenate(column) for column in zip(*rows, strict=True)
    )
    return False


async def _score_call(
    args: Namespace,
    url: str,
    attempt: int,
    family: str | None,
    call_index: int,
    tokens: list[int],
    start: int,
    block: list[list[int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The teacher rows of the targets ``tokens[start:]`` of call ``call_index`` of source ``attempt``: Top-``TOP_K``
    IDs and logprobs, special and tail logprobs; None if the teacher rejects the call with a 4xx. For a ``block`` of
    calls as ``[call_index, start, end]``, from call ``call_index`` at ``start`` to the end of ``tokens``, only the
    rows of their targets, in order."""
    # the lines of a block name its calls and its rows, those between its calls included
    fields = {"sample_index": attempt, "family": family, "call_index": call_index}
    if block is not None:
        fields |= {"block_calls": block, "dense_positions": len(tokens) - start}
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
    if args.opd_teacher_token_budgets and (cohort := COHORT.get()) is not None:
        # under --opd-cohort-overlap the older rollout's requests first at a teacher that schedules by priority, larger
        # values first; every try of the call with it
        payload["priority"] = -cohort.rollout_id
    timeout = aiohttp.ClientTimeout(total=args.sglang_router_request_timeout_secs)

    def failed(error, try_index, status, body, t_send, t_headers, t_done, client_request_id, request_id=None):
        # each failed try once, counted from 0; what never arrived, such as an answer's status or bytes, is null
        logger.warning(
            "opd_teacher_failed_try %s",
            json.dumps(
                {
                    **fields,
                    "try": try_index,
                    "status": status,
                    "error": f"{type(error).__name__}: {error}",
                    "tokens": len(tokens),
                    "response_bytes": None if body is None else len(body),
                    "t_send": t_send,
                    "t_headers": t_headers,
                    "t_done": t_done,
                    "client_request_id": client_request_id,
                    "request_id": request_id,
                }
            ),
        )

    async def request(try_index: int) -> tuple[aiohttp.ClientResponse, bytes, float, float, float, str, int]:
        # without the teacher's request ID, as for an error, the client's own names the request
        t_send, t_headers, status, body, client_request_id = time.time(), None, None, None, uuid.uuid4().hex
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    url,
                    data=orjson.dumps(payload),
                    headers={"Content-Type": "application/json"},
                ) as response:
                    t_headers, status = time.time(), response.status
                    body = await response.read()
                    # a 5xx is retried, a 4xx is the request's own
                    if response.status >= 500:
                        response.raise_for_status()
                    return response, body, t_send, t_headers, time.time(), client_request_id, try_index
        except BaseException as error:
            # a cancellation as well
            failed(error, try_index, status, body, t_send, t_headers, time.time(), client_request_id)
            raise

    try:
        response, body, t_send, t_headers, t_done, client_request_id, try_index = await retry(
            request, max_attempts=TEACHER_TRIES
        )
    except Exception as error:
        # the teacher fails, not the attempt: the rollout loop ends the run only on a NonRetryableError
        message = f"attempt {attempt} call {call_index}: the teacher failed {TEACHER_TRIES} tries"
        raise NonRetryableError(message) from error
    if response.status >= 400:
        logger.warning(
            "opd_teacher_rejection %s",
            json.dumps(
                {
                    **fields,
                    "status": response.status,
                    "reason": response.reason,
                    "tokens": len(tokens),
                    "response_bytes": len(body),
                    "t_send": t_send,
                    "t_done": t_done,
                    "client_request_id": client_request_id,
                }
            ),
        )
        return None

    try:
        server_request_id, rows, decoded_bytes = await asyncio.get_running_loop().run_in_executor(
            _decoder(), _decode, body, tokens[start:], start, block, attempt, call_index
        )
    except BaseException as error:
        # an answer that breaks the rows' contract is not sent again; one halted while it is decoded ends its try too
        server_request_id = getattr(error, "request_id", None)  # config-access-exempt: set on decoder errors only
        failed(
            error, try_index, response.status, body, t_send, t_headers, t_done, client_request_id, server_request_id
        )
        raise

    logger.info(
        "opd_teacher_call %s",
        json.dumps(
            {
                **fields,
                "prefix_tokens": start,
                "positions": len(rows[0]),
                "response_bytes": len(body),
                "t_send": t_send,
                "t_headers": t_headers,
                "t_done": t_done,
                "t_parsed": time.time(),
                "decoded_bytes": decoded_bytes,
                "request_id": server_request_id,
            }
        ),
    )
    return rows


@functools.cache
def _decoder() -> ProcessPoolExecutor:
    """The decoder processes, started on first use and kept as long as the rollout manager runs; spawned, as a fork
    would copy the manager's threads at work."""
    return ProcessPoolExecutor(DECODE_PROCESSES, mp_context=multiprocessing.get_context("spawn"))


def close_decoder() -> None:
    """Ends the decoder processes, if they started, once nothing scores: at the rollout manager's dispose."""
    if _decoder.cache_info().currsize:
        _decoder().shutdown()
        _decoder.cache_clear()


def _decode(
    body: bytes, targets: list[int], start: int, block: list[list[int]] | None, attempt: int, call_index: int
) -> tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray], int]:
    """In a decoder process: the teacher's request ID, the rows ``_score_call`` returns for an answer ``body`` to
    targets ``targets`` from ``start`` on, and the bytes the answer decoded to. An error carries the request ID, once
    read, as ``request_id``."""
    request_id = None
    try:
        meta = orjson.loads(body)["meta_info"]
        request_id = meta["id"]
        first, *labels = meta["input_token_logprobs"]
        if first[0] is not None or [label[1] for label in labels] != targets:
            message = f"attempt {attempt} call {call_index}: the teacher's target IDs differ from the sample's"
            raise ValueError(message)
        shape = [len(targets), TOP_K]
        if meta["input_top_logprobs_shape"] != shape or meta["input_top_logprobs_null_prefix"] != 1:
            raise ValueError(f"attempt {attempt} call {call_index}: unexpected teacher Top-{TOP_K} alignment")
        top_ids = np.frombuffer(base64.b64decode(meta["input_top_logprobs_idx_flat_b64"]), "<i4").reshape(shape)
        top_logprobs = np.frombuffer(base64.b64decode(meta["input_top_logprobs_val_flat_b64"]), "<f4").reshape(shape)
        extra = meta["input_token_ids_logprobs"][1:]
        if len(extra) != len(labels) or any([entry[1] for entry in row] != TAIL_SLOT for row in extra):
            message = f"attempt {attempt} call {call_index}: teacher special and tail rows differ from the request"
            raise ValueError(message)
        extra_logprobs = np.asarray([[entry[0] for entry in row] for row in extra], dtype="<f4")
        decoded_bytes = top_ids.nbytes + top_logprobs.nbytes + extra_logprobs.nbytes
        if block is not None:
            # the targets of the block's calls, without the rows between them
            keep = np.concatenate([np.arange(begin - start, end - start) for _, begin, end in block])
            top_ids, top_logprobs, extra_logprobs = top_ids[keep], top_logprobs[keep], extra_logprobs[keep]

        # each row holds the whole distribution: its Top-64, the special IDs outside them, the tail
        special_index = top_ids - SPECIAL_IDS.start
        special = (special_index >= 0) & (special_index < len(SPECIAL_IDS))
        row, column = np.nonzero(special)
        outside_top = np.ones((len(top_ids), len(SPECIAL_IDS)), dtype=bool)
        outside_top[row, special_index[row, column]] = False
        mass = (
            np.exp(top_logprobs.astype(np.float64)).sum(axis=1)
            + (np.exp(extra_logprobs[:, :-1].astype(np.float64)) * outside_top).sum(axis=1)
            + np.exp(extra_logprobs[:, -1].astype(np.float64))
        )
        # written so that a NaN anywhere in a row fails it as well
        if not (error := float(np.abs(mass - 1).max())) <= 1e-5:
            raise ValueError(f"attempt {attempt} call {call_index}: teacher rows miss probability mass ({error})")
        # the rows are copies, so that no view holds on to the decoded answer until the pack
        rows = top_ids.copy(), top_logprobs.copy(), extra_logprobs
        return request_id, rows, decoded_bytes
    except Exception as error:
        # back with the error, for the line of its failed try
        error.request_id = request_id
        raise
