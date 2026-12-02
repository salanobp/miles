"""On-policy distillation on native sandbox attempts, as the ``--custom-generate-function-path``.

Each training sample (``metadata`` with ``family`` and ``task_id``) runs one attempt of its task in the rollout
pipeline's runtime root of its family; the pipeline's agent talks to a student engine and records every call's request
and answer. The recorded calls become chains to distill with ``miles.rollout.opd_sparse_teacher.reward_func``: a chain
starts at a call's prompt and takes the call's generated IDs as targets; the next call joins it while its prompt starts
with the chain so far, adding the new context unmasked, else it starts a new chain at its own full prompt. Every attempt
logs one ``opd_attempt_pack {json}`` line, trained or not.
"""

import json
import logging
import time
from copy import deepcopy
from pathlib import Path

from miles.rollout.agentic.agent_function import call_agent_function
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# the end states whose recorded calls train: the loss uses no verdict, so an attempt trains whether it is right or
# wrong, cut by its token or wall-clock budget or failed only in verification; an infrastructure error trains nothing
TRAINED_END_STATES = frozenset({"completed", "truncated", "timeout", "verifier_error"})


def recorded_calls(path: Path, strict: bool):
    """The attempt's recorded calls in order as ``(call_index, prompt_ids, generated_ids)``; a call without a 200
    answer, such as a context overflow the agent sent again as a new call or the call still running when the attempt
    ended, has None for both. ``strict``: a 200 answer must carry the IDs matching its token usage, else only an
    answer that does counts."""
    for request in sorted(path.glob("call_*.request.json"), key=lambda p: int(p.name[5:].split(".")[0])):
        stem = request.name.split(".")[0]
        response = path / f"{stem}.response.json"
        record = json.loads(response.read_text()) if response.exists() else None
        if record is None or record["http_status"] != 200:
            yield int(stem[5:]), None, None
            continue
        body = json.loads(record["body"])
        # the student engines return both (--return-input-ids, --return-output-ids)
        sglext, usage = body.get("sglext") or {}, body.get("usage") or {}
        prompt, outputs = sglext.get("input_ids"), sglext.get("output_ids")
        if (
            prompt is None
            or not outputs
            or len(prompt) != usage.get("prompt_tokens")
            or len(outputs[0]) != usage.get("completion_tokens")
        ):
            if strict:
                raise ValueError(f"{response}: the student's answer lacks the IDs of its token usage")
            yield int(stem[5:]), None, None
            continue
        yield int(stem[5:]), prompt, outputs[0]


def pack(calls) -> tuple[list[tuple[list[int], list[list[int]]]], dict]:
    """The chains with targets as ``(tokens, opd_calls)``, each cut after its last target, and the attempt's pack
    counts."""
    chains, tokens = [], None
    counts = {"calls": 0, "observed": 0, "mismatches": 0, "generated_tokens": 0}
    for call_index, prompt, output in calls:
        counts["calls"] += 1
        if prompt is None:
            continue
        counts["observed"] += 1
        counts["generated_tokens"] += len(output)
        if tokens is not None and prompt[: len(tokens)] == tokens:
            tokens.extend(prompt[len(tokens) :])
        else:
            counts["mismatches"] += tokens is not None
            tokens, spans = list(prompt), []
            chains.append((tokens, spans))
        if output:
            spans.append([call_index, len(tokens), len(tokens) + len(output)])
            tokens.extend(output)
    chains = [(tokens[: spans[-1][2]], spans) for tokens, spans in chains if spans]
    counts["transitions"] = max(counts["observed"] - 1, 0)
    counts["chains"] = len(chains)
    # the prefixes the teacher and the trainer compute again because the attempt did not stay one chain
    counts["extra_prefix_tokens"] = sum(len(tokens) for tokens, _ in chains[:-1])
    return chains, counts


async def _read_attempt(path: str) -> tuple[str | None, list[tuple[list[int], list[list[int]]]], dict]:
    """The attempt's end state, chains and pack counts; runs in a child process, off the rollout loop."""
    path = Path(path)
    result = path / "result.json"
    end_state = json.loads(result.read_text())["status"] if result.exists() else None
    # an attempt that cannot train only reports what its answers show
    return end_state, *pack(recorded_calls(path, strict=end_state in TRAINED_END_STATES))


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    sample = input.sample
    path = await run_attempt(input.args, sample)
    end_state, chains, counts = await call_agent_function(_read_attempt, mode="subproc", path=str(path))
    trained = end_state in TRAINED_END_STATES and bool(chains)
    if not trained:
        # nothing of it is distilled, so none of its chains costs anything
        counts.update(chains=0, extra_prefix_tokens=0)
    logger.info(
        "opd_attempt_pack %s",
        json.dumps(
            {
                "sample_index": sample.index,
                "family": sample.metadata["family"],
                "task_id": sample.metadata["task_id"],
                "end_state": end_state,
                "trained": trained,
                **counts,
                "t": time.time(),
            }
        ),
    )
    if not trained:
        # the teacher never sees it, and the aborted filter drops its group
        aborted = deepcopy(sample)
        aborted.status = Sample.Status.ABORTED
        return GenerateFnOutput(samples=aborted)

    samples = []
    for tokens, calls in chains:
        chain = deepcopy(sample)
        prompt_length = calls[0][1]
        chain.tokens, chain.response, chain.response_length = tokens, "", len(tokens) - prompt_length
        chain.loss_mask = [0] * chain.response_length
        for _, start, end in calls:
            chain.loss_mask[start - prompt_length : end - prompt_length] = [1] * (end - start)
        chain.metadata = {**sample.metadata, "opd_calls": calls, "end_state": end_state}
        # the attempt's chains are one rollout: trained in the same update, or dropped together
        chain.rollout_id = sample.index
        # COMPLETED whatever ended the attempt: a TRUNCATED chain with its reward of 0 could be masked out of the loss
        chain.status = Sample.Status.COMPLETED
        samples.append(chain)
    return GenerateFnOutput(samples=samples)
