"""On-policy distillation on native sandbox attempts, as the ``--custom-generate-function-path``.

Each training sample (``metadata`` with ``family`` and ``task_id``) runs one attempt of its task in the rollout
pipeline's runtime root of its family; the pipeline's agent talks to a student engine and records every call's request
and answer. The recorded calls become chains to distill with ``miles.rollout.opd_sparse_teacher.reward_func``: a chain
starts at a call's prompt and takes the call's generated IDs as targets; the next call joins it while its prompt starts
with the chain so far, adding the new context masked, else it starts a new chain at its own full prompt. An attempt
that cannot train stays in the batch as one short row without targets, so that every rollout trains on the attempts
it drew and none it drew instead. Every attempt logs one ``opd_attempt_pack {json}`` line, trained or not. With
``--opd-teacher-incremental`` the teacher scores each answered call while the attempt runs (``SourceScores``), and the
reward function takes those rows; with ``--opd-teacher-token-budgets`` as well, only an attempt that answered call
``EARLY_CALL``, whose teacher then holds the student's context for it, and the others after they ended.

The attempts run in the resident executors of ``native_pool.py``, which share ``--opd-native-dir`` with this process.
"""

import asyncio
import json
import logging
import os
import re
import socket
import threading
import time
from copy import deepcopy
from pathlib import Path

from miles.rollout.agentic.agent_function import call_agent_function
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.opd_sparse_teacher import SourceScores, drop_targets, early_rows
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.file_utils import atomic_write_text
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# the end states whose recorded calls train: the loss uses no verdict, so an attempt trains whether it is right or
# wrong, cut by its token or wall-clock budget or failed only in verification; an infrastructure error trains nothing
TRAINED_END_STATES = frozenset({"completed", "truncated", "timeout", "verifier_error"})
# the student's HTTP 400 for a prompt of p >= C IDs (sglang --state-passing-enforce-context-length): the native agent
# ends the attempt there as an infrastructure error, which for distillation is its context budget, truncated
CONTEXT_FILLED = re.compile(r"The input \((\d+) tokens\) is longer than the model's context length \((\d+) tokens\)\.")

# this process towards the executors: they run attempts only while its heartbeat is fresh, and a new rollout process
# is a new caller, whose heartbeat stops the attempts of the previous one
CALLER = f"{socket.gethostname()}:{os.getpid()}:{time.time_ns()}"
# running attempts per student engine
_students: list[int] = []
# the reward function's arguments, for the args they were computed from
_rm_config: tuple = (None, None)
# a waiting ticket fails the run once no executor could take it for this long
NO_POOL_SECONDS = 300
# with --opd-teacher-incremental and --opd-teacher-token-budgets, the call whose published answer starts the scoring of
# the attempt's calls from call 0 while it runs, so that a teacher holds the student's context only for long attempts
EARLY_CALL = 64


def _heartbeat(path: Path):
    while True:
        atomic_write_text(path, CALLER)
        time.sleep(10)


def _pool_gone(native: Path, job: str) -> bool:
    """The executor of pool ``job`` stopped rewriting its pool file, or removed it."""
    try:
        return time.time() - (native / "pools" / f"{job}.json").stat().st_mtime > 120
    except FileNotFoundError:
        return True


def _usable_pool(native: Path) -> bool:
    """Some executor takes tickets: its pool file is fresh, it is not stopping, and not all its slots are held by
    workers whose cleanup it could not confirm."""
    for path in (native / "pools").glob("*.json"):
        try:
            pool = json.loads(path.read_text())
            fresh = time.time() - path.stat().st_mtime <= 120
        except FileNotFoundError:
            continue
        if fresh and not pool["stopping"] and pool.get("quarantined", 0) < pool["slots"]:
            return True
    return False


def _withdraw(native: Path, ticket: Path, index: int) -> bool:
    """Withdraws the attempt: True if no executor had taken its ticket, else asks the executor to stop it."""
    try:
        ticket.unlink()
        return True
    except FileNotFoundError:
        (native / "stop" / str(index)).write_text(CALLER)
        return False


def _claimed_path(native: Path, name: str) -> Path | None:
    """The attempt's records, which its pool names in its claim of this caller's ticket before the worker starts."""
    for claim in (native / "running").glob(f"*/{name}"):
        try:
            claimed = json.loads(claim.read_text())
        except FileNotFoundError:
            continue
        if claimed.get("caller") == CALLER and "attempt_path" in claimed:
            return Path(claimed["attempt_path"])
    return None


def _next_answered(path: Path, call: int) -> tuple[int, tuple | None]:
    """From call ``call`` on, the first recorded answer with generated IDs as ``(call_index, prompt + output,
    len(prompt))`` and the call after it, or None and the first call not answered yet: the recorder links an answer
    under its name once it is complete, and a call ended without one once the next call's request exists."""
    while True:
        response = path / f"call_{call:04d}.response.json"
        if response.exists():
            _, prompt, output = recorded_answer(response)
            if prompt is not None and output:
                return call + 1, (call, prompt + output, len(prompt))
        elif not (path / f"call_{call + 1:04d}.request.json").exists():
            return call, None
        call += 1


async def _answered_calls(native: Path, name: str, early: int | None):
    """The attempt's answered calls with generated IDs in order as its records show them, read off the rollout loop,
    from the time call ``early`` has a published answer on, if given; an unreadable record ends them, and what it costs
    is told by the read after done."""
    path, call = None, 0
    while True:
        path = path or await asyncio.to_thread(_claimed_path, native, name)
        found = None
        if path is not None and early is not None:
            if await asyncio.to_thread((path / f"call_{early:04d}.response.json").exists):
                early = None
        if path is not None and early is None:
            try:
                call, found = await asyncio.to_thread(_next_answered, path, call)
            except Exception as error:
                logger.warning("Native attempt %s: its records stay unread until done: %s", name, error)
                return
        if found is None:
            await asyncio.sleep(2)
        else:
            yield found


async def run_attempt(state, sample: Sample, scores: SourceScores | None) -> dict | None:
    """The done record of the sample's attempt, run by an executor on the student with the fewest running attempts;
    None when it did not run, its pool died, or the rollout ended first, then only once its executor cleaned it up.
    ``scores`` scores the attempt's answered calls meanwhile."""
    native = Path(state.args.opd_native_dir)
    if not _students:
        _students.extend([0] * state.args.opd_native_students)
        threading.Thread(target=_heartbeat, args=(native / "miles.heartbeat",), daemon=True).start()
    student = _students.index(min(_students))
    name = f"{sample.index}.json"
    ticket = native / "tickets" / name
    # written as <name>.<random>.tmp, which the executors' tickets/[!.]*.json never takes, in a thread: a rollout starts
    # all its attempts at once, whose writes would else hold the event loop one after another
    write = asyncio.ensure_future(
        asyncio.to_thread(
            atomic_write_text,
            ticket,
            json.dumps(
                {
                    "family": sample.metadata["family"],
                    "task_id": sample.metadata["task_id"],
                    "sample_index": sample.index,
                    "caller": CALLER,
                    "student": student,
                }
            ),
        )
    )
    # counted before the first await, so that the next attempt picks its student by it
    _students[student] += 1
    stopped = False
    try:
        await asyncio.shield(write)
        if scores is not None:
            scores.follow(_answered_calls(native, name, EARLY_CALL if scores.args.opd_teacher_token_budgets else None))
        checked = usable = time.monotonic()
        while True:
            await asyncio.sleep(2)
            done = native / "done" / name
            if await asyncio.to_thread(done.exists):
                record = json.loads(await asyncio.to_thread(done.read_text))
                if record.get("caller") == CALLER:
                    if stopped or record.get("attempt_path") is None:
                        logger.warning("Native attempt %s did not run to its end: %s", sample.index, record)
                        return None
                    return record
            if state.aborted and not stopped:
                if _withdraw(native, ticket, sample.index):
                    return None
                stopped = True
            if scores is not None:
                try:
                    scores.check()
                except Exception:
                    # the teacher failed: the rollout loop ends the run on this error
                    _withdraw(native, ticket, sample.index)
                    raise
            if time.monotonic() - checked >= 30:
                checked = time.monotonic()
                claims = await asyncio.to_thread(lambda: list((native / "running").glob(f"*/{name}")))
                if claims:
                    if await asyncio.to_thread(lambda: all(_pool_gone(native, claim.parent.name) for claim in claims)):
                        logger.warning("Native attempt %s lost its pool: %s", sample.index, claims)
                        return None
                elif await asyncio.to_thread(_usable_pool, native):
                    usable = checked
                elif checked - usable > NO_POOL_SECONDS:
                    # every later attempt would wait the same: the rollout loop ends the run on this error only
                    _withdraw(native, ticket, sample.index)
                    raise NonRetryableError(f"No native executor could take {ticket} for {NO_POOL_SECONDS} s")
    except asyncio.CancelledError:
        # a cancelled write runs on in its thread: the ticket is withdrawn once it exists
        await asyncio.wait([write])
        _withdraw(native, ticket, sample.index)
        raise
    finally:
        _students[student] -= 1


def recorded_calls(path: Path):
    """The attempt's recorded calls in order as ``(call_index, http_status, prompt_ids, generated_ids)``: the status
    is None without an answer, such as the call still running when the attempt ended, and the IDs are None unless a
    200 answer carries the IDs of its token usage."""
    for request in sorted(path.glob("call_*.request.json"), key=lambda p: int(p.name[5:].split(".")[0])):
        stem = request.name.split(".")[0]
        response = path / f"{stem}.response.json"
        if not response.exists():
            yield int(stem[5:]), None, None, None
            continue
        yield int(stem[5:]), *recorded_answer(response)


def recorded_answer(response: Path) -> tuple[int, list[int] | None, list[int] | None]:
    """A recorded answer's HTTP status, prompt and generated IDs, these None unless a 200 answer carries the IDs of its
    token usage."""
    record = json.loads(response.read_text())
    try:
        body = json.loads(record["body"]) if record["http_status"] == 200 else {}
    except ValueError:
        # a broken answer costs its call's targets, not the attempt's other records
        body = {}
    # the student engines return both (--return-input-ids, --return-output-ids)
    sglext, usage = body.get("sglext") or {}, body.get("usage") or {}
    prompt, outputs = sglext.get("input_ids"), sglext.get("output_ids")
    if (
        prompt is None
        or not outputs
        or len(prompt) != usage.get("prompt_tokens")
        or len(outputs[0]) != usage.get("completion_tokens")
    ):
        return record["http_status"], None, None
    return record["http_status"], prompt, outputs[0]


def damage(calls: list, record: dict, result: dict) -> str | None:
    """Why the recorded calls may lack targets of the attempt, None if they hold all of them. The executor's done
    record lists each call's final HTTP status and output count as the native accounting knows them (None unknown):
    a call without IDs must have a known zero output, except the last one while neither its record nor the done record
    shows an answer: it may still have been running; a call with IDs must have its known output. A complete count in
    ``result.json`` is exactly the IDs' output tokens, an incomplete one the tokens of the calls it counted, so the
    IDs hold at least that many."""
    if "calls" not in record:
        return f"evidence: {record.get('evidence_error')}"
    indices = [index for index, *_ in calls]
    if indices != list(range(len(calls))) or [index for index, *_ in record["calls"]] != indices:
        return f"call indices {indices}"
    for (index, status, prompt, output), (_, recorded, known) in zip(calls, record["calls"], strict=True):
        running = status is None and recorded is None and index == len(calls) - 1
        if prompt is None and known != 0 and not running:
            return f"call {index}: status {status}, output tokens {known}"
        if output is not None and known != len(output):
            return f"call {index}: generated IDs {len(output)}, output tokens {known}"
    generated = sum(len(output) for *_, output in calls if output is not None)
    total, complete = result.get("output_tokens"), result.get("token_count_complete") is True
    if (complete and generated != total) or (type(total) is int and generated < total):
        return f"generated IDs {generated}, output tokens {total}"
    return None


def pack(calls) -> tuple[list[tuple[list[int], list[list[int]]]], dict]:
    """The chains with targets as ``(tokens, opd_calls)``, each cut after its last target, and the attempt's pack
    counts: a transition is a pair of observed calls with adjacent indices, a mismatch one whose later prompt does not
    start with the chain so far, and ``extra_prefix_tokens`` sums the full prompts of the chains started after the
    first, which the teacher and the trainer compute again."""
    chains, tokens, previous = [], None, None
    counts = dict.fromkeys(
        ["calls", "observed", "transitions", "mismatches", "generated_tokens", "extra_prefix_tokens"], 0
    )
    for call_index, prompt, output in calls:
        counts["calls"] += 1
        if prompt is None:
            continue
        counts["observed"] += 1
        counts["generated_tokens"] += len(output)
        joined = tokens is not None and prompt[: len(tokens)] == tokens
        if joined:
            tokens.extend(prompt[len(tokens) :])
        else:
            counts["extra_prefix_tokens"] += 0 if tokens is None else len(prompt)
            tokens, spans = list(prompt), []
            chains.append((tokens, spans))
        if previous == call_index - 1:
            counts["transitions"] += 1
            counts["mismatches"] += not joined
        previous = call_index
        if output:
            spans.append([call_index, len(tokens), len(tokens) + len(output)])
            tokens.extend(output)
    chains = [(tokens[: spans[-1][2]], spans) for tokens, spans in chains if spans]
    counts["chains"] = len(chains)
    return chains, counts


async def _read_attempt(record: dict) -> tuple[str | None, str | None, list, dict]:
    """The attempt's end state, why its calls may lack targets, its chains and pack counts; runs in a child process,
    off the rollout loop."""
    path = Path(record["attempt_path"])
    result = json.loads((path / "result.json").read_text())
    calls = list(recorded_calls(path))
    chains, counts = pack((index, prompt, output) for index, _, prompt, output in calls)
    end_state, damaged = result["status"], damage(calls, record, result)
    if "verify_timeout" in record and damaged is None:
        # the executor confirmed the worker's cleanup after its final verification gave no verdict in time
        end_state = "verifier_error"
    elif end_state == "infrastructure_error" and damaged is None and _context_filled(path, calls, record, result):
        end_state = "truncated"
    return end_state, damaged, chains, counts


def _context_filled(path: Path, calls: list, record: dict, result: dict) -> bool:
    """The attempt ended at its last call, refused by the student for a prompt that fills its context: the call's own
    answer and the done record both show a 400 without output, and the native error is that 400's, which a cleanup
    error would have replaced. The context is the root's ``context_length``, as the native agent's capacity retry
    binds it."""
    if not calls or result.get("error") != "RuntimeError: Inference HTTP 400":
        return False
    index, status, *_ = calls[-1]
    if status != 400 or record["calls"][-1] != [index, 400, 0]:
        return False
    try:
        message = json.loads(json.loads((path / f"call_{index:04d}.response.json").read_text())["body"])["message"]
        match = CONTEXT_FILLED.fullmatch(message)
    except (ValueError, KeyError, TypeError):
        return False
    if match is None:
        return False
    # the attempt's path relative to its root
    root = path.parents[len(Path(result["trajectory_path"]).parts) - 1]
    context = json.loads((root / "config.json").read_text())["context_length"]
    return int(match[2]) == context and int(match[1]) >= context


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    try:
        return await _generate(input)
    except NonRetryableError:
        raise
    except Exception as error:
        # an error outside the attempt's own records fails every later attempt the same way: the rollout loop ends the
        # run only on a NonRetryableError, and draws replacements on any other error
        raise NonRetryableError(f"Native attempt {input.sample.index}: {type(error).__name__}: {error}") from error


async def _generate(input: GenerateFnInput) -> GenerateFnOutput:
    sample, args, scores = input.sample, input.state.args, None
    if args.opd_teacher_incremental:
        # with the reward function's own arguments, as rm_hub passes them, once for the process's args
        global _rm_config
        if _rm_config[0] is not args:
            _rm_config = (args, compute_custom_function_config(args, args.custom_rm_path))
        scores = SourceScores(_rm_config[1], sample)
    try:
        record = await run_attempt(input.state, sample, scores)
        if scores is not None:
            await scores.halt()
    except BaseException:
        if scores is not None and scores.task is not None:
            scores.task.cancel()
        raise
    end_state, damaged, (chains, counts) = None, None, pack([])
    if record is not None:
        try:
            read = await call_agent_function(_read_attempt, mode="subproc", record=record)
            end_state, damaged, chains, counts = read
        except Exception as error:
            # an unreadable attempt costs the attempt, not the rollout; its report keeps what the done record knows
            damaged = f"unreadable: {type(error).__name__}: {error}"
            end_state, counts["calls"] = record.get("end_state"), len(record.get("calls") or [])
    trained = end_state in TRAINED_END_STATES and damaged is None and bool(chains)
    logger.info(
        "opd_attempt_pack %s",
        json.dumps(
            {
                "sample_index": sample.index,
                "family": sample.metadata["family"],
                "task_id": sample.metadata["task_id"],
                "end_state": end_state,
                "damaged": damaged,
                "trained": trained,
                **counts,
                "t": time.time(),
            }
        ),
    )
    if not trained:
        # no teacher call and no target: with a set reward the row passes the rollout's filters as it is
        drop_targets(sample)
        sample.metadata["end_state"], sample.reward = end_state, 0.0
        return GenerateFnOutput(samples=sample)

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
    if scores is not None and scores.url is not None:
        # for reward_func; those of an attempt that trains nothing go with it, their work counted in their log lines
        early_rows[sample.index] = scores.url, scores.rows
    return GenerateFnOutput(samples=samples)


def add_arguments(parser):
    parser.add_argument("--opd-native-dir", required=True, help="The <run>/native directory of the executors")
    parser.add_argument(
        "--opd-native-students", type=int, required=True, help="Student engines, native/student-<j>.json"
    )
    parser.add_argument(
        "--opd-teacher-incremental",
        action="store_true",
        help="Score each answered call with the teacher while its attempt runs, not after it ended",
    )


generate.add_arguments = add_arguments
