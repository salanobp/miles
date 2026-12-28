"""On-policy distillation on native sandbox attempts, as the ``--custom-generate-function-path``.

Each training sample (``metadata`` with ``family`` and ``task_id``) runs one attempt of its task in the rollout
pipeline's runtime root of its family; the pipeline's agent talks to a student engine and records every call's request
and answer. The recorded calls become chains to distill with ``miles.rollout.opd_sparse_teacher.reward_func``: a chain
starts at a call's prompt and takes the call's generated IDs as targets; the next call joins it while its prompt
continues the previous call's prompt and generated IDs, up to small replacements where the template renders them anew
(``native_read.continuation``), adding the new context masked and keeping the generated IDs, else it starts a new chain
at its own full prompt. An attempt that cannot train stays in the batch as one short row without targets, so that every
rollout trains on the attempts it drew and none it drew instead. Every attempt logs one ``opd_attempt_pack {json}``
line, trained or not. With ``--opd-teacher-incremental`` the teacher scores each answered call while the attempt runs
(``SourceScores``), in its chain as far as it goes, and the reward function takes those rows; with
``--opd-teacher-token-budgets`` as well, only an attempt that answered call ``EARLY_CALL``, whose teacher then holds the
student's context for it, and the others after they ended.

The attempts run in the resident executors of ``native_pool.py``, which share ``--opd-native-dir`` with this process.
"""

import asyncio
import json
import logging
import os
import socket
import threading
import time
from copy import deepcopy
from pathlib import Path

from examples.on_policy_distillation.golden_sperre import repo_name, reserved
from examples.on_policy_distillation.native_read import _read_attempt, _vocabulary, follow, pack, recorded_answer
from miles.rollout.agentic.agent_function import call_agent_function
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.cohort import COHORT
from miles.rollout.opd_sparse_teacher import SourceScores, drop_targets, early_rows
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.file_utils import atomic_write_text
from miles.utils.retry_utils import NonRetryableError
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# the end states whose recorded calls train: the loss uses no verdict, so an attempt trains whether it is right or
# wrong, cut by its token or wall-clock budget or failed only in verification; an infrastructure error trains nothing
TRAINED_END_STATES = frozenset({"completed", "truncated", "timeout", "verifier_error"})

# this process towards the executors: they run attempts only while its heartbeat is fresh, and a new rollout process
# is a new caller, whose heartbeat stops the attempts of the previous one
CALLER = f"{socket.gethostname()}:{os.getpid()}:{time.time_ns()}"
# running attempts per student engine
_students: list[int] = []
_first_ticket_published = False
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


def _next_answered(path: Path, call: int, chain: list, tokenizer: str) -> tuple[int, tuple | None]:
    """From call ``call`` on, the first recorded answer with generated IDs as ``(call_index, its chain up to its
    generated IDs, their start in it)`` and the call after it, or None and the first call not answered yet: the
    recorder links an answer under its name once it is complete, and a call ended without one once the next call's
    request exists. ``chain`` carries ``pack``'s chain and previous observed call from one read to the next, also
    through the observed calls without generated IDs."""
    while True:
        response = path / f"call_{call:04d}.response.json"
        if response.exists():
            _, prompt, output, _ = recorded_answer(response)
            if prompt is not None:
                tokens, _ = follow(*chain, prompt, tokenizer)
                start = len(tokens)
                tokens.extend(output)
                chain[:] = tokens, (call, prompt, output)
                if output:
                    # a copy: the scoring digests it in a thread while the chain grows
                    return call + 1, (call, tokens[:], start)
        elif not (path / f"call_{call + 1:04d}.request.json").exists():
            return call, None
        call += 1


async def _answered_calls(native: Path, name: str, early: int | None, tokenizer: str):
    """The attempt's answered calls with generated IDs in order as its records show them, read off the rollout loop,
    from the time call ``early`` has a published answer on, if given; an unreadable record ends them, and what it costs
    is told by the read after done."""
    path, call, chain = None, 0, [None, None]
    while True:
        path = path or await asyncio.to_thread(_claimed_path, native, name)
        found = None
        if path is not None and early is not None:
            if await asyncio.to_thread((path / f"call_{early:04d}.response.json").exists):
                early = None
        if path is not None and early is None:
            try:
                call, found = await asyncio.to_thread(_next_answered, path, call, chain, tokenizer)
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
    global _first_ticket_published
    native = Path(state.args.opd_native_dir)
    # no task of a Golden-reserved repository trains; a missing list ends the run at its first attempt
    if repo_name(sample.metadata["family"], sample.metadata["task_id"]) in reserved():
        raise RuntimeError(f"Task {sample.metadata['task_id']} belongs to a Golden-reserved repository")
    if not _students:
        # read once at the start, so that a wrong tokenizer path ends the run instead of each attempt's reading
        _vocabulary(state.args.hf_checkpoint)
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
    stopped = ended = cut = False
    agent_end, done = native / "agent_end" / name, native / "done" / name
    try:
        await asyncio.shield(write)
        if not _first_ticket_published:
            _first_ticket_published = True
            logger.info("First native rollout ticket published at sample %d", sample.index)
        if scores is not None:
            early = EARLY_CALL if scores.args.opd_teacher_token_budgets else None
            scores.follow(_answered_calls(native, name, early, state.args.hf_checkpoint))
        checked = usable = time.monotonic()
        while True:
            await asyncio.sleep(2)
            # in one thread hop, as asyncio's default pool is busy with the attempts' reads
            agent_ended, finished = await asyncio.to_thread(
                lambda: (not ended and agent_end.exists() and agent_end.read_text() == CALLER, done.exists())
            )
            if agent_ended:
                # its worker is dead: back from its student, while its cleanup and pack go on; the rollout's abort of
                # its students at the end of their phase does not stop it anymore
                ended = True
                _students[student] -= 1
                if (cohort := COHORT.get()) is not None:
                    cohort.student_done(sample.index)
            if finished:
                record = json.loads(await asyncio.to_thread(done.read_text))
                if record.get("caller") == CALLER:
                    if stopped or record.get("attempt_path") is None:
                        logger.warning("Native attempt %s did not run to its end: %s", sample.index, record)
                        return None
                    return record
            if state.aborted and not stopped and not ended and not cut:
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
                if scores.rejected and not cut and not ended:
                    # the teacher rejected a call: the attempt ends there, its pool stops the worker, cleans it up and
                    # frees its slot, and its done record trains the calls before that one as a truncated attempt
                    await asyncio.to_thread((native / "stop" / str(sample.index)).write_text, CALLER)
                    cut = True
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
        if not ended:
            _students[student] -= 1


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
    rl = args.loss_type == "policy_loss"
    with_logprobs = rl and args.use_tis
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
    end_state, damaged, (chains, counts) = None, None, pack([], args.hf_checkpoint)
    if record is not None:
        try:
            read = await call_agent_function(
                _read_attempt,
                mode="subproc",
                record=record,
                tokenizer=args.hf_checkpoint,
                rl=rl,
                with_logprobs=with_logprobs,
            )
            end_state, damaged, chains, counts = read
        except Exception as error:
            # an unreadable attempt costs the attempt, not the rollout; its report keeps what the done record knows
            damaged = f"unreadable: {type(error).__name__}: {error}"
            end_state, counts["calls"] = record.get("end_state"), len(record.get("calls") or [])
        if scores is not None and scores.rejected:
            # ended at the teacher's rejection: reward_func cuts its chains before the rejected call
            end_state = "truncated"
    trained = end_state in TRAINED_END_STATES and damaged is None and bool(chains)
    # the attempt's class, whose share of the loss each step logs (sparse_reverse_kl_loss_function): 2 a loop of the
    # datasets' rule whatever ended it, else 0 ended by the agent, verified or not, or 1 cut by a token or time budget
    opd_class = 2 if counts.get("loop") else 0 if end_state in ("completed", "verifier_error") else 1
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
    if rl:
        # A start error can have created a result directory without ever reaching a model call.
        no_attempt = record is None or (end_state == "infrastructure_error" and record.get("calls") == [])
        sample.metadata["opd_no_attempt"] = no_attempt
        sample.reward = float(counts.get("solved", 0))
        if not no_attempt:
            sample.metadata["opd_solved"] = int(sample.reward)
    if not trained:
        # no teacher call and no target: with a set reward the row passes the rollout's filters as it is
        drop_targets(sample, teacher=not rl)
        sample.metadata["end_state"], sample.metadata["opd_class"] = end_state, opd_class
        if not rl:
            sample.reward = 0.0
        if with_logprobs:
            sample.rollout_log_probs = [0.0]
        return GenerateFnOutput(samples=sample)

    samples = []
    for tokens, calls, *logprobs in chains:
        chain = deepcopy(sample)
        if with_logprobs:
            (chain.rollout_log_probs,) = logprobs
        prompt_length = calls[0][1]
        chain.tokens, chain.response, chain.response_length = tokens, "", len(tokens) - prompt_length
        chain.loss_mask = [0] * chain.response_length
        for _, start, end in calls:
            chain.loss_mask[start - prompt_length : end - prompt_length] = [1] * (end - start)
        chain.metadata = {**sample.metadata, "opd_calls": calls, "end_state": end_state, "opd_class": opd_class}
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
