"""One rollout of native attempts along the production rollout function: ``InferenceRolloutFn`` draws its attempts
once, ``generate_and_rm`` runs each through ``native_attempt.generate`` against a stand-in executor, which publishes
the done records of recorded attempts through the native accounting, and scores the trainable ones with
``opd_sparse_teacher.reward_func`` against a stand-in teacher, or replicas of it; the rollout's prefilters keep
every attempt, trained or not, and the rollout side converts and splits the batch for two DP ranks. With
``--opd-teacher-incremental`` the teacher scores the calls while their attempts run, to the same batch, also on
teachers that admit the attempts by their tokens, and with the calls still missing after an attempt sent in blocks,
also once the teacher rejects one. A rollout of which no attempt started ends the run at its conversion.
Under ``--opd-cohort-overlap``, three rollouts through ``train_async.py`` and the rollout executor train the batches
they train without, each on data at most one update old.
"""

import asyncio
import json
import logging
import os
import shutil
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import orjson
import pytest
import requests
import torch
import train_async
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from tests.fast.backends.fsdp_utils.test_sparse_reverse_kl_step import VOCAB, _on_rank, _wire_response
from tests.fast.examples.on_policy_distillation.test_native_attempt import CHAINS, NUDGE, SYSTEM, TOOL_1, TOOL_2, _done
from tests.fast.examples.on_policy_distillation.test_native_attempt import TOKENIZER
from tests.fast.examples.on_policy_distillation.test_native_attempt import _finish, _record
from tests.fast.fixtures.driver_fakes import FakeInferenceController, FakeObjectStore, FakeTrainingModel
from tests.fast.fixtures.rollout_fixtures import _build_args, _with_miles_router, _write_jsonl
from tests.fast.rollout.inference_rollout.integration.utils import MODULAR_ROLLOUT_BASE_ARGV, load_and_call_train

from examples.on_policy_distillation import native_attempt
from examples.on_policy_distillation.native_read import pack, recorded_calls
from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.training_utils.loss.hub.sparse_reverse_kl import TOP_K
from miles.ray.rollout.rollout_data_conversion import postprocess_rollout_data
from miles.ray.rollout.rollout_executor import RolloutExecutor
from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data, split_train_data_by_dp
from miles.rollout import opd_sparse_teacher
from miles.rollout.base_types import GenerateFnInput
from miles.utils import async_utils, object_store
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.async_utils import with_disposer
from miles.utils.function_registry import load_function
from miles.utils.file_utils import atomic_write_text
from miles.utils.http_utils import find_available_port
from miles.utils.misc import SingletonMeta
from miles.utils.orchestration_utils import ArgvOrchestratorStartupInfo
from miles.utils.test_utils.mock_sglang_server import with_mock_server
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer
from miles.utils.types import Sample, SampleLineage

# the attempts by the sample index the rollout draws: 0 ended in an infrastructure error after one answered call, 1
# trains three chains (calls 2 and 3 start new ones), 2 lost the answer of its middle call, 3 is attempt 1 without its
# last call and the teacher rejects its second chain, so that it trains its first as a truncated attempt, 4 never started, 5 has no answer with generated IDs, and 6 is
# attempt 3 without the rejection, whose first request meets a 503; 0 and 1 run the same task
ATTEMPTS = 7
TRAINED, REJECTED, NEVER_STARTED, RETRIED = 1, 3, 4, 6
CALLS = [
    (0, SYSTEM, [21, 22, 23]),
    (1, SYSTEM + [21, 22, 23] + TOOL_1, [24, 25]),
    (2, TOOL_2, [26]),
    (3, NUDGE, [27, 28, 29]),
]
# CALLS with call 0's answer "<=>" rendered anew in call 1's prompt, "<" and "=" as "<=", and after call 3 a call
# without generated IDs, whose context the next call leaves out: the chain on call 3 ends there, also for the teacher
# while the attempt runs
TOLERATED_CALLS = [
    (0, SYSTEM, [27, 28, 29]),
    (1, SYSTEM + [7946, 29] + TOOL_1, [24, 25]),
    CALLS[2],
    CALLS[3],
    (4, NUDGE + [7946, 29] + TOOL_1, []),
    (5, NUDGE + [7946, 29] + TOOL_2, [30, 31]),
]
# the real calls of native_chains.json: a thinking block rendered empty with </think>, then a </think> inserted
REAL_CALLS = [(i, prompt, output) for i, (prompt, output) in enumerate(CHAINS["rerendered_turns"]["records"])]
# with --opd-teacher-incremental, an attempt's records from its call ``first`` on and its end follow only once the
# teacher answered ``answers`` of its requests, so that it scores them while the attempt runs: attempt 1 with a tool
# step open, 3 up to its rejection, 6 all its calls with the retry and the one that starts its second chain, 0 and 2,
# which train nothing, all their calls
HOLDS = {0: (1, 1), 1: (1, 1), 2: (3, 2), 3: (3, 3), 6: (3, 4)}
# what happened, in order: each attempt's claim and done record and each teacher request, as ``kind:index``
EVENTS: list[str] = []


def _attempts(path: Path, calls: list = CALLS) -> dict[int, Path]:
    paths = {index: path / str(index) for index in range(ATTEMPTS) if index != NEVER_STARTED}
    for attempt in paths.values():
        attempt.mkdir()
    _record(paths[0], 0, SYSTEM, [11, 12, 13])
    _finish(paths[0], "infrastructure_error", output_tokens=3)
    for index, calls in [(TRAINED, calls), (REJECTED, calls[:3]), (RETRIED, calls[:3])]:
        for call_index, prompt, output in calls:
            _record(paths[index], call_index, prompt, output)
        _finish(paths[index], "completed", output_tokens=sum(len(output) for *_, output in calls))
    _record(paths[2], 0, SYSTEM, [31])
    _record(paths[2], 1, SYSTEM + [31] + TOOL_1, None)
    _record(paths[2], 2, SYSTEM + [31] + TOOL_1 + [32] + TOOL_2, [33])
    _finish(paths[2], "completed", output_tokens=3)
    _record(paths[5], 0, SYSTEM, [], status=400)
    _finish(paths[5], "completed", output_tokens=0)
    return paths


def _executor(native: Path, staged: Path, holds: dict, answered: tuple, released: dict, stop: threading.Event):
    """A pool that takes every ticket as ``native_pool`` does, names the attempt's records in its claim and runs it;
    an attempt without staged records never starts."""
    running = native / "running" / "job-1"
    while not stop.wait(0.2):
        for ticket in native.glob("tickets/[!.]*.json"):
            os.rename(ticket, running / ticket.name)
            claimed = json.loads((running / ticket.name).read_text())
            EVENTS.append(f"claim:{claimed['sample_index']}")
            if (staged / str(claimed["sample_index"])).exists():
                claimed["attempt_path"] = str(native.parent / "attempts" / str(claimed["sample_index"]))
                atomic_write_text(running / ticket.name, json.dumps(claimed))
            run = (native, staged, claimed, holds, answered, released)
            threading.Thread(target=_attempt, args=run, daemon=True).start()


def _attempt(native: Path, staged: Path, claimed: dict, holds: dict, answered: tuple, released: dict):
    """Publishes the attempt's records as the recorder links them, under its hold, and then its done record."""
    index, name = claimed["sample_index"], f"{claimed['sample_index']}.json"
    if "attempt_path" not in claimed:
        outcome = {"end_state": None, "reason": "step_start_refused"}
    else:
        path = Path(claimed["attempt_path"])
        path.mkdir()
        files = sorted((staged / str(index)).iterdir())
        if index in holds:
            first, answers = holds[index]
            before = [file for file in files if file.name.startswith("call_") and int(file.name[5:9]) < first]
            for file in before:
                os.link(file, path / file.name)
            deadline = time.monotonic() + 60
            while (heard := sum(entry[0] == str(index) for entry in answered[0] + answered[1])) < answers:
                if time.monotonic() > deadline:
                    break
                time.sleep(0.1)
            released[index] = heard >= answers
            files = files[len(before) :]
        for file in files:
            os.link(file, path / file.name)
        outcome = _done(path)
    record = {**claimed, "name": Path(name).stem, "job": "job-1", "host": "stand-in", "stop_reason": None}
    atomic_write_text(native / "done" / name, json.dumps({**record, **outcome}))
    EVENTS.append(f"done:{index}")
    (native / "running" / "job-1" / name).unlink()


def _too_long(salt: str, tokens: list[int], start: int) -> bool:
    """The chain of attempt ``REJECTED`` that starts at ``TOOL_2``, and its copies'."""
    return int(salt) % ATTEMPTS == REJECTED and tokens[: len(TOOL_2)] == TOOL_2


def _teacher(
    answered: list,
    seen: threading.Event,
    other: threading.Event | None = None,
    held: tuple[set[str], threading.Event] | None = None,
    rejects=_too_long,
) -> FastAPI:
    """The patched SGLang's prefill: each scored position's first Top-64 ID is the token it predicts, so a row tells
    its target. It rejects the requests ``rejects`` names by cache salt, IDs and logprob start as too long and answers
    the first request of attempt ``RETRIED`` with a 503, as it does for their copies. As one of two replicas, a request
    waits until the ``other`` has one too: at one attempt per teacher at a time, both then score at once. A request of
    an attempt ``held`` names waits for its event."""
    g = torch.Generator().manual_seed(0)
    base = 2 * torch.randn(VOCAB, generator=g, dtype=torch.float64)
    app = FastAPI()

    @app.post("/generate")
    async def generate(http_request: Request):
        body = await http_request.body()
        request = orjson.loads(body)
        tokens, salt = request["input_ids"], request["cache_salt"]
        EVENTS.append(f"request:{salt}")
        if held is not None and salt in held[0]:
            await asyncio.to_thread(held[1].wait, 600)
        seen.set()
        together = other is None or await asyncio.to_thread(other.wait, 60)
        rejected = rejects(salt, tokens, request["logprob_start_len"])
        retried = int(salt) % ATTEMPTS == RETRIED and all(entry[0] != salt for entry in answered)
        status = 400 if rejected else 503 if retried else 200
        answered.append((salt, len(tokens), status, together, body))
        if status != 200:
            return JSONResponse({"error": {"message": "stand-in"}}, status_code=status)
        teacher = {}
        for position in range(request["logprob_start_len"] + 1, len(tokens)):
            teacher[position] = base.clone()
            teacher[position][tokens[position]] += 30
        return JSONResponse(_wire_response(request, teacher, f"req-{len(answered)}"))

    return app


def _rollout(
    path: Path,
    replica: bool,
    incremental: bool,
    budgets: list[int] | None = None,
    start: bool = True,
    holds: dict | None = None,
    held: tuple[set[str], threading.Event] | None = None,
    argv: tuple[str, ...] = (),
    call=load_and_call_train,
    calls: list = CALLS,
    rejects=_too_long,
):
    """One rollout of the attempts staged under ``path``: the sample indices it drew, its output and arguments, each
    teacher's requests, and, ``incremental``, whether the teacher's answers released each hold within 60 s. With
    ``budgets``, a teacher for each, which admit the attempts by their tokens. Without ``start``, no attempt starts.
    ``call`` runs on the production flags and ``argv`` instead of the one rollout, with ``holds`` instead of
    ``HOLDS``, the teachers holding the requests of the attempts ``held`` names; the attempts answer ``calls`` instead
    of ``CALLS`` and the teachers reject the requests ``rejects`` names."""
    native, staged = path / "native", path / "staged"
    for directory in ("tickets", "done", "stop", "pools", "running/job-1"):
        (native / directory).mkdir(parents=True)
    (path / "attempts").mkdir()
    staged.mkdir()
    EVENTS.clear()
    if start:
        _attempts(staged, calls)
    data_path = str(path / "data.jsonl")
    tasks = ["task-a", "task-a", "task-b", "task-c", "task-d", "task-e", "task-f"]
    # the harness reads a label key, which the production prompt data lacks
    rows = [{"input": task, "label": None, "metadata": {"family": "r2e_gym", "task_id": task}} for task in tasks]
    _write_jsonl(data_path, rows)

    # --rm-url's teacher and its replicas
    answered, seen = ([], [], []), (threading.Event(), threading.Event(), threading.Event())
    teachers = [
        UvicornThreadServer(
            _teacher(answered[i], seen[i], seen[1 - i] if replica and not budgets else None, held, rejects),
            host="127.0.0.1",
            port=find_available_port(24000 + 1000 * i),
        )
        for i in range(len(budgets) if budgets else 2 if replica else 1)
    ]
    stop, released = threading.Event(), {}
    run = (native, staged, holds if holds is not None else HOLDS if incremental else {}, answered, released, stop)
    executor = threading.Thread(target=_executor, args=run, daemon=True)
    SingletonMeta.clear_all_instances()
    # each rollout has its own event loop, and a teacher may come back at an earlier one's port
    opd_sparse_teacher._teacher_slots.cache_clear()
    opd_sparse_teacher._teacher_tokens.cache_clear()
    for teacher in teachers:
        teacher.start()
    executor.start()
    try:
        with with_mock_server() as mock_server:
            # the production flags of miles-cmd.sh that reach the rollout and its split
            extra_argv = MODULAR_ROLLOUT_BASE_ARGV + [
                "--hf-checkpoint",
                TOKENIZER,
                "--custom-generate-function-path",
                "examples.on_policy_distillation.native_attempt.generate",
                "--opd-native-dir",
                str(native),
                "--opd-native-students",
                "1",
                *(["--opd-teacher-incremental"] if incremental else []),
                "--custom-rm-path",
                "miles.rollout.opd_sparse_teacher.reward_func",
                "--rm-url",
                f"{teachers[0].url}/generate",
                *(["--opd-teacher-replica-url", *[f"{t.url}/generate" for t in teachers[1:]]] if replica else []),
                *(["--opd-teacher-token-budgets", *map(str, budgets)] if budgets else []),
                "--opd-teacher-concurrency",
                "1",
                "--loss-type",
                "sparse_reverse_kl",
                "--calculate-per-token-loss",
                "--micro-batch-size",
                "1",
                "--global-batch-size",
                str(ATTEMPTS),
                "--rollout-batch-size",
                str(ATTEMPTS),
                "--no-rollout-shuffle",
                *argv,
            ]
            args = _build_args(data_path=data_path, router_port=find_available_port(20000), extra_argv=extra_argv)
            with _with_miles_router(args) as router:
                added = requests.post(f"{router.url}/add_worker", params={"url": mock_server.url}, timeout=5.0)
                added.raise_for_status()
                data_source = load_function(args.data_source_path)(args)
                drawn, get_samples = [], data_source.get_samples

                def draw(num_samples):
                    groups = get_samples(num_samples)
                    drawn.append([sample.index for group in groups for sample in group])
                    return groups

                data_source.get_samples = draw
                output = call(args, data_source)
    finally:
        stop.set()
        for teacher in teachers:
            teacher.stop()
        SingletonMeta.clear_all_instances()
    return drawn, output, args, answered, released


def _chains(output) -> list[list[Sample]]:
    return [group[0] if isinstance(group[0], list) else group for group in output.samples]


def _split(monkeypatch, args, output) -> tuple[dict, list[dict]]:
    """The rollout side: the batch as train data, split for two DP ranks."""
    _on_rank(monkeypatch, rank=0, dp_size=2)
    trainer = object.__new__(FSDPTrainRayActor)
    trainer.args = args
    config = trainer.train_parallel_config
    rows, metadata = postprocess_rollout_data(args, output.samples, train_parallel_config=config)
    train_data = convert_samples_to_train_data(args, rows, metadata, None, None)
    return train_data, split_train_data_by_dp(args, train_data, config)


# an attempt holds its 75 tokens: two at once on --rm-url's teacher, one on the second, and one alone on the third
@pytest.mark.parametrize(
    "replica, budgets",
    [(False, None), (True, None), (True, [150, 100, 74])],
    ids=["one_teacher", "two_teachers", "token_budgets"],
)
def test_a_rollout_trains_on_every_attempt_it_drew_and_on_no_other(tmp_path, monkeypatch, replica, budgets):
    drawn, output, args, answered, _ = _rollout(tmp_path, replica, incremental=False, budgets=budgets)

    # one draw of the rollout's attempts, and one result for each of them: no replacement
    assert drawn == [list(range(ATTEMPTS))]
    samples = _chains(output)
    assert [[chain.index for chain in chains] for chains in samples] == [[0], [1] * 3, [2], [3] * 2, [4], [5], [6] * 2]
    for index, chains in enumerate(samples):
        assert [chain.lineage.source_sample_index for chain in chains] == [index] * len(chains)
        assert all(chain.reward == 0.0 for chain in chains)
        if index in (TRAINED, RETRIED):
            assert all(chain.status == Sample.Status.COMPLETED and not chain.remove_sample for chain in chains)
            continue
        if index == REJECTED:
            # the calls before the rejected one train as a truncated attempt, the rejected chain nothing
            kept, chains = chains[0], chains[1:]
            assert kept.status == Sample.Status.COMPLETED and not kept.remove_sample
            assert kept.metadata["opd_calls"] == [[0, 40, 43], [1, 73, 75]] and kept.tokens == CALLS[1][1] + [24, 25]
            assert [(c.metadata["end_state"], c.metadata["opd_class"]) for c in (kept, *chains)] == [("truncated", 1)] * 2
        for chain in chains:
            assert (chain.tokens, chain.loss_mask, chain.metadata["opd_calls"]) == ([0, 0], [0], [])
            assert chain.status == Sample.Status.FAILED and chain.remove_sample
            assert chain.teacher_top_ids.shape == (0, TOP_K) and chain.teacher_extra_log_probs.shape[0] == 0
    # the teachers scored only the trainable attempts, each call once by its prefix length; the rejected attempt's
    # answered first chain stays counted as teacher work, and the 503 is retried
    trained = [("1", 43, 200), ("1", 75, 200), ("1", 21, 200), ("1", 15, 200)]
    rejected = [("3", 43, 200), ("3", 75, 200), ("3", 21, 400)]
    retried = [("6", 43, 503), ("6", 43, 200), ("6", 75, 200), ("6", 21, 200)]
    scored = [entry[:3] for requests in answered for entry in requests]
    assert sorted(scored) == sorted(trained + rejected + retried)
    # the retry sent the identical request to the same teacher
    retries = {body for requests in answered for salt, length, *_, body in requests if (salt, length) == ("6", 43)}
    assert len(retries) == 1
    if budgets:
        # each attempt on one teacher with all its chains and tries, its tokens given back at its end
        assert all(sum(any(entry[0] == salt for entry in requests) for requests in answered) == 1 for salt in "136")
        teacher_args = compute_custom_function_config(args, args.custom_rm_path)
        urls = (teacher_args.rm_url, *teacher_args.opd_teacher_replica_url)
        assert teacher_args.opd_teacher_token_budgets == budgets and len(urls) == 3
        # the admission's one record of the three teachers' tokens
        assert opd_sparse_teacher._teacher_tokens.cache_info().currsize == 1
        assert list(opd_sparse_teacher._teacher_tokens(urls)[1].values()) == [0, 0, 0]
        assert opd_sparse_teacher._teacher_tokens.cache_info().currsize == 1
    elif replica:
        # an even source on --rm-url, the odd ones on the replica, each with all its chains and tries; at one
        # attempt per teacher both scored at once
        assert {entry[0] for entry in answered[0]} == {"6"} and {entry[0] for entry in answered[1]} == {"1", "3"}
        assert all(entry[3] for entry in answered[0] + answered[1])

    # the rollout side: eleven rows of seven attempts in one step, a filler row evens out the two DP ranks; every row's
    # teacher rows are its targets, and only attempts 1, 3 and 6 have any
    train_data, shards = _split(monkeypatch, args, output)
    assert train_data["rollout_ids"] == [0, 1, 1, 1, 2, 3, 3, 4, 5, 6, 6]
    assert [shard["num_microbatches"] for shard in shards] == [[6], [6]]
    targets = []
    for shard in shards:
        for index, tokens, length, mask, top_ids in zip(
            shard["sample_indices"],
            shard["tokens"],
            shard["response_lengths"],
            shard["loss_masks"],
            shard["teacher_top_ids"],
            strict=True,
        ):
            trained = np.asarray(tokens[len(tokens) - length :])[np.asarray(mask, bool)]
            assert np.asarray(top_ids).reshape(-1, TOP_K)[:, 0].tolist() == trained.tolist()
            if trained.size:
                assert index in (TRAINED, REJECTED, RETRIED)
                targets.extend(trained.tolist())
    assert sum(list(shard["sample_indices"]).count(-1) for shard in shards) == 1
    assert sorted(targets) == sorted(token for *_, output in CALLS + CALLS[:3] + CALLS[:2] for token in output)


def test_a_rollout_of_which_no_attempt_started_ends_the_run_before_its_split(tmp_path, monkeypatch):
    drawn, output, args, answered, _ = _rollout(tmp_path, replica=False, incremental=False, start=False)

    # one draw of the rollout's attempts, each a row without targets, and no request to the teacher
    assert drawn == [list(range(ATTEMPTS))]
    assert [[chain.loss_mask for chain in chains] for chains in _chains(output)] == [[[0]]] * ATTEMPTS
    assert answered == ([], [], [])
    with pytest.raises(RuntimeError, match="^OPD rollout has zero trainable target positions$"):
        _split(monkeypatch, args, output)


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    return a == b


# with token budgets, an attempt's calls are scored while it runs from its first answer on, each attempt holding the
# student's context on one teacher; the trained attempts' calls continue their chains on answers rendered anew, made up
# or the real ones of native_chains.json
@pytest.mark.parametrize("budgets", [None, [10**6, 10**6]], ids=["two_teachers", "token_budgets"])
@pytest.mark.parametrize("calls", [TOLERATED_CALLS, REAL_CALLS], ids=["tolerated", "real"])
def test_scoring_the_calls_while_their_attempts_run_trains_the_same_batch_on_the_same_requests(
    tmp_path, monkeypatch, budgets, calls
):
    monkeypatch.setattr("examples.on_policy_distillation.native_attempt.EARLY_CALL", 0)
    late = _rollout(tmp_path / "late", replica=True, incremental=False, budgets=budgets, calls=calls)
    drawn, output, args, answered, released = _rollout(
        tmp_path / "incremental", replica=True, incremental=True, budgets=budgets, calls=calls
    )

    # the teacher answered each held attempt's calls before its end; reward_func took every scored row
    assert released == {index: True for index in HOLDS}
    assert opd_sparse_teacher.early_rows == {}
    assert drawn == late[0]
    # each teacher got the late scoring's requests, byte for byte and each once, plus those of attempts 0 and 2; with
    # token budgets the teachers together, each attempt on one, and none holds tokens after the rollout
    groups = list(zip(late[3], answered, strict=True))
    if budgets:
        groups = [(late[3][0] + late[3][1], answered[0] + answered[1])]
        assert all(sum(any(entry[0] == salt for entry in requests) for requests in answered) == 1 for salt in "01236")
        teacher_args = compute_custom_function_config(args, args.custom_rm_path)
        urls = (teacher_args.rm_url, *teacher_args.opd_teacher_replica_url)
        assert opd_sparse_teacher._teacher_tokens.cache_info().currsize == 1
        assert list(opd_sparse_teacher._teacher_tokens(urls)[1].values()) == [0, 0]
    for teacher, (late_answered, early_answered) in enumerate(groups):
        late_requests = Counter((salt, length, status, body) for salt, length, status, _, body in late_answered)
        early_requests = Counter((salt, length, status, body) for salt, length, status, _, body in early_answered)
        assert not late_requests - early_requests
        extra = [("0", 43, 200), ("2", 41, 200), ("2", 93, 200)] if teacher == 0 else []
        assert sorted(entry[:3] for entry in (early_requests - late_requests).elements()) == extra
    # every request scores one answered call on its chain up to its generated IDs, from the first generated ID on
    scored = {
        (str(index), tuple(tokens[:end]), start - 1)
        for index in range(ATTEMPTS)
        if index != NEVER_STARTED
        for tokens, spans in pack(
            ((i, p, o) for i, _, p, o in recorded_calls(tmp_path / "late" / "staged" / str(index))), TOKENIZER
        )[0]
        for _, start, end in spans
    }
    for salt, *_, body in late[3][0] + late[3][1] + answered[0] + answered[1]:
        request = orjson.loads(body)
        assert (salt, tuple(request["input_ids"]), request["logprob_start_len"]) in scored

    # the same chains with the same teacher rows, Top-64 IDs and logprobs, specials and tail, each row at its target,
    # and the same batch on each DP rank
    for late_chains, chains in zip(_chains(late[1]), _chains(output), strict=True):
        assert len(late_chains) == len(chains)
        for late_chain, chain in zip(late_chains, chains):
            fields = ("index", "tokens", "loss_mask", "metadata", "status", "reward", "remove_sample", "lineage")
            assert [getattr(late_chain, name) for name in fields] == [getattr(chain, name) for name in fields]
            for name in ("teacher_top_ids", "teacher_top_log_probs", "teacher_extra_log_probs"):
                assert np.array_equal(getattr(late_chain, name), getattr(chain, name))
            response = np.asarray(chain.tokens[len(chain.tokens) - chain.response_length :])
            assert chain.teacher_top_ids[:, 0].tolist() == response[np.asarray(chain.loss_mask, bool)].tolist()
    late_shards, shards = _split(monkeypatch, late[2], late[1])[1], _split(monkeypatch, args, output)[1]
    for late_shard, shard in zip(late_shards, shards, strict=True):
        assert late_shard.keys() == shard.keys()
        for key in shard:
            assert _same(late_shard[key], shard[key]), key


# one chain of three calls, a tool's answer between each two, and the nudge's chain
BLOCK_CALLS = [
    (0, SYSTEM, [21, 22, 23]),
    (1, SYSTEM + [21, 22, 23] + TOOL_1, [24, 25]),
    (2, SYSTEM + [21, 22, 23] + TOOL_1 + [24, 25] + TOOL_2, [26]),
    (3, NUDGE, [27, 28, 29]),
]


def _block_rejects(salt: str, tokens: list[int], start: int) -> bool:
    """Of attempt ``TRAINED`` the requests up to ``TOOL_2``'s answer, its block and its call 2, of attempt ``REJECTED``
    those that score ``TOOL_2``, its block."""
    if int(salt) % ATTEMPTS == TRAINED:
        return TOOL_2[0] in tokens
    return int(salt) % ATTEMPTS == REJECTED and TOOL_2[0] in tokens[start + 1 :]


def test_the_calls_missing_after_an_attempt_train_the_same_batch_sent_as_blocks_and_one_by_one_once_rejected(
    tmp_path, monkeypatch
):
    """Attempts 1, 3 and 6 answer one chain of calls 0 to 2, attempt 1 also call 3 in a chain of its own; the scoring
    while they run answers call 0 and sees no later call before their end. In blocks of up to 1024 rows each sends its
    calls 1 and 2 as one request: 6 trains on it, the teacher rejects those of 1 and 3, whose calls then go one by one,
    3's answered, 1's call 2 rejected, which cuts its attempt after call 1, as it does with each call sent alone."""
    monkeypatch.setattr("examples.on_policy_distillation.native_attempt.EARLY_CALL", 0)
    answered_calls = native_attempt._answered_calls

    async def first_call(native, name, early, tokenizer):
        # the attempt ends before the scoring sees its next call, as for calls answered shortly before an end
        async for found in answered_calls(native, name, early, tokenizer):
            yield found
            await asyncio.Event().wait()

    monkeypatch.setattr(native_attempt, "_answered_calls", first_call)
    # an attempt's records after call 0 and its end follow call 0's answer, after the 503 for attempt 6
    holds = {0: (1, 1), 1: (1, 1), 2: (1, 1), 3: (1, 1), RETRIED: (1, 2)}
    # the scorer's lines, on its own logger: the rollout configures the root logger anew
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    monkeypatch.setattr(opd_sparse_teacher.logger, "handlers", [handler])
    runs = []
    for rows in (0, 1024):
        records.clear()
        run = _rollout(
            tmp_path / str(rows),
            replica=False,
            incremental=True,
            budgets=[10**6],
            holds=holds,
            argv=("--opd-teacher-catchup-block-rows", str(rows)),
            calls=BLOCK_CALLS,
            rejects=_block_rejects,
        )
        kinds = ("opd_teacher_call", "opd_teacher_rejection", "opd_teacher_failed_try")
        messages = [record.getMessage().split(" ", 1) for record in records]
        runs.append((*run, [(kind, json.loads(line)) for kind, line in messages if kind in kinds]))
    single, block = runs
    assert compute_custom_function_config(block[2], block[2].custom_rm_path).opd_teacher_catchup_block_rows == 1024
    for _, _, _, _, released, _ in runs:
        assert released == {index: True for index in holds}
    assert opd_sparse_teacher.early_rows == {}

    # the same chains with the same teacher rows, Top-64 IDs and logprobs, specials and tail, and the same batch on
    # each DP rank: 3 and 6 train all their targets, 1 those of its calls before the rejected one
    for single_chains, chains in zip(_chains(single[1]), _chains(block[1]), strict=True):
        assert len(single_chains) == len(chains)
        for single_chain, chain in zip(single_chains, chains):
            fields = ("index", "tokens", "loss_mask", "metadata", "status", "reward", "remove_sample", "lineage")
            assert [getattr(single_chain, name) for name in fields] == [getattr(chain, name) for name in fields]
            for name in ("teacher_top_ids", "teacher_top_log_probs", "teacher_extra_log_probs"):
                assert np.array_equal(getattr(single_chain, name), getattr(chain, name))
    samples = _chains(block[1])
    kept, dropped = samples[TRAINED]
    assert kept.metadata["opd_calls"] == [[0, 40, 43], [1, 73, 75]] and not kept.remove_sample
    assert kept.teacher_top_ids[:, 0].tolist() == [21, 22, 23, 24, 25] and kept.metadata["end_state"] == "truncated"
    assert dropped.loss_mask == [0] and dropped.remove_sample
    for index in (REJECTED, RETRIED):
        [chain] = samples[index]
        assert chain.metadata["opd_calls"] == [[0, 40, 43], [1, 73, 75], [2, 95, 96]] and not chain.remove_sample
        assert chain.teacher_top_ids[:, 0].tolist() == [21, 22, 23, 24, 25, 26]
    single_shards, shards = _split(monkeypatch, single[2], single[1])[1], _split(monkeypatch, block[2], block[1])[1]
    for single_shard, shard in zip(single_shards, shards, strict=True):
        assert single_shard.keys() == shard.keys()
        for key in shard:
            assert _same(single_shard[key], shard[key]), key

    # the block of calls 1 and 2: the chain up to call 2's target, scored from the row before call 1's first, sent by
    # 6 instead of its two calls and by 1 and 3 before them; every other request the same, byte for byte
    def sent(answered):
        return Counter(
            (salt, length, orjson.loads(body)["logprob_start_len"], status)
            for salt, length, status, _, body in answered[0]
        )

    assert sent(block[3]) - sent(single[3]) == Counter([("1", 96, 72, 400), ("3", 96, 72, 400), ("6", 96, 72, 200)])
    assert sent(single[3]) - sent(block[3]) == Counter([("6", 75, 72, 200), ("6", 96, 94, 200)])
    bodies = [Counter(entry[4] for entry in run[3][0]) for run in runs]
    assert (bodies[0] & bodies[1]).total() == len(single[3][0]) - 2
    for salt, length, _, _, body in block[3][0]:
        request = orjson.loads(body)
        if (length, request["logprob_start_len"]) == (96, 72):
            assert request["input_ids"] == BLOCK_CALLS[2][1] + BLOCK_CALLS[2][2] and request["cache_salt"] == salt

    # one line for each request; a block's names its calls, their spans and its rows, its decoded bytes all of them
    for _, _, _, answered, _, lines in runs:
        assert Counter(str(line["sample_index"]) for _, line in lines) == Counter(entry[0] for entry in answered[0])
    assert not any("block_calls" in line for _, line in single[5])
    blocks = sorted((line["sample_index"], kind, line) for kind, line in block[5] if "block_calls" in line)
    assert [entry[:2] for entry in blocks] == [
        (TRAINED, "opd_teacher_rejection"),
        (REJECTED, "opd_teacher_rejection"),
        (RETRIED, "opd_teacher_call"),
    ]
    spans = [[1, 73, 75], [2, 95, 96]]
    assert all(
        (line["call_index"], line["block_calls"], line["dense_positions"]) == (1, spans, 23)
        for *_, line in blocks
    )
    answer = blocks[2][2]
    assert (answer["prefix_tokens"], answer["positions"]) == (73, 3)
    assert answer["decoded_bytes"] == 23 * 4 * (2 * TOP_K + len(opd_sparse_teacher.TAIL_SLOT))
    # a rejection names the client's request ID; only the one without block_calls fails its attempt
    rejections = [line for kind, line in block[5] if kind == "opd_teacher_rejection"]
    assert sorted((line["sample_index"], line["call_index"], "block_calls" in line) for line in rejections) == [
        (TRAINED, 1, True),
        (TRAINED, 2, False),
        (REJECTED, 1, True),
    ]
    assert len({line["client_request_id"] for line in rejections}) == 3
    # the 503 of attempt 6's first request
    [failed] = [line for kind, line in block[5] if kind == "opd_teacher_failed_try"]
    assert (failed["sample_index"], failed["call_index"], failed["try"], failed["status"]) == (RETRIED, 0, 0, 503)
    assert failed["response_bytes"] > 0 and failed["t_send"] <= failed["t_headers"] <= failed["t_done"]



def test_a_teacher_rejection_stops_the_running_attempt_and_trains_its_calls_before_the_rejected_one_as_truncated(
    tmp_path, monkeypatch
):
    """With ``--opd-teacher-incremental`` the teacher answers call 0 of the running attempt and rejects call 1: the
    generate function asks the attempt's pool to stop it by the caller's stop file, as ``native_pool.supervise`` reads
    it, and its pool's done record after the stop trains call 0 as a truncated attempt; call 1 and the chain of call 2
    train nothing, and call 2 never goes to the teacher."""
    native, path = tmp_path / "native", tmp_path / "attempt"
    for directory in ("tickets", "done", "stop", "running/job-1"):
        (native / directory).mkdir(parents=True)
    path.mkdir()
    for call_index, prompt, output in CALLS[:3]:
        _record(path, call_index, prompt, output)
    done = native / "done" / "0.json"

    def executor():
        """Takes the ticket as ``native_pool`` does; the worker runs until the caller's stop file, then the pool's
        cleanup recovers its result as an infrastructure error and publishes the done record."""
        claim = native / "running" / "job-1" / "0.json"
        while not (native / "tickets" / "0.json").exists():
            time.sleep(0.1)
        os.rename(native / "tickets" / "0.json", claim)
        claimed = {**json.loads(claim.read_text()), "attempt_path": str(path)}
        atomic_write_text(claim, json.dumps(claimed))
        stop, deadline = native / "stop" / "0", time.monotonic() + 60
        while not (stop.exists() and stop.read_text().strip() == claimed["caller"]) and time.monotonic() < deadline:
            time.sleep(0.1)
        stopped = stop.exists()
        _finish(path, "infrastructure_error" if stopped else "completed", output_tokens=6)
        outcome = {"stop_reason": "stopped" if stopped else None, **_done(path)}
        atomic_write_text(done, json.dumps({**claimed, "name": "0", "job": "job-1", "host": "stand-in", **outcome}))
        claim.unlink()

    monkeypatch.setattr(native_attempt, "_students", [0])
    # the reward function's own arguments are these
    monkeypatch.setattr(native_attempt, "compute_custom_function_config", lambda args, function: args)
    opd_sparse_teacher._teacher_slots.cache_clear()
    answered = []
    app = _teacher(answered, threading.Event(), rejects=lambda salt, tokens, start: TOOL_1[0] in tokens)
    teacher = UvicornThreadServer(app, host="127.0.0.1", port=find_available_port(27000))
    args = SimpleNamespace(
        opd_native_dir=str(native),
        opd_native_students=1,
        opd_teacher_incremental=True,
        hf_checkpoint=TOKENIZER,
        custom_rm_path=None,
        rm_url=f"{teacher.url}/generate",
        opd_teacher_urls=None,
        opd_teacher_replica_url=None,
        opd_teacher_token_budgets=None,
        opd_teacher_concurrency=1,
        opd_teacher_catchup_block_rows=0,
        sglang_router_request_timeout_secs=60,
    )
    sample = Sample(index=0, metadata={"family": "r2e_gym", "task_id": "t"})
    sample.lineage = SampleLineage(source_sample_index=0, output_index=0, output_count=1)
    generate_input = GenerateFnInput(
        state=SimpleNamespace(args=args, aborted=False), sample=sample, sampling_params={}, evaluation=False
    )
    teacher.start()
    threading.Thread(target=executor, daemon=True).start()

    async def run():
        chains = (await native_attempt.generate(generate_input)).samples
        await opd_sparse_teacher.reward_func(args, chains)
        return chains

    try:
        kept, dropped = asyncio.run(run())
    finally:
        teacher.stop()
    assert (native / "stop" / "0").read_text() == native_attempt.CALLER
    assert json.loads(done.read_text())["stop_reason"] == "stopped" and opd_sparse_teacher.early_rows == {}
    assert [entry[:3] for entry in answered] == [("0", 43, 200), ("0", 75, 400)]
    assert kept.tokens == SYSTEM + [21, 22, 23] and kept.metadata["opd_calls"] == [[0, 40, 43]]
    assert kept.loss_mask == [1, 1, 1] and kept.teacher_top_ids[:, 0].tolist() == [21, 22, 23]
    assert kept.status == Sample.Status.COMPLETED and not kept.remove_sample
    assert dropped.loss_mask == [0] and dropped.remove_sample
    assert [(c.metadata["end_state"], c.metadata["opd_class"]) for c in (kept, dropped)] == [("truncated", 1)] * 2

class _Trainer(FakeTrainingModel):
    """The actor, which takes the DP shards of each rollout it trains on out of the object store."""

    def __init__(self) -> None:
        super().__init__(EVENTS, "actor")
        self.shards = {}

    async def train(self, rollout_id, rollout_data, external_data=None):
        store = object_store.get_instance()
        self.shards[rollout_id] = [store.get(ref).value for ref in rollout_data.data_refs]
        return await super().train(rollout_id, rollout_data, external_data)


def _train(monkeypatch, path: Path, control=None):
    """``_rollout``'s call for three rollouts of the attempts staged under ``path``, the later two of copies, through
    ``train_async.py`` and the rollout executor, with stand-ins for the trainer, the engines and their updates: what
    the rollouts drew and the DP shards each step trained on. ``control`` runs alongside with an event, until which
    the first update after the initial one stays unpublished."""
    drawn, trainer, publish = [], _Trainer(), asyncio.Event()

    def call(args, _data_source):
        for staged in list((path / "staged").iterdir()):
            for rollout in (1, 2):
                shutil.copytree(staged, staged.parent / str(int(staged.name) + rollout * ATTEMPTS))
        # the mock server and the stand-in executor are the engines, and the run starts fresh
        args = args.model_copy(update={"starts_inference_engines": False, "start_rollout_id": 0})
        store = FakeObjectStore()
        monkeypatch.setattr(object_store, "_INSTANCE", None)
        monkeypatch.setattr(object_store, "_create_instance", lambda *_args, **_kwargs: store)
        executor = RolloutExecutor(
            args=args, router_providers=[], session_server_provider=None, inference_controller_provider=None
        )

        async def create_components(_args, *, capability, trainer_handles, disposer):
            await executor.init()
            _on_rank(monkeypatch, rank=0, dp_size=2)
            actor = object.__new__(FSDPTrainRayActor)
            actor.args = args
            executor.set_train_parallel_config(actor.train_parallel_config)
            get_samples = executor.data_source.get_samples

            def draw(num_samples):
                groups = get_samples(num_samples)
                drawn.append([sample.index for group in groups for sample in group])
                return groups

            executor.data_source.get_samples = draw
            return (FakeInferenceController(EVENTS), executor, 1), trainer, None

        async def update_weights(_args, _model, _executor, _inference_controller, *, rollout_id=None):
            version = 0 if rollout_id is None else rollout_id + 1
            EVENTS.append(f"update:{version}")
            if version == 1 and control is not None:
                await publish.wait()
            EVENTS.append(f"publish:{version}")
            executor.set_weight_version(version)

        monkeypatch.setattr(train_async, "init_orchestration_script", lambda _startup_info, *, disposer: None)
        monkeypatch.setattr(train_async, "create_trainer_handles", lambda *_args, **_kwargs: {"actor": trainer})
        monkeypatch.setattr(train_async, "create_components", create_components)
        monkeypatch.setattr(train_async, "maybe_start_mini_ft_controller", lambda _args: None)
        monkeypatch.setattr(train_async, "update_weights", update_weights)

        async def run():
            startup_info = ArgvOrchestratorStartupInfo(args=args, all_args=args)
            await asyncio.gather(
                with_disposer(train_async.train, startup_info), *([control(publish)] if control is not None else [])
            )

        async_utils.run(run())
        return drawn, trainer.shards

    return call


def _positions(kind: str, rollout: int) -> list[int]:
    """Where in ``EVENTS`` the events ``kind`` of the attempts of rollout ``rollout`` are."""
    names = {f"{kind}:{index}" for index in range(rollout * ATTEMPTS, (rollout + 1) * ATTEMPTS)}
    return [position for position, event in enumerate(EVENTS) if event in names]


# rollout 1's teacher work stays open at attempt 1's copy while rollout 2's students run, each attempt of rollouts 0
# and 2 held until the teacher answered calls of it: the early scoring of rollout 2 takes the teachers' free tokens
def test_overlapping_rollouts_train_the_same_batches_each_on_data_at_most_one_update_old(tmp_path, monkeypatch):
    monkeypatch.setattr("examples.on_policy_distillation.native_attempt.EARLY_CALL", 0)
    holds = {**HOLDS, **{index + 2 * ATTEMPTS: hold for index, hold in HOLDS.items()}}
    flags = dict(replica=True, incremental=True, budgets=[10**6, 10**6], holds=holds)
    plain = _rollout(
        tmp_path / "plain", **flags, argv=("--num-rollout", "3"), call=_train(monkeypatch, tmp_path / "plain")
    )
    assert plain[4] == {index: True for index in holds}

    held = threading.Event()

    async def until(condition, what: str) -> None:
        deadline = time.monotonic() + 900
        while not condition():
            assert time.monotonic() < deadline, what
            await asyncio.sleep(0.1)

    async def control(publish: asyncio.Event) -> None:
        try:
            # rollout 1's students are done and step 0's update is under way: rollout 2 starts once it is published
            await until(lambda: "update:1" in EVENTS, "no update after step 0")
            await asyncio.sleep(3)
            assert not _positions("claim", 2)
            publish.set()
            # rollout 2's students and their early scoring run while rollout 1's teacher work holds on
            await until(lambda: len(_positions("done", 2)) == ATTEMPTS, "rollout 2 waited for rollout 1's teacher")
            assert "request:8" in EVENTS
            EVENTS.append("release")
        finally:
            publish.set()
            held.set()

    path = tmp_path / "overlap"
    argv = ("--num-rollout", "3", "--opd-cohort-overlap")
    _, (drawn, shards), _, answered, released = _rollout(
        path, **flags, held=({"8"}, held), argv=argv, call=_train(monkeypatch, path, control)
    )

    def version(position: int) -> int:
        """The update published at ``position`` of ``EVENTS``."""
        return sum(event.startswith("publish:") for event in EVENTS[:position]) - 1

    # each rollout's students ran under one published update, the one before the update the step on them trains into,
    # or the one before that: data 0, 1 and 1 updates old
    generated = [
        {version(position) for position in _positions("claim", rollout) + _positions("done", rollout)}
        for rollout in range(3)
    ]
    trained = [version(EVENTS.index(f"actor_train:{rollout}")) for rollout in range(3)]
    assert generated == [{0}, {0}, {1}] and trained == [0, 1, 2]
    # a rollout's students start once the previous rollout's students are done, its teacher work once a teacher has
    # room; rollout 2's students and their teacher work ran while rollout 1's teacher work held on
    assert min(_positions("claim", 1)) > max(_positions("done", 0))
    assert min(_positions("claim", 2)) > max(_positions("done", 1))
    assert max(_positions("done", 2)) < EVENTS.index("release") < EVENTS.index("actor_train:1")
    # the teacher's answers released each held attempt, those of rollout 2 while rollout 1's teacher work held on
    assert released == {index: True for index in holds}
    # every request, scored while its attempt ran or after, ranks its rollout at the teachers; none without the overlap
    assert [orjson.loads(body)["priority"] for salt, *_, body in answered[0] + answered[1]] == [
        -(int(salt) // ATTEMPTS) for salt, *_ in answered[0] + answered[1]
    ]
    assert not any("priority" in orjson.loads(body) for *_, body in plain[3][0] + plain[3][1])

    # the draws and the batches each step trained on, DP shard by DP shard, are those without the overlap
    assert drawn == plain[1][0] == [list(range(rollout * ATTEMPTS, (rollout + 1) * ATTEMPTS)) for rollout in range(3)]
    assert list(shards) == [0, 1, 2]
    assert _same(shards, plain[1][1])
