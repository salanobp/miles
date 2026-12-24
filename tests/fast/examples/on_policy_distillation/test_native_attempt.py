import asyncio
import hashlib
import importlib.util
import itertools
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from examples.on_policy_distillation import native_attempt, native_pool
from miles.rollout import opd_sparse_teacher
from miles.rollout.base_types import GenerateFnInput
from miles.rollout.cohort import COHORT, Cohort
from miles.utils.file_utils import atomic_write_text
from miles.utils.http_utils import find_available_port
from miles.utils.retry_utils import NonRetryableError
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer
from miles.utils.types import Sample

# generated IDs of three real native calls, each ending with its stop token
OUTPUTS = json.loads((Path(__file__).parent / "native_outputs.json").read_text())["outputs"]
SYSTEM, TOOL_1, TOOL_2, NUDGE = (list(range(start, start + n)) for start, n in [(1000, 40), (2000, 30), (3000, 20)] + [(4000, 12)])
STOP = 248046
# the frozen runtime roots' code/, whose native accounting the executor applies (native_pool.attempt_outcome)
NATIVE_CODE = Path(
    os.environ.get(
        "OPD_NATIVE_CODE",
        "/ictstr01/scratch/users/franz.srambical/salan/distillation-rollouts/runtimes/opd-full-8gpu/swe_smith/code",
    )
)
# the students' tokenizer, whose tokenizer.json gives the text of the IDs a template renders anew (native_read)
TOKENIZER = os.environ.get(
    "OPD_TOKENIZER",
    "/ictstr01/scratch/users/franz.srambical/salan/distillation-rollouts/cache/hf/hub/models--Qwen--Qwen3.5-4B/"
    "snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
)


def _native_common():
    if not (NATIVE_CODE / "common.py").exists():
        pytest.skip(f"no frozen runtime root at {NATIVE_CODE}")
    spec = importlib.util.spec_from_file_location("native_common", NATIVE_CODE / "common.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    return common


def _record(
    path: Path,
    call_index: int,
    prompt: list[int],
    output: list[int] | None,
    status: int = 200,
    message: str = "the prompt exceeds the context length",
    **sglext,
):
    """One call as the pipeline's recorder writes it; ``output`` None leaves the call without an answer."""
    stem = f"call_{call_index:04d}"
    (path / f"{stem}.request.json").write_text(json.dumps({"at": "t", "url": "http://student/v1/chat/completions", "body": "{}"}))
    if output is None:
        return
    if status == 200:
        body = {
            "choices": [{"index": 0, "message": {"role": "assistant"}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(output)},
            "sglext": {"input_ids": prompt, "output_ids": [output], **sglext},
        }
    else:
        body = {"object": "error", "message": message, "code": status}
    (path / f"{stem}.response.json").write_text(
        json.dumps({"at": "t", "http_status": status, "headers": {}, "body": json.dumps(body), "http_retry_count": 0})
    )


def _finish(path: Path, status: str, output_tokens: int | None = None, **fields) -> Path:
    """The attempt's result; ``output_tokens`` given, its count of generated tokens is complete, unless ``fields`` say
    otherwise."""
    result = {"status": status, "rollout_index": 7, "token_count_complete": output_tokens is not None}
    (path / "result.json").write_text(json.dumps({**result, "output_tokens": output_tokens or 0, **fields}))
    return path


def _done(path: Path) -> dict:
    """The executor's done record of the finished attempt at ``path``, without the ticket's fields."""
    common = _native_common()
    return native_pool.attempt_outcome(path, common.response_usage, common.retry_responses)


def _read(path: Path):
    return asyncio.run(native_attempt._read_attempt(_done(path), TOKENIZER))


def _timed_out_attempt(path: Path) -> Path:
    """Two calls extend one chain; a context overflow is sent again and answered with only a stop token, after which
    the agent adds a user message and the template renders the first answer without its thinking; the attempt's wall
    clock ends during its last call."""
    o0, o1, o2 = OUTPUTS
    p1 = SYSTEM + o0 + TOOL_1
    p2 = p1 + o1 + TOOL_2
    _record(path, 0, SYSTEM, o0)
    _record(path, 1, p1, o1)
    _record(path, 2, p2, [], status=400)
    _record(path, 3, p2, [STOP])
    p4 = SYSTEM + o0[50:] + TOOL_1 + o1 + TOOL_2 + [STOP] + NUDGE
    _record(path, 4, p4, o2)
    _record(path, 5, p4 + o2 + TOOL_1, None)
    return _finish(path, "timeout", output_tokens=len(o0) + len(o1) + 1 + len(o2))


def test_a_timed_out_attempt_keeps_its_answered_calls_and_starts_a_new_chain_where_the_prompt_was_rewritten(tmp_path):
    o0, o1, o2 = OUTPUTS
    end_state, damaged, chains, counts = _read(_timed_out_attempt(tmp_path))

    # the overflow's 400 has a known zero output, and the last call was still running
    assert end_state == "timeout" and damaged is None
    first = SYSTEM + o0 + TOOL_1 + o1 + TOOL_2 + [STOP]
    second = SYSTEM + o0[50:] + TOOL_1 + o1 + TOOL_2 + [STOP] + NUDGE + o2
    assert chains == [(first, [[0, 40, 150], [1, 180, 226], [3, 246, 247]]), (second, [[4, 209, 301]])]
    # comparable pairs are only the observed neighbours (0, 1) and (3, 4); the new chain starts at call 4's prompt
    assert counts == {
        "calls": 6,
        "observed": 4,
        "transitions": 2,
        "mismatches": 1,
        "tolerated": 0,
        "tolerated_tokens": 0,
        "generated_tokens": 110 + 46 + 1 + 92,
        "extra_prefix_tokens": 209,
        "loop": 0,
        "chains": 2,
    }


def test_a_longer_rerendered_tool_turn_continues_its_chain():
    # Shortened token-ID excerpts from opd-ganzknoten, source 0, calls 34/35. Rendering the tool turn
    # inserted a newline and </think> before <tool_call>, then appended tool feedback and the next prompt.
    prompt = [248068, 198]
    first = [369, 25, 271, 248058]
    rewritten = prompt + [369, 25, 198, 248069, 271, 248058, 198, 27, 248068, 198]
    second = [9764, 728]
    chains, counts = native_attempt.pack([(34, prompt, first), (35, rewritten, second)], TOKENIZER)

    # the generated IDs stay, and only the new context after their rendering joins, masked
    assert chains == [(prompt + first + [198, 27, 248068, 198] + second, [[34, 2, 6], [35, 10, 12]])]
    assert (counts["mismatches"], counts["tolerated"], counts["tolerated_tokens"], counts["chains"]) == (0, 1, 2, 1)


# shortened excerpts of real calls of opd-lauf, the first of each kind in KETTEN-PLAN.md's seed order
CHAINS = json.loads((Path(__file__).parent / "native_chains.json").read_text())


# the replaced tokens of each transition, as tmp/ketten-plan/kandidat.py measured them
@pytest.mark.parametrize(
    "case, replaced",
    [
        ("retokenized", [4]),
        ("rerendered_turns", [4, 2]),
        ("dropped_thinking", None),
        ("deleted_text", None),
        ("whitespace", None),
    ],
)
def test_a_prompt_that_renders_the_previous_answer_anew_continues_its_chain_and_a_new_context_does_not(
    tmp_path, case, replaced
):
    """Real calls: an answer tokenized anew, then a thinking block the template renders empty with ``</think>`` and a
    ``</think>`` it inserts, each continuing the chain on the generated IDs; a prompt that leaves out an earlier
    thinking block starts a new chain, as do a rendering without 12 tokens of the answer (rollout_848, call 59 of
    KETTEN-REVIEW.md) and one with ``\n\n`` for the answer's ``\n``, though both replace only a few tokens. The reader
    of --opd-teacher-incremental yields each call on the chain ``pack`` trains, which the teacher's rows must match."""
    records = CHAINS[case]["records"]
    for call_index, (prompt, output) in enumerate(records):
        _record(tmp_path, call_index, prompt, output)
    end_state, damaged, chains, counts = _read(_finish(tmp_path, "completed", sum(len(o) for _, o in records)))

    assert end_state == "completed" and damaged is None
    if replaced is None:
        assert chains == [(p + o, [[i, len(p), len(p) + len(o)]]) for i, (p, o) in enumerate(records)]
        assert (counts["mismatches"], counts["tolerated"], counts["extra_prefix_tokens"]) == (1, 0, len(records[1][0]))
    else:
        # the generated IDs stay, and a later prompt adds its context after the stop token that ends its rendering of
        # the previous answer
        expected, spans = list(records[0][0]), []
        for call_index, (prompt, output) in enumerate(records):
            if call_index:
                expected += prompt[prompt.index(STOP, len(records[call_index - 1][0]) - 1) + 1 :]
            spans.append([call_index, len(expected), len(expected) + len(output)])
            expected += output
        assert chains == [(expected, spans)]
        assert (counts["mismatches"], counts["extra_prefix_tokens"]) == (0, 0)
        assert (counts["tolerated"], counts["tolerated_tokens"]) == (len(replaced), sum(replaced))

    chain, answered, call = [None, None], [], 0
    while (read := native_attempt._next_answered(tmp_path, call, chain, TOKENIZER))[1] is not None:
        call = read[0]
        answered.append(read[1])
    assert answered == [(index, tokens[:end], start) for tokens, spans in chains for index, start, end in spans]


# made-up generated IDs around "<=<=", which a later prompt renders anew with the same text; the review's rejections of
# KETTEN-REVIEW.md, each of the same text, so that only the size or place of the replacement breaks the chain
BODY = list(range(5000, 5030))
RENDERED = {
    "joins": ([27, 28, 27, 28], [7946, 7946]),
    # a replacement of 13 tokens, "<=<<<<=>"
    "13_tokens": ([27, 28, 27, 27, 27, 27, 2110], [7946, 27, 27, 27, 7946, 29]),
    # two replacements with only 3 equal tokens between them
    "3_tokens_apart": ([27, 28, 27, 28, 9000, 9001, 9002, 27, 28, 27, 28], [7946, 7946, 9000, 9001, 9002, 7946, 7946]),
    # the answer unchanged after a changed second-to-last token of the earlier prompt
    "changed_prompt": ([], []),
    # an inserted \n\n, after the same text
    "inserted_newlines": ([], [271]),
}


@pytest.mark.parametrize("case", RENDERED)
def test_only_a_short_replacement_with_the_same_text_continues_the_chain(case):
    old, new = RENDERED[case]
    before = SYSTEM[:-2] + [9998] + SYSTEM[-1:] if case == "changed_prompt" else SYSTEM
    output = BODY[:10] + old + BODY[10:] + [STOP]
    prompt = before + BODY[:10] + new + BODY[10:] + [STOP] + TOOL_1
    chains, counts = native_attempt.pack([(0, SYSTEM, output), (1, prompt, [24, STOP])], TOKENIZER)

    if case == "joins":
        assert chains == [(SYSTEM + output + TOOL_1 + [24, STOP], [[0, 40, 75], [1, 105, 107]])]
        assert (counts["mismatches"], counts["tolerated"], counts["tolerated_tokens"]) == (0, 1, 6)
    else:
        n = len(prompt)
        assert chains == [(SYSTEM + output, [[0, 40, 40 + len(output)]]), (prompt + [24, STOP], [[1, n, n + 2]])]
        assert (counts["mismatches"], counts["tolerated"]) == (1, 0)


def test_a_call_without_generated_ids_adds_its_context_but_no_target(tmp_path):
    o0, o1, _ = OUTPUTS
    _record(tmp_path, 0, SYSTEM, [])
    _record(tmp_path, 1, SYSTEM + TOOL_1, o1)
    _record(tmp_path, 2, SYSTEM + TOOL_1 + o1 + TOOL_2, [])
    end_state, damaged, chains, counts = _read(_finish(tmp_path, "completed", output_tokens=46))

    # the chain ends with its last target
    assert end_state == "completed" and damaged is None and chains == [(SYSTEM + TOOL_1 + o1, [[1, 70, 116]])]
    assert counts == {
        "calls": 3,
        "observed": 3,
        "transitions": 2,
        "mismatches": 0,
        "tolerated": 0,
        "tolerated_tokens": 0,
        "generated_tokens": 46,
        "extra_prefix_tokens": 0,
        "loop": 0,
        "chains": 1,
    }


@pytest.mark.parametrize("request_lost", [False, True], ids=["answer_lost", "request_lost"])
def test_a_lost_middle_call_damages_the_attempt_while_its_neighbours_still_count(tmp_path, request_lost):
    """The review's counter-example: a completed attempt of three one-token answers whose middle answer, or also its
    request, is missing; its token sits as masked context in call 2's prompt."""
    _record(tmp_path, 0, SYSTEM, [11])
    _record(tmp_path, 1, SYSTEM + [11] + TOOL_1, None)
    if request_lost:
        (tmp_path / "call_0001.request.json").unlink()
    _record(tmp_path, 2, SYSTEM + [11] + TOOL_1 + [12] + TOOL_2, [13])
    end_state, damaged, chains, counts = _read(_finish(tmp_path, "completed", output_tokens=3))

    assert end_state == "completed"
    assert damaged == ("call indices [0, 2]" if request_lost else "call 1: status None, output tokens None")
    # no observed neighbours, one chain across the gap
    assert len(chains) == 1 and (counts["transitions"], counts["mismatches"], counts["chains"]) == (0, 0, 1)


@pytest.mark.parametrize("lost", [None, "before_done", "after_done"])
def test_a_timed_out_attempt_whose_last_answer_was_counted_cannot_pass_it_as_still_running(tmp_path, lost):
    """The review's R2 case: a timed-out attempt with two answered one-token calls and an incomplete count of 2 output
    tokens, its lower bound. The last answer is lost before the executor's done record or after it; without a loss
    the last call was still running when the attempt ended, uncounted."""
    _record(tmp_path, 0, SYSTEM, [11])
    _record(tmp_path, 1, SYSTEM + [11] + TOOL_1, None if lost is None else [12])
    result = {"status": "timeout", "token_count_complete": False, "output_tokens": 1 if lost is None else 2}
    (tmp_path / "result.json").write_text(json.dumps(result))
    if lost == "before_done":
        (tmp_path / "call_0001.response.json").unlink()
    record = _done(tmp_path)
    if lost == "after_done":
        (tmp_path / "call_0001.response.json").unlink()
    end_state, damaged, chains, _ = asyncio.run(native_attempt._read_attempt(record, TOKENIZER))

    assert end_state == "timeout" and chains == [(SYSTEM + [11], [[0, 40, 41]])]
    assert damaged == {
        None: None,
        "before_done": "generated IDs 1, output tokens 2",
        "after_done": "call 1: status None, output tokens 1",
    }[lost]


def test_an_answer_that_is_no_json_costs_its_targets_while_the_other_calls_still_count(tmp_path):
    """The review's R2 case: a timed-out attempt with two answered one-token calls, the second one's body no JSON."""
    _record(tmp_path, 0, SYSTEM, [11])
    _record(tmp_path, 1, SYSTEM + [11] + TOOL_1, [12])
    response = tmp_path / "call_0001.response.json"
    response.write_text(json.dumps({**json.loads(response.read_text()), "body": "{"}))
    result = {"status": "timeout", "token_count_complete": False, "output_tokens": 2}
    (tmp_path / "result.json").write_text(json.dumps(result))
    end_state, damaged, chains, counts = _read(tmp_path)

    assert end_state == "timeout" and damaged == "call 1: status 200, output tokens None"
    assert chains == [(SYSTEM + [11], [[0, 40, 41]])]
    assert (counts["calls"], counts["observed"], counts["generated_tokens"], counts["transitions"]) == (2, 1, 1, 0)


def test_an_answer_file_holding_another_calls_answer_damages_the_attempt(tmp_path):
    """The review's case on fb19a30888: after the done record, call 1's answer file holds call 0's answer, whose IDs
    exceed the incomplete count's lower bound."""
    _record(tmp_path, 0, SYSTEM, [30, 31])
    _record(tmp_path, 1, SYSTEM + [30, 31] + TOOL_1, [50])
    result = {"status": "timeout", "token_count_complete": False, "output_tokens": 3}
    (tmp_path / "result.json").write_text(json.dumps(result))
    record = _done(tmp_path)
    (tmp_path / "call_0001.response.json").write_text((tmp_path / "call_0000.response.json").read_text())
    _, damaged, _, _ = asyncio.run(native_attempt._read_attempt(record, TOKENIZER))

    assert damaged == "call 1: generated IDs 2, output tokens 1"


@pytest.mark.parametrize("broken", [{"input_ids": None}, {"output_ids": [OUTPUTS[0][:-1]]}])
def test_an_answer_without_the_ids_of_its_usage_damages_the_attempt(tmp_path, broken):
    o0 = OUTPUTS[0]
    _record(tmp_path, 0, SYSTEM, o0)
    _record(tmp_path, 1, SYSTEM + o0 + TOOL_1, o0, **broken)
    end_state, damaged, chains, counts = _read(_finish(tmp_path, "truncated"))

    assert end_state == "truncated" and damaged == "call 1: status 200, output tokens 110"
    # its counts still report what the answers show
    assert chains == [(SYSTEM + o0, [[0, 40, 150]])]
    assert (counts["calls"], counts["observed"], counts["generated_tokens"]) == (2, 1, 110)


def test_generated_ids_short_of_the_complete_output_count_damage_the_attempt(tmp_path):
    _record(tmp_path, 0, SYSTEM, OUTPUTS[0])
    _, damaged, _, _ = _read(_finish(tmp_path, "completed", output_tokens=111))
    assert damaged == "generated IDs 110, output tokens 111"


@pytest.mark.parametrize("bound", [True, False])
def test_an_http_retry_counts_only_with_its_zero_output_bound_to_the_call(tmp_path, bound):
    """A call first met a 429 with a known zero output; the native accounting binds the retry to the request's body."""
    o0 = OUTPUTS[0]
    _record(tmp_path, 0, SYSTEM, o0)
    request = json.loads((tmp_path / "call_0000.request.json").read_text())
    digest = hashlib.sha256(request["body"].encode() if bound else b"another request").hexdigest()
    retry_body = {"error": "rate limited", "usage": {"prompt_tokens": len(SYSTEM), "completion_tokens": 0}}
    (tmp_path / "call_0000.retry_0000.json").write_text(
        json.dumps(
            {
                "retry_index": 0,
                "http_status": 429,
                "headers": {},
                "body": json.dumps(retry_body),
                "request_body_sha256": digest,
            }
        )
    )
    response = json.loads((tmp_path / "call_0000.response.json").read_text())
    (tmp_path / "call_0000.response.json").write_text(json.dumps({**response, "http_retry_count": 1}))
    _, damaged, chains, _ = _read(_finish(tmp_path, "completed", output_tokens=110))

    assert chains == [(SYSTEM + o0, [[0, 40, 150]])]
    assert damaged == (None if bound else "evidence: ValueError: HTTP retry lacks bound, known zero-output usage")


# the student's context C, its root's context_length, and its error for a prompt that fills it (sglang
# tokenizer_manager._validate_one_request with --state-passing-enforce-context-length)
C = 131072
FILLED = "The input ({} tokens) is longer than the model's context length ({} tokens)."
# the native agent's error for a call whose final answer is an HTTP 400
HTTP_400 = "RuntimeError: Inference HTTP 400"


def _context_filled_attempt(root: Path, message: str, error: str = HTTP_400) -> Path:
    """Call 0 answered; call 1 met a 400 without output and its retry, call 2, was answered; the student then refused
    call 3 with ``message``, which ended the attempt with its 400's error. The attempt lies in a root of context C."""
    (root / "config.json").write_text(json.dumps({"context_length": C}))
    path = root / "rollout_0"
    path.mkdir()
    o0, o1, _ = OUTPUTS
    p1 = SYSTEM + o0 + TOOL_1
    _record(path, 0, SYSTEM, o0)
    _record(path, 1, p1, [], status=400)
    _record(path, 2, p1, o1)
    _record(path, 3, p1 + o1 + TOOL_2, [], status=400, message=message)
    fields = {"token_count_complete": False, "error": error, "trajectory_path": "rollout_0"}
    return _finish(path, "infrastructure_error", output_tokens=156, **fields)


def _generated(monkeypatch, path: Path, **fields) -> list[Sample]:
    """The samples ``native_attempt.generate`` makes of the finished attempt at ``path``, its done record with
    ``fields``."""

    async def run_attempt(state, sample, scores):
        return {**_done(path), **fields}

    monkeypatch.setattr(native_attempt, "run_attempt", run_attempt)
    sample = Sample(index=3, metadata={"family": "r2e_gym", "task_id": "t"})
    state = SimpleNamespace(
        args=SimpleNamespace(opd_teacher_incremental=False, hf_checkpoint=TOKENIZER, loss_type="sparse_reverse_kl")
    )
    generate_input = GenerateFnInput(state=state, sample=sample, sampling_params={}, evaluation=False)
    output = asyncio.run(native_attempt.generate(generate_input))
    return output.samples if isinstance(output.samples, list) else [output.samples]


@pytest.mark.parametrize("prompt", [C, C + 1], ids=["prompt_of_C", "prompt_above_C"])
def test_a_prompt_that_fills_the_context_truncates_the_attempt_after_its_targets(tmp_path, monkeypatch, prompt):
    o0, o1, _ = OUTPUTS
    path = _context_filled_attempt(tmp_path, FILLED.format(prompt, C))
    end_state, damaged, chains, _ = _read(path)

    # the retried call's targets are the retry's; the refused call adds neither context nor targets
    assert end_state == "truncated" and damaged is None
    assert chains == [(SYSTEM + o0 + TOOL_1 + o1, [[0, 40, 150], [2, 180, 226]])]
    [chain] = _generated(monkeypatch, path)
    assert chain.metadata["opd_calls"] == [[0, 40, 150], [2, 180, 226]] and chain.metadata["end_state"] == "truncated"
    assert chain.loss_mask == [1] * 110 + [0] * 30 + [1] * 46 and chain.status == Sample.Status.COMPLETED


def test_a_first_prompt_that_fills_the_context_leaves_a_row_without_targets(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"context_length": C}))
    path = tmp_path / "rollout_0"
    path.mkdir()
    _record(path, 0, [], [], status=400, message=FILLED.format(C, C))
    fields = {"token_count_complete": False, "error": HTTP_400, "trajectory_path": "rollout_0"}
    _finish(path, "infrastructure_error", output_tokens=0, **fields)
    end_state, damaged, chains, _ = _read(path)

    assert (end_state, damaged, chains) == ("truncated", None, [])
    [row] = _generated(monkeypatch, path)
    assert (row.tokens, row.loss_mask, row.metadata["opd_calls"]) == ([0, 0], [0], [])
    assert row.metadata["end_state"] == "truncated"


@pytest.mark.parametrize(
    "message, error",
    [
        ("Tool choice requires tools", HTTP_400),
        # an engine of another context refused a prompt within the root's
        (FILLED.format(2000, 1024), HTTP_400),
        (FILLED.format(C, C), "OSError: cleanup"),
    ],
    ids=["another_400", "another_context", "cleanup_error"],
)
def test_an_attempt_ended_by_another_error_than_a_filled_context_trains_nothing(tmp_path, monkeypatch, message, error):
    """The last call's 400 is not the root's context's, or a cleanup error after it replaced the attempt's error."""
    path = _context_filled_attempt(tmp_path, message, error)
    end_state, damaged, _, _ = _read(path)

    assert end_state == "infrastructure_error" and damaged is None
    [row] = _generated(monkeypatch, path)
    assert (row.loss_mask, row.metadata["opd_calls"], row.metadata["end_state"]) == ([0], [], "infrastructure_error")


# a worker's timing.jsonl as common.PhaseTiming writes it: the readiness check's verification under image_preflight,
# then the final one under adapter_run, with phases of its own inside
TIMING = [
    {"timing_version": 1, "clock": "time.monotonic", "monotonic": 100.0},
    {"begin": 0, "phase": "image_preflight", "parent": None, "t": 100.0},
    {"begin": 1, "phase": "verify", "parent": 0, "t": 100.0},
    {"end": 1, "t": 800.0, "ok": True},
    {"end": 0, "t": 800.0, "ok": True},
    {"begin": 2, "phase": "adapter_run", "parent": None, "t": 800.0},
    {"begin": 3, "phase": "tool_exec", "parent": 2, "t": 800.0},
    {"end": 3, "t": 900.0, "ok": True},
    {"begin": 4, "phase": "verify", "parent": 2, "t": 1000.0},
    {"begin": 5, "phase": "instance_start", "parent": 4, "t": 1001.0},
    {"end": 5, "t": 1002.0, "ok": True},
]


# the final verification's end line, as the worker writes it on its SIGTERM or at its verdict
END = '{{"end":4,"t":{},"ok":false,"error":"SystemExit"}}\n'.format


@pytest.mark.parametrize(
    "end",
    [None, 1600.0, 1600.5, "damaged", "no_time", "vanished"],
    ids=["still_running", "ended_at_the_deadline", "ended_after", "damaged", "no_time", "vanished"],
)
def test_the_pool_ends_only_the_final_verification_after_600_seconds_on_its_workers_clock(tmp_path, end):
    """The pool's poll finds only the final verification due after 600 s on the worker's clock, while it still runs;
    a damaged line, a time that is no number or a file that vanished ends the attempt's timing for good."""
    work = SimpleNamespace(path=tmp_path, dispatch=tmp_path / "dispatch", timing=0, inside=set(), verify=None)
    with (tmp_path / "timing.jsonl").open("w", buffering=1) as handle:
        handle.writelines(json.dumps(line) + "\n" for line in TIMING[:5])
        # the readiness check's verification ran 700 s
        assert not native_pool.verify_due(work, 800.0)
        handle.writelines(json.dumps(line) + "\n" for line in TIMING[5:])
        # a line the worker is still writing
        handle.write('{"end":4,')
        handle.flush()
        assert not native_pool.verify_due(work, 1599.9) and native_pool.verify_due(work, 1600.0)
        if end == "damaged":
            handle.write("\n" + END(1600.5))
        elif end == "no_time":
            handle.write('"t":null,"ok":false}\n')
        elif end == "vanished":
            (tmp_path / "timing.jsonl").unlink()
        elif end is not None:
            handle.write(END(end).removeprefix('{"end":4,'))

    assert native_pool.verify_due(work, 1600.2) == (end is None)
    assert (native_pool.read_verify(work) is None) == (end in ("damaged", "no_time", "vanished"))


RECOVERED = {"status": "infrastructure_error", "error": "Worker exited before terminal result"}
CLEANUP = {"status": "infrastructure_error", "error": "OSError: cleanup", "cleanup_errors": ["OSError: cleanup"]}
SOLVED = {"status": "completed", "correct": True}


@pytest.mark.parametrize(
    "reason, timing, result, end_state",
    [
        ("verify_timeout", END(1601.0), RECOVERED, "verifier_error"),
        ("verify_timeout", "", RECOVERED, "verifier_error"),
        (None, "", RECOVERED, "infrastructure_error"),
        (None, END(1600.0), SOLVED, "completed"),
        (None, END(1600.5), SOLVED, "verifier_error"),
        (None, END(1600.5), CLEANUP, "infrastructure_error"),
        ("verify_timeout", END(1601.0), CLEANUP, "infrastructure_error"),
        ("pool_stop", END(1601.0), RECOVERED, "infrastructure_error"),
        (None, '{"end":5,\n' + END(1600.5), SOLVED, "completed"),
        (None, '{"begin":6,"phase":"verify","parent":2,"t":null}\n' + END(1600.5), SOLVED, "completed"),
    ],
    ids=[
        "stopped_while_verifying", "stopped_and_killed", "exited_unstopped", "ended_at_the_deadline", "ended_after",
        "ended_after_with_a_cleanup_error", "stopped_with_a_cleanup_error", "pool_stop", "damaged_timing",
        "verification_without_time",
    ],
)
def test_an_attempt_whose_verification_ran_out_trains_its_calls_as_a_verifier_error(
    tmp_path, monkeypatch, reason, timing, result, end_state
):
    """The pool's stop of the running verification, or its end after the deadline, costs the verdict, and the calls
    train as a verifier error; a worker that ended by itself in its verification, a native infrastructure error,
    another stop reason, a damaged timing line or the worker's process limit keep the attempt's own end."""
    o0, o1, _ = OUTPUTS
    _record(tmp_path, 0, SYSTEM, o0)
    _record(tmp_path, 1, SYSTEM + o0 + TOOL_1, o1)
    _finish(tmp_path, output_tokens=156, **result)
    (tmp_path / "timing.jsonl").write_text("".join(json.dumps(line) + "\n" for line in TIMING) + timing)
    work = SimpleNamespace(path=tmp_path, dispatch=tmp_path / "dispatch", timing=0, inside=set(), verify=None)
    # as the pool's finish, after the worker's confirmed cleanup
    timeout = native_pool.verify_timeout(work, reason, 1600.2, 1603.0)
    fields = {"stop_reason": reason} if timeout is None else {"stop_reason": reason, "verify_timeout": timeout}
    read = asyncio.run(native_attempt._read_attempt({**_done(tmp_path), **fields}, TOKENIZER))

    assert read[:2] == (end_state, None)
    assert read[2] == [(SYSTEM + o0 + TOOL_1 + o1, [[0, 40, 150], [1, 180, 226]])]
    if end_state == "verifier_error":
        ended = None if timing == "" else json.loads(timing)["t"]
        stopped = 1600.2 if reason else None
        assert timeout == {"verify_began": 1000.0, "verify_ended": ended, "stopped": stopped, "cleaned": 1603.0}
    rows = _generated(monkeypatch, tmp_path, **fields)
    if end_state in native_attempt.TRAINED_END_STATES:
        [chain] = rows
        assert chain.metadata["opd_calls"] == [[0, 40, 150], [1, 180, 226]]
        assert chain.metadata["end_state"] == end_state and chain.loss_mask == [1] * 110 + [0] * 30 + [1] * 46
    else:
        [row] = rows
        assert (row.loss_mask, row.metadata["opd_calls"], row.metadata["end_state"]) == ([0], [], end_state)
    # the worker's process limit keeps its own end
    work.dispatch.mkdir()
    (work.dispatch / "process_limit.json").write_text("{}")
    assert native_pool.verify_timeout(work, reason, 1600.2, 1603.0) is None


def test_a_pool_of_104_cpus_and_400_gib_runs_48_workers_of_one_core_and_8_gib(monkeypatch):
    if not (NATIVE_CODE / "resources.py").exists():
        pytest.skip(f"no frozen runtime root at {NATIVE_CODE}")
    monkeypatch.syspath_prepend(str(NATIVE_CODE))
    # -c 104 --mem 400G as the frozen allocation_limits reads it: physical cores and MiB
    budget = native_pool.pool_budget({"cpus": 52, "memory_mib": 409600})
    assert (budget.workers, budget.worker_limits.cpus, budget.worker_limits.memory_mib) == (48, 1, 8192)
    assert (budget.reserve_cpus, budget.reserve_memory_mib) == (4, 16384)


@pytest.mark.parametrize(
    "other, waits",
    [
        ({"preemptible": False, "active": 1, "quarantined": 0}, True),
        ({"preemptible": False, "active": 1, "quarantined": 1}, False),
        ({"preemptible": False, "active": 0, "quarantined": 0, "stopping": True}, False),
        ({"preemptible": False, "active": 0, "quarantined": 0, "age": 61}, False),
        ({"preemptible": True, "active": 0, "quarantined": 0}, False),
        ({"active": 1, "quarantined": 0}, True),
    ],
    ids=["free_slot", "full", "stopping", "stale", "preemptible", "pool_file_without_preemptible"],
)
def test_a_preemptible_pool_takes_tickets_only_while_every_other_pool_is_full(tmp_path, other, waits):
    """On 4 Dec 00:45, 126 attempts ran on preemptible pools while 370 slots elsewhere were free. On 4 Dec 09:00,
    11 preemptible pools died on the file of a running pool started before pool files named ``preemptible``."""
    own = {"job": "2", "slots": 2, "active": 0, "quarantined": 0, "stopping": False, "preemptible": True}
    (tmp_path / "2.json").write_text(json.dumps(own))
    pool = {"job": "1", "slots": 2, "stopping": False, **other}
    (tmp_path / "1.json").write_text(json.dumps(pool))
    os.utime(tmp_path / "1.json", (time.time() - other.get("age", 0),) * 2)

    assert native_pool.free_slot_beyond_preemption(tmp_path) == waits


@pytest.mark.parametrize(
    "failure, state",
    [("missing", "missing"), ("stale", "61 s old"), ("other", "written by b")],
    ids=["missing", "stale", "other_caller"],
)
def test_a_caller_outlives_one_bad_heartbeat_read_but_not_20_s_of_them(tmp_path, monkeypatch, capsys, failure, state):
    """On 4 Dec, twice in 75 min, one failed read of miles.heartbeat stopped every attempt of one pool; the pool reads
    it once a poll, which can take over 20 s while it starts workers."""
    heartbeat, alive, clock = tmp_path / "miles.heartbeat", {}, iter([0.0, 21.0, 22.0, 50.0, 70.0, 70.5])
    # the time a read returned
    monkeypatch.setattr(native_pool, "time", SimpleNamespace(time=time.time, monotonic=lambda: next(clock)))

    def fail():
        if failure == "missing":
            heartbeat.unlink()
        elif failure == "stale":
            os.utime(heartbeat, (time.time() - 61,) * 2)
        else:
            atomic_write_text(heartbeat, "b")

    atomic_write_text(heartbeat, "a")
    assert native_pool.read_heartbeat(tmp_path, alive) == ("a", True)
    # a single failed read 21 s after the last fresh one, then a fresh one
    fail()
    native_pool.read_heartbeat(tmp_path, alive)
    atomic_write_text(heartbeat, "a")
    native_pool.read_heartbeat(tmp_path, alive)
    assert alive["a"] is None and capsys.readouterr().out == ""

    fail()
    # at 50 s and 70 s
    for _ in range(2):
        native_pool.read_heartbeat(tmp_path, alive)
    assert "a" in alive and capsys.readouterr().out == ""
    native_pool.read_heartbeat(tmp_path, alive)
    assert "a" not in alive and capsys.readouterr().out == f"caller a gone: its heartbeat is {state}\n"


@pytest.mark.parametrize(
    "family,task_id",
    [
        ("swe_smith", "martinblech__xmltodict.0952f382.combine_file__wpu0bspk"),
        ("swe_rebench_v21", "vivisect__vivisect-447"),
        ("swe_rebench_v2", "audreyr__cookiecutter-964"),
    ],
)
def test_a_task_of_a_golden_reserved_repository_ends_the_run_before_its_ticket(tmp_path, monkeypatch, family, task_id):
    """A Golden task, or any task of its repository under another owner, never reaches an executor."""
    for directory in ("tickets", "done", "stop", "pools"):
        (tmp_path / directory).mkdir()
    monkeypatch.setattr(native_attempt, "_students", [])
    args = SimpleNamespace(opd_native_dir=str(tmp_path), opd_native_students=1, hf_checkpoint=TOKENIZER)
    attempt = native_attempt.run_attempt(
        SimpleNamespace(args=args, aborted=False), Sample(index=3, metadata={"family": family, "task_id": task_id}), None
    )
    with pytest.raises(RuntimeError, match="Golden-reserved repository"):
        asyncio.run(attempt)
    assert not any((tmp_path / "tickets").iterdir())


@pytest.mark.parametrize(
    "pool",
    [
        None,
        {"slots": 2, "quarantined": 2, "stopping": False},
        {"slots": 2, "quarantined": 0, "stopping": True},
        {"slots": 2, "quarantined": 1, "stopping": False},
    ],
    ids=["no_pool", "every_slot_quarantined", "stopping", "live_pool"],
)
def test_a_ticket_no_executor_can_take_ends_the_run_while_a_live_pool_keeps_it_waiting(tmp_path, monkeypatch, pool):
    """A waiting ticket whose pools are gone, stopping or hold only quarantined slots fails the run; a live pool with
    free or busy slots keeps it waiting; either way the ticket no pool took is withdrawn."""
    for directory in ("tickets", "done", "stop", "pools"):
        (tmp_path / directory).mkdir()
    if pool is not None:
        (tmp_path / "pools" / "job-1.json").write_text(json.dumps(pool))
    # each reading of the attempt's clock 31 s after the previous one: every wait checks the pools
    clock = itertools.count(0, 31)
    clock_module = SimpleNamespace(monotonic=lambda: next(clock), time=time.time, sleep=time.sleep)
    monkeypatch.setattr(native_attempt, "time", clock_module)
    monkeypatch.setattr(native_attempt, "NO_POOL_SECONDS", 60)
    monkeypatch.setattr(native_attempt, "_students", [])
    args = SimpleNamespace(opd_native_dir=str(tmp_path), opd_native_students=1, hf_checkpoint=TOKENIZER)
    state = SimpleNamespace(args=args, aborted=False)
    attempt = native_attempt.run_attempt(state, Sample(index=3, metadata={"family": "r2e_gym", "task_id": "t"}), None)

    if pool is not None and pool["quarantined"] < pool["slots"] and not pool["stopping"]:
        with pytest.raises(TimeoutError):
            asyncio.run(asyncio.wait_for(attempt, 7))
    else:
        with pytest.raises(NonRetryableError, match="No native executor could take"):
            asyncio.run(attempt)
    assert not (tmp_path / "tickets" / "3.json").exists() and not any((tmp_path / "stop").iterdir())


def test_attempts_started_at_once_spread_over_the_students_and_withdraw_tickets_still_being_written(
    tmp_path, monkeypatch
):
    """A rollout starts its attempts in one event-loop round and their tickets are written in threads: each attempt
    picks the student with the fewest attempts counted so far, and one cancelled while its ticket is still being written
    withdraws the ticket once it exists, instead of leaving it to an executor."""
    for directory in ("tickets", "done", "stop", "pools"):
        (tmp_path / directory).mkdir()
    students = []

    def write(path, text):
        if path.parent.name == "tickets":
            time.sleep(0.5)
            students.append(json.loads(text)["student"])
        atomic_write_text(path, text)

    monkeypatch.setattr(native_attempt, "atomic_write_text", write)
    monkeypatch.setattr(native_attempt, "_students", [])
    args = SimpleNamespace(opd_native_dir=str(tmp_path), opd_native_students=2, hf_checkpoint=TOKENIZER)
    state = SimpleNamespace(args=args, aborted=False)

    async def run():
        attempts = [
            asyncio.ensure_future(
                native_attempt.run_attempt(state, Sample(index=index, metadata={"family": "r2e_gym", "task_id": "t"}), None)
            )
            for index in range(4)
        ]
        await asyncio.sleep(0.1)
        for attempt in attempts:
            attempt.cancel()
        return await asyncio.gather(*attempts, return_exceptions=True)

    assert all(isinstance(outcome, asyncio.CancelledError) for outcome in asyncio.run(run()))
    assert sorted(students) == [0, 0, 1, 1] and native_attempt._students == [0, 0]
    assert not any((tmp_path / "tickets").iterdir()) and not any((tmp_path / "stop").iterdir())


def test_an_attempt_whose_agent_ended_is_back_from_its_student_once_and_keeps_its_record_through_the_abort(
    tmp_path, monkeypatch
):
    """Once its pool marks its agent's end, an attempt counts back from its student while its cleanup and pack go on:
    the abort that ends the rollout's student phase then neither withdraws it nor drops its done record, and the
    report after its pack counts no more."""
    for directory in ("tickets", "done", "stop", "agent_end", "pools"):
        (tmp_path / directory).mkdir()
    monkeypatch.setattr(native_attempt, "_students", [])
    args = SimpleNamespace(opd_native_dir=str(tmp_path), opd_native_students=1, hf_checkpoint=TOKENIZER)
    state = SimpleNamespace(args=args, aborted=False)
    record = {"caller": native_attempt.CALLER, "attempt_path": str(tmp_path / "attempt")}

    async def run():
        cohort = Cohort(0)
        cohort.drawn = 1
        COHORT.set(cohort)
        sample = Sample(index=3, metadata={"family": "r2e_gym", "task_id": "t"})
        attempt = asyncio.ensure_future(native_attempt.run_attempt(state, sample, None))

        async def claimed() -> Path:
            while not (tickets := sorted((tmp_path / "tickets").glob("[!.]*.json"))):
                await asyncio.sleep(0.05)
            return tickets[0]

        # the pool's mark on the ticket the attempt wrote, named by its stem as the pool takes it
        ticket = await asyncio.wait_for(claimed(), 5)
        native_pool.mark_agent_end(tmp_path, ticket.stem, json.loads(ticket.read_text())["caller"])
        await asyncio.wait_for(asyncio.shield(cohort.students_back), 5)
        assert native_attempt._students == [0]
        # the rollout aborts its students, and the attempt polls at least once before its done record
        state.aborted = True
        await asyncio.sleep(2.5)
        (tmp_path / "done" / "3.json").write_text(json.dumps(record))
        returned = await asyncio.wait_for(attempt, 5)
        cohort.student_done(sample.index)
        return returned, cohort

    returned, cohort = asyncio.run(run())
    assert returned == record and cohort.reported == {3} and native_attempt._students == [0]
    assert not any((tmp_path / "stop").iterdir())


def test_an_error_outside_the_attempts_records_ends_the_run(tmp_path, monkeypatch):
    """The executors' directory is gone: the ticket cannot be written, which every later attempt meets as well."""
    monkeypatch.setattr(native_attempt, "_students", [0])
    args = SimpleNamespace(
        opd_native_dir=str(tmp_path / "gone"),
        opd_native_students=1,
        opd_teacher_incremental=False,
        loss_type="sparse_reverse_kl",
    )
    state = SimpleNamespace(args=args)
    sample = Sample(index=3, metadata={"family": "r2e_gym", "task_id": "t"})
    generate_input = GenerateFnInput(state=state, sample=sample, sampling_params={}, evaluation=False)
    with pytest.raises(NonRetryableError, match="Native attempt 3: FileNotFoundError"):
        asyncio.run(native_attempt.generate(generate_input))


def test_a_teacher_that_fails_every_try_ends_the_run_also_for_an_attempt_that_trains_nothing(tmp_path, monkeypatch):
    """With ``--opd-teacher-incremental`` the teacher scores the attempt's answered call while it runs and fails its
    last try only after the attempt ended in an infrastructure error, whose calls train nothing, and the generate
    function saw its end: the run still ends."""
    native, path = tmp_path / "native", tmp_path / "attempt"
    for directory in ("tickets", "done", "stop", "running/job-1"):
        (native / directory).mkdir(parents=True)
    path.mkdir()
    _record(path, 0, SYSTEM, [11, 12, 13])
    done, tries = native / "done" / "0.json", []
    app = FastAPI()

    @app.post("/generate")
    async def score():
        tries.append(time.time())
        while len(tries) == 2 and not done.exists():
            await asyncio.sleep(0.1)
        if len(tries) == 2:
            # the generate function sees the end within its 2 s polling
            await asyncio.sleep(5)
        return JSONResponse({"error": {"message": "stand-in"}}, status_code=503)

    def executor():
        """Takes the ticket as ``native_pool`` does and ends the attempt once the teacher's last try is under way."""
        claim = native / "running" / "job-1" / "0.json"
        while not (native / "tickets" / "0.json").exists():
            time.sleep(0.1)
        os.rename(native / "tickets" / "0.json", claim)
        claimed = {**json.loads(claim.read_text()), "attempt_path": str(path)}
        atomic_write_text(claim, json.dumps(claimed))
        while len(tries) < 2:
            time.sleep(0.1)
        _finish(path, "infrastructure_error", output_tokens=3)
        record = {**claimed, "name": "0", "job": "job-1", "host": "stand-in", "stop_reason": None, **_done(path)}
        atomic_write_text(done, json.dumps(record))
        claim.unlink()

    monkeypatch.setattr(opd_sparse_teacher, "TEACHER_TRIES", 2)
    monkeypatch.setattr(native_attempt, "_students", [0])
    # the reward function's own arguments are these
    monkeypatch.setattr(native_attempt, "compute_custom_function_config", lambda args, function: args)
    teacher = UvicornThreadServer(app, host="127.0.0.1", port=find_available_port(26000))
    args = SimpleNamespace(
        opd_native_dir=str(native),
        opd_native_students=1,
        opd_teacher_incremental=True,
        loss_type="sparse_reverse_kl",
        hf_checkpoint=TOKENIZER,
        custom_rm_path=None,
        rm_url=f"{teacher.url}/generate",
        opd_teacher_urls=None,
        opd_teacher_replica_url=None,
        opd_teacher_token_budgets=None,
        opd_teacher_concurrency=1,
        sglang_router_request_timeout_secs=60,
    )
    state = SimpleNamespace(args=args, aborted=False)
    sample = Sample(index=0, metadata={"family": "r2e_gym", "task_id": "t"})
    generate_input = GenerateFnInput(state=state, sample=sample, sampling_params={}, evaluation=False)
    teacher.start()
    threading.Thread(target=executor, daemon=True).start()
    try:
        with pytest.raises(NonRetryableError, match="attempt 0 call 0: the teacher failed 2 tries"):
            asyncio.run(native_attempt.generate(generate_input))
    finally:
        teacher.stop()
    assert len(tries) == 2 and json.loads(done.read_text())["end_state"] == "infrastructure_error"


def test_with_token_budgets_the_teacher_follows_an_attempt_from_call_0_once_its_threshold_call_has_an_answer(tmp_path):
    """The reader of --opd-teacher-incremental with --opd-teacher-token-budgets: no call while call ``EARLY_CALL`` has
    no published answer, then every answered call from call 0 on; a 400 answer counts."""
    native, path = tmp_path / "native", tmp_path / "attempt"
    (native / "running" / "job-1").mkdir(parents=True)
    path.mkdir()
    claim = {"caller": native_attempt.CALLER, "attempt_path": str(path)}
    (native / "running" / "job-1" / "5.json").write_text(json.dumps(claim))
    _record(path, 0, SYSTEM, [21])
    _record(path, 1, SYSTEM + [21] + TOOL_1, [22])
    _record(path, 2, SYSTEM + [21] + TOOL_1 + [22] + TOOL_2, None)

    async def run():
        calls = native_attempt._answered_calls(native, "5.json", 2, TOKENIZER)
        first = asyncio.ensure_future(anext(calls))
        await asyncio.sleep(5)
        assert not first.done()
        _record(path, 2, SYSTEM + [21] + TOOL_1 + [22] + TOOL_2, [], status=400)
        return [await asyncio.wait_for(first, 10), await asyncio.wait_for(anext(calls), 10)]

    assert asyncio.run(run()) == [
        (0, SYSTEM + [21], len(SYSTEM)),
        (1, SYSTEM + [21] + TOOL_1 + [22], len(SYSTEM) + 1 + len(TOOL_1)),
    ]
