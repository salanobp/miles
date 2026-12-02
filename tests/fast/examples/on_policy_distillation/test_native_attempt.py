import asyncio
import json
from pathlib import Path

import pytest

from examples.on_policy_distillation import native_attempt

# generated IDs of three real native calls, each ending with its stop token
OUTPUTS = json.loads((Path(__file__).parent / "native_outputs.json").read_text())["outputs"]
SYSTEM, TOOL_1, TOOL_2, NUDGE = (list(range(start, start + n)) for start, n in [(1000, 40), (2000, 30), (3000, 20)] + [(4000, 12)])
STOP = 248046


def _record(path: Path, call_index: int, prompt: list[int], output: list[int] | None, status: int = 200, **sglext):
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
        body = {"object": "error", "message": "the prompt exceeds the context length", "code": status}
    (path / f"{stem}.response.json").write_text(
        json.dumps({"at": "t", "http_status": status, "headers": {}, "body": json.dumps(body), "http_retry_count": 0})
    )


def _finish(path: Path, status: str) -> Path:
    (path / "result.json").write_text(json.dumps({"status": status, "rollout_index": 7}))
    return path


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
    return _finish(path, "timeout")


def test_a_timed_out_attempt_keeps_its_answered_calls_and_starts_a_new_chain_where_the_prompt_was_rewritten(tmp_path):
    o0, o1, o2 = OUTPUTS
    end_state, chains, counts = asyncio.run(native_attempt._read_attempt(str(_timed_out_attempt(tmp_path))))

    assert end_state == "timeout"
    first = SYSTEM + o0 + TOOL_1 + o1 + TOOL_2 + [STOP]
    second = SYSTEM + o0[50:] + TOOL_1 + o1 + TOOL_2 + [STOP] + NUDGE + o2
    assert chains == [(first, [[0, 40, 150], [1, 180, 226], [3, 246, 247]]), (second, [[4, 209, 301]])]
    assert counts == {
        "calls": 6,
        "observed": 4,
        "mismatches": 1,
        "generated_tokens": 110 + 46 + 1 + 92,
        "transitions": 3,
        "chains": 2,
        "extra_prefix_tokens": len(first),
    }


def test_a_call_without_generated_ids_adds_its_context_but_no_target(tmp_path):
    o0, o1, _ = OUTPUTS
    _record(tmp_path, 0, SYSTEM, [])
    _record(tmp_path, 1, SYSTEM + TOOL_1, o1)
    _record(tmp_path, 2, SYSTEM + TOOL_1 + o1 + TOOL_2, [])
    end_state, chains, counts = asyncio.run(native_attempt._read_attempt(str(_finish(tmp_path, "completed"))))

    # the chain ends with its last target
    assert end_state == "completed" and chains == [(SYSTEM + TOOL_1 + o1, [[1, 70, 116]])]
    assert counts == {
        "calls": 3,
        "observed": 3,
        "mismatches": 0,
        "generated_tokens": 46,
        "transitions": 2,
        "chains": 1,
        "extra_prefix_tokens": 0,
    }


@pytest.mark.parametrize("broken", [{"input_ids": None}, {"output_ids": [OUTPUTS[0][:-1]]}])
def test_an_answer_without_the_ids_of_its_usage_fails_a_trainable_attempt_and_is_skipped_otherwise(tmp_path, broken):
    o0 = OUTPUTS[0]
    _record(tmp_path, 0, SYSTEM, o0)
    _record(tmp_path, 1, SYSTEM + o0 + TOOL_1, o0, **broken)
    with pytest.raises(ValueError, match="call_0001.response.json"):
        asyncio.run(native_attempt._read_attempt(str(_finish(tmp_path, "truncated"))))

    (tmp_path / "result.json").unlink()
    end_state, chains, counts = asyncio.run(native_attempt._read_attempt(str(_finish(tmp_path, "infrastructure_error"))))
    assert end_state == "infrastructure_error" and chains == [(SYSTEM + o0, [[0, 40, 150]])]
    assert (counts["calls"], counts["observed"], counts["generated_tokens"]) == (2, 1, 110)
