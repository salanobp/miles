"""Reads a finished native attempt for ``native_attempt``: its recorded calls, whether they hold all its targets,
and its chains. It imports only the standard library, so that the child process ``native_attempt`` reads each attempt
in starts without miles' imports.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# the student's HTTP 400 for a prompt of p >= C IDs (sglang --state-passing-enforce-context-length): the native agent
# ends the attempt there as an infrastructure error, which for distillation is its context budget, truncated
CONTEXT_FILLED = re.compile(r"The input \((\d+) tokens\) is longer than the model's context length \((\d+) tokens\)\.")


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


def command_loop(path: Path) -> bool:
    """The datasets' loop rule (rollout-pipeline operator/hh/datasets/build.py ``loop_flag``, on the executed tool
    calls as eval_suite/golden_coding.py ``command_loop``): one command, or a period of two or three, three times in a
    row among the model's commands."""
    commands = []
    for tool in sorted(path.glob("tool_*.json"), key=lambda p: int(p.stem[5:])):
        try:
            function = json.loads(tool.read_text())["call"].get("function")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            # only logged: an unreadable record counts as no command rather than costing the attempt its targets
            commands.append(None)
            continue
        if function is None:
            # the harness's own records, not tool calls of the model
            continue
        try:
            arguments = json.loads(function.get("arguments"))
        except (TypeError, ValueError, AttributeError):
            arguments = {}
        command = arguments.get("command") if isinstance(arguments, dict) else None
        commands.append((command.strip() or None) if isinstance(command, str) else None)
    return any(
        None not in commands[i : i + p]
        and commands[i : i + p] == commands[i + p : i + 2 * p] == commands[i + 2 * p : i + 3 * p]
        for p in (1, 2, 3)
        for i in range(len(commands) - 3 * p + 1)
    )


def _read_quietly(path: Path) -> None:
    """Reads ``path`` into the page cache for the code that reads it next; never raises."""
    try:
        path.read_bytes()
    except OSError:
        pass


async def _read_attempt(record: dict) -> tuple[str | None, str | None, list, dict]:
    """The attempt's end state, why its calls may lack targets, its chains and pack counts; runs in a child process,
    off the rollout loop."""
    path = Path(record["attempt_path"])
    # the responses go cold on Lustre over the attempt's run: read them ahead in parallel for recorded_calls, which
    # reads them one by one
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(_read_quietly, sorted(path.glob("call_*.response.json"))))
    result = json.loads((path / "result.json").read_text())
    calls = list(recorded_calls(path))
    chains, counts = pack((index, prompt, output) for index, _, prompt, output in calls)
    counts["loop"] = int(command_loop(path))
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
