"""Reads a finished native attempt for ``native_attempt``: its recorded calls, whether they hold all its targets,
and its chains. It imports only the standard library, so that the child process ``native_attempt`` reads each attempt
in starts without miles' imports.
"""

import functools
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# the student's HTTP 400 for a prompt of p >= C IDs (sglang --state-passing-enforce-context-length): the native agent
# ends the attempt there as an infrastructure error, which for distillation is its context budget, truncated
CONTEXT_FILLED = re.compile(r"The input \((\d+) tokens\) is longer than the model's context length \((\d+) tokens\)\.")
# a later prompt renders the previous call's output anew: it continues that call's chain while it differs from the
# previous prompt and output only from the last prompt token on, each change a replacement of at most TOLERANCE tokens
# of the same text, or with a </think> the template adds, after which ANCHOR tokens agree again, or the output's rest
# (KETTEN-PLAN.md); the measured replacements leave a gap between 11 and 16 tokens
TOLERANCE, ANCHOR = 12, 4
# the template's </think> after an output without one, as measured (KETTEN-CODE.md, Strikte Variante): the ends of the
# earlier and the later IDs, before which their text agrees: \n</think>, </think>\n\n after a \n, and an empty
# thinking block's \n\n</think>\n\n in place of the generation prompt's \n
THINK_ADDED = [((), (198, 248069)), ((), (248069, 271)), ((198,), (271, 248069, 271))]


def recorded_calls(path: Path, *, with_logprobs: bool = False):
    """The recorded calls in order, as index, HTTP status, prompt IDs and output IDs, with optional sampled logprobs.
    The status is None without an answer, and the IDs are None unless a 200 answer carries the IDs of its token usage."""
    for request in sorted(path.glob("call_*.request.json"), key=lambda p: int(p.name[5:].split(".")[0])):
        stem = request.name.split(".")[0]
        response = path / f"{stem}.response.json"
        answer = recorded_answer(response) if response.exists() else (None, None, None, None)
        yield (int(stem[5:]), *(answer if with_logprobs else answer[:3]))


def recorded_answer(response: Path) -> tuple[int, list[int] | None, list[int] | None, list[float] | None]:
    """The HTTP status, prompt and generated IDs, and optional sampled logprobs from a recorded answer."""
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
        return record["http_status"], None, None, None
    logprobs = sglext.get("output_logprobs")
    return record["http_status"], prompt, outputs[0], logprobs[0] if logprobs else None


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
    for (index, status, prompt, output, _), (_, recorded, known) in zip(calls, record["calls"], strict=True):
        running = status is None and recorded is None and index == len(calls) - 1
        if prompt is None and known != 0 and not running:
            return f"call {index}: status {status}, output tokens {known}"
        if output is not None and known != len(output):
            return f"call {index}: generated IDs {len(output)}, output tokens {known}"
    generated = sum(len(output) for _, _, _, output, _ in calls if output is not None)
    total, complete = result.get("output_tokens"), result.get("token_count_complete") is True
    if (complete and generated != total) or (type(total) is int and generated < total):
        return f"generated IDs {generated}, output tokens {total}"
    return None


@functools.cache
def _vocabulary(tokenizer: str) -> tuple[dict[int, str], dict[str, int]]:
    """The byte-level BPE vocabulary of ``tokenizer``/tokenizer.json, each token as its raw string, and the byte each
    character of those strings stands for; read once per process."""
    vocabulary = json.loads((Path(tokenizer) / "tokenizer.json").read_text())
    # GPT-2's bytes_to_unicode: the printable bytes stand for themselves, the others for 256 and up in order
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    other = [b for b in range(256) if b not in printable]
    byte = {chr(b): b for b in printable} | {chr(256 + k): b for k, b in enumerate(other)}
    character = {b: c for c, b in byte.items()}
    raw = {i: s for s, i in vocabulary["model"]["vocab"].items()}
    raw |= {t["id"]: "".join(character[b] for b in t["content"].encode()) for t in vocabulary["added_tokens"]}
    return raw, byte


def same_text(old: list[int], new: list[int], tokenizer: str) -> bool:
    """Whether ``new`` is ``old`` tokenized anew, its text decoded as the server decodes generated bytes, or that with
    a ``THINK_ADDED``; an ID without a string in the vocabulary, such as one of the model's padding IDs, has no text."""
    raw, byte = _vocabulary(tokenizer)

    def text(ids):
        if all(i in raw for i in ids):
            return bytes(byte[c] for i in ids for c in raw[i]).decode(errors="replace")

    return any(
        old[len(old) - len(a) :] == list(a)
        and new[len(new) - len(b) :] == list(b)
        and (before := text(old[: len(old) - len(a)])) is not None
        and before == text(new[: len(new) - len(b)])
        for a, b in [((), ()), *THINK_ADDED]
    )


def continuation(previous: tuple, prompt: list[int], tokenizer: str) -> tuple[int, int] | None:
    """Where ``prompt`` continues the chain whose last observed call ``previous`` was ``(call_index, prompt,
    output)``: the start of its new context and the tokens it replaced, or None if it starts a new chain; ``tokenizer``
    is the directory of the IDs' tokenizer.json."""
    _, before, output = previous
    n = len(before)
    if prompt[:n] == before and prompt[n : n + len(output)] == output:
        return n + len(output), 0
    # a change before the last prompt token is a new context, such as a compacted or cut history
    if prompt[: n - 1] != before[: n - 1]:
        return None
    a, b = before[n - 1 :] + output, prompt[n - 1 :]
    i = j = replaced = 0
    while i < len(a):
        if j < len(b) and a[i] == b[j]:
            i, j = i + 1, j + 1
            continue
        # the smallest replacement of x tokens of a by y of b after which ANCHOR tokens, or a's rest, agree again
        step = next(
            (
                (x, d - x)
                for d in range(1, TOLERANCE + 1)
                for x in range(d + 1)
                if i + x < len(a)
                and a[i + x : i + x + ANCHOR] == b[j + d - x : j + d - x + min(ANCHOR, len(a) - i - x)]
            ),
            None,
        )
        if step is None or not same_text(a[i : i + step[0]], b[j : j + step[1]], tokenizer):
            return None
        i, j, replaced = i + step[0], j + step[1], replaced + sum(step)
    return n - 1 + j, replaced


def follow(
    tokens: list[int] | None, previous: tuple | None, prompt: list[int], tokenizer: str
) -> tuple[list[int], tuple | None]:
    """The chain an observed call with ``prompt`` belongs to, its new context added, and its ``continuation``:
    ``tokens`` extended, or a new chain at ``prompt`` (None). ``pack`` and the scoring while an attempt runs both build
    their chains with it, so that the teacher scores exactly the trained chains."""
    joined = None if previous is None else continuation(previous, prompt, tokenizer)
    if joined is None:
        return list(prompt), None
    tokens.extend(prompt[joined[0] :])
    return tokens, joined


def pack(calls, tokenizer: str, logprobs_by_call: dict[int, list[float]] | None = None) -> tuple[list, dict]:
    """The chains with targets as ``(tokens, opd_calls)``, each cut after its last target, and the attempt's pack
    counts: a transition is a pair of observed calls with adjacent indices, a mismatch one whose later call starts a
    new chain, a tolerated one whose later call continues the chain on a rendering that differs from the earlier
    call's IDs, ``tolerated_tokens`` sums the tokens they replaced, and ``extra_prefix_tokens`` sums the full prompts
    of the chains started after the first, which the teacher and the trainer compute again."""
    chains, tokens, previous = [], None, None
    counts = dict.fromkeys(
        [
            "calls",
            "observed",
            "transitions",
            "mismatches",
            "tolerated",
            "tolerated_tokens",
            "generated_tokens",
            "extra_prefix_tokens",
        ],
        0,
    )
    for call_index, prompt, output in calls:
        counts["calls"] += 1
        if prompt is None:
            continue
        counts["observed"] += 1
        counts["generated_tokens"] += len(output)
        tokens, joined = follow(tokens, previous, prompt, tokenizer)
        if joined is None:
            counts["extra_prefix_tokens"] += 0 if previous is None else len(prompt)
            spans = []
            chains.append((tokens, spans))
        if previous is not None and previous[0] == call_index - 1:
            counts["transitions"] += 1
            counts["mismatches"] += joined is None
            counts["tolerated"] += joined is not None and joined[1] > 0
            counts["tolerated_tokens"] += 0 if joined is None else joined[1]
        previous = call_index, prompt, output
        if output:
            spans.append([call_index, len(tokens), len(tokens) + len(output)])
            tokens.extend(output)
    chains = [(tokens[: spans[-1][2]], spans) for tokens, spans in chains if spans]
    counts["chains"] = len(chains)
    if logprobs_by_call is not None:
        # Project onto the same spans as the training mask, even after re-rendering and forks.
        scored_chains = []
        for tokens, spans in chains:
            prompt_length = spans[0][1]
            logprobs = [0.0] * (len(tokens) - prompt_length)
            for index, start, end in spans:
                logprobs[start - prompt_length : end - prompt_length] = logprobs_by_call[index]
            scored_chains.append((tokens, spans, logprobs))
        chains = scored_chains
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


async def _read_attempt(
    record: dict, tokenizer: str, *, rl: bool = False, with_logprobs: bool = False
) -> tuple[str | None, str | None, list, dict]:
    """The attempt's end state, why its calls may lack targets, its chains and pack counts; runs in a child process,
    off the rollout loop."""
    path = Path(record["attempt_path"])
    # the responses go cold on Lustre over the attempt's run: read them ahead in parallel for recorded_calls, which
    # reads them one by one
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(_read_quietly, sorted(path.glob("call_*.response.json"))))
    result = json.loads((path / "result.json").read_text())
    calls = list(recorded_calls(path, with_logprobs=True))
    end_state, damaged = result["status"], damage(calls, record, result)
    if "verify_timeout" in record and (damaged is None or rl):
        # the executor confirmed the worker's cleanup after its final verification gave no verdict in time
        end_state = "verifier_error"
    elif end_state == "infrastructure_error" and damaged is None and _context_filled(path, calls, record, result):
        end_state = "truncated"
    logprobs_by_call = None
    if with_logprobs and damaged is None:
        logprobs_by_call = {}
        for index, _, _, output, logprobs in calls:
            if not output:
                continue
            if (
                not isinstance(logprobs, list)
                or len(logprobs) != len(output)
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in logprobs)
            ):
                damaged = f"call {index}: missing or invalid sampled output logprobs"
                logprobs_by_call = None
                break
            logprobs_by_call[index] = logprobs
    chains, counts = pack(((i, prompt, output) for i, _, prompt, output, _ in calls), tokenizer, logprobs_by_call)
    counts["loop"] = int(command_loop(path))
    if rl:
        counts["solved"] = int(end_state == "completed" and result.get("correct") is True)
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
