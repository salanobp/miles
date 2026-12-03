"""Bottleneck analysis of one OPD run (stdlib only) from what observer.py and sidecar.py recorded.

python3 -E -s -B analyze.py --kpi RUN/kpi --rollout-pipeline ROLLOUT_PIPELINE [--window START_UNIX STOP_UNIX]
        [--log PATH_OR_GLOB ...]      (logs with 'opd_teacher_call {json}' lines, e.g. the miles driver log)
        [--timing GLOB ...]           (timing.jsonl of the rollout-pipeline attempt processes)
        [--segment-length S]
Writes RUN/kpi/analysis.json and RUN/kpi/summary.md. Default window: start of the first rollout phase to the
last observed event. Stocks (occupancy, calls in flight) use every interval overlapping the window, open ends
censored at the last observation; flows (completions, tokens, bytes) count what finished inside the window.
SGLang server KPIs reuse rollout-pipeline tools/compaction_run/kpi_analyze.py. Missing sources are reported as
missing, never as zero.
"""

import argparse
import bisect
import glob
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

# Step labels for GPU samples; where phases overlap the one started last wins (on equal start the later entry).
STEP_LABELS = (
    ("rollout_manager", "rollout", "Rollout"),
    ("train", "train", "Training"),
    ("train", "update_weights", "Gewichtssync"),
)
QUALITY = ("rollout/repetition_frac", "rollout/truncated_ratio", "rollout/response_len/mean")
SYNC = ("update_weights", "finalize_and_resume", "ici_")
# token cap per rank and micro-batch of the build run (Orchestrator 23:27)
MICRO_BATCH_TOKENS = 131072
WORKER_SPANS = {
    "http_wait": "offene HTTP-Anfragen",
    "verify": "aktive Verifier",
    "verify_queue_wait": "wartende Verifier",
}


def merged(intervals):
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def union(intervals):
    return sum(b - a for a, b in merged(intervals))


def clipped(intervals, lo, hi):
    return [(max(lo, a), min(hi, b)) for a, b in intervals if min(hi, b) > max(lo, a)]


def minus(a, b, holes):
    """The pieces of [a, b) outside the holes."""
    out = []
    for c, d in merged(clipped(holes, a, b)):
        if c > a:
            out.append((a, c))
        a = d
    return out + [(a, b)] if b > a else out


def load_observer(kpi, ka):
    processes = []
    for path in sorted((kpi / "observer").glob("*.jsonl")):
        proc = {"file": path.name, "role": "?", "rank": -1, "gpus": [], "phases": [], "open": {}, "dropped": 0}
        for kind in ("metrics", "trajectory", "topology", "sample", "train_tokens", "train_tokens_done"):
            proc[kind] = []
        for row in ka.jsonl(path):
            kind = row.pop("ev", None)
            if kind == "process":
                proc.update(role=row["role"], rank=row["rank"], gpus=row["gpus"])
            elif kind == "phase_start":
                proc["open"][(row["name"], row["t0"])] = True
            elif kind == "phase":
                proc["phases"].append((row["name"], row["t0"], row["t1"]))
                proc["open"].pop((row["name"], row["t0"]), None)
            elif kind == "dropped":
                proc["dropped"] += row["lines"]
            elif kind in ("metrics", "trajectory", "topology", "sample", "train_tokens", "train_tokens_done"):
                proc[kind].append(row)
        # A phase still running when the data ends (or hung) is censored at the last observation, never finished.
        proc["phases"] += [(name, t0, float("inf")) for name, t0 in proc["open"]]
        processes.append(proc)
    return processes


def exclusive(phases):
    """Exclusive intervals per phase name: a phase loses the time of the phases nested in it. Nesting is decided on
    the full intervals, before any cut to a window; of two equal intervals the one reported first (the inner) keeps it.
    """
    rows = sorted(phases, key=lambda r: (r[1], -r[2]))
    starts = [a for _, a, _ in rows]
    out = {}
    for i, (name, a, b) in enumerate(rows):
        inner = [
            rows[j][1:]
            for j in range(bisect.bisect_left(starts, a), bisect.bisect_right(starts, b))
            if j != i and rows[j][2] <= b and (rows[j][1:] != (a, b) or j < i)
        ]
        out.setdefault(name, []).extend(minus(a, b, inner))
    return out


def phase_seconds(pieces, lo, hi):
    out = {name: union(clipped(parts, lo, hi)) for name, parts in pieces.items()}
    out = {name: seconds for name, seconds in out.items() if seconds > 0}
    out["(ohne Phase)"] = (hi - lo) - union(clipped([p for parts in pieces.values() for p in parts], lo, hi))
    return out


def trainer_split(pieces, rollout, lo, hi):
    """Exclusive trainer seconds: waiting while a rollout phase runs, waiting otherwise (checkpoint, eval, offload,
    the rollout side's conversion and object-store put: not attributed), weight sync, the train timer's own time
    (shard fetch from the object store, tensors, data iterator, logging) and its timed inner phases (log-probs,
    optimizer steps)."""
    out = {
        "Warten während Rollout": 0.0,
        "Warten sonst (unzugeordnet)": 0.0,
        "Gewichtssync": 0.0,
        "Training: Datenübernahme": 0.0,
        "Training: Rechnen": 0.0,
    }
    for name, parts in pieces.items():
        parts = clipped(parts, lo, hi)
        if name == "train_wait":
            during = sum(union(clipped(rollout, a, b)) for a, b in parts)
            out["Warten während Rollout"] += during
            out["Warten sonst (unzugeordnet)"] += union(parts) - during
        elif any(key in name for key in SYNC):
            out["Gewichtssync"] += union(parts)
        elif name in ("train", "train_data_fetch"):
            out["Training: Datenübernahme"] += union(parts)
        else:
            out["Training: Rechnen"] += union(parts)
    out["ohne Trainer-Phase"] = (hi - lo) - sum(out.values())
    return out


def sampled(intervals, lo, hi, ka):
    """Time-weighted mean and max of a stock, plus its distribution on a 5 s grid (as rollout-pipeline samples)."""
    gauge = ka._pool_gauge(intervals, lo, hi)
    times = [row["unix"] for row in gauge["time_series"]]
    grid = [lo + 2.5 + 5 * i for i in range(max(1, int((hi - lo) // 5)))]
    values = [gauge["time_series"][max(0, bisect.bisect_right(times, t) - 1)]["value"] for t in grid]
    return {**ka.dist(values), "mean": gauge["mean"], "max": gauge["max"]}


def attempts_of(events, last):
    """Attempt lifecycles in emission order (per-turn spans of agent sessions arrive at attempt_end); attempts and
    spans still open are censored at the last observation."""
    open_, done = {}, []
    for event in events:
        key, kind = event["sample_index"], event["kind"]
        if kind == "attempt_start":
            open_[key] = {"start": event["ts"], "slot": None, "gen": [], "tool": [], "turns": []}
            continue
        attempt = open_.get(key)
        if attempt is None:
            continue
        if kind == "gen_start" and event["turn"] == -1:
            attempt["slot"] = event["ts"]
        elif kind in ("gen_start", "tool_start"):
            attempt[f"_{kind}"] = event["ts"]
        elif kind in ("gen_end", "tool_end"):
            span = kind.split("_")[0]
            begin = attempt.pop(f"_{span}_start", None)
            if begin is not None:
                attempt[span].append((begin, event["ts"]))
            if span == "gen":
                # Reconstructed session spans carry no token count: unknown, not zero.
                tokens = int(event["detail"]) if str(event["detail"]).isdigit() else None
                attempt["turns"].append((begin, event["ts"], tokens))
        elif kind == "attempt_end":
            attempt.update(end=event["ts"], status=event["detail"], censored=False)
            done.append(open_.pop(key))
    for attempt in open_.values():
        attempt.update(end=last, status="offen", censored=True)
        for span in ("gen", "tool"):
            if f"_{span}_start" in attempt:
                attempt[span].append((attempt.pop(f"_{span}_start"), last))
    return done + list(open_.values())


def rollout_kpis(attempts, rollouts, lo, hi, ka):
    overlapping = [a for a in attempts if a["start"] < hi and a["end"] > lo]
    if not overlapping:
        return {"status": "NOT_INSTRUMENTED" if not attempts else "NO_ATTEMPT_IN_WINDOW"}
    seconds = {"Warten auf Slot": 0.0, "Schüler-Generierung": 0.0, "Werkzeuge/Sandbox": 0.0, "Rest im Versuch": 0.0}
    for a in overlapping:
        # attempt_start precedes the semaphore: without a grant the attempt queued until it ended (or the data did)
        slot = a["slot"] if a["slot"] is not None else a["end"]
        gen = union(clipped(a["gen"], lo, hi))
        busy = union(clipped(a["gen"] + a["tool"], lo, hi))
        seconds["Warten auf Slot"] += union(clipped([(a["start"], slot)], lo, hi))
        seconds["Schüler-Generierung"] += gen
        seconds["Werkzeuge/Sandbox"] += busy - gen
        seconds["Rest im Versuch"] += max(0.0, union(clipped([(slot, a["end"])], lo, hi)) - busy)
    total = sum(seconds.values())
    ended = [a for a in attempts if not a["censored"] and lo <= a["end"] < hi]
    turns = [t for a in attempts for t in a["turns"] if lo <= t[1] < hi]
    known = [t for t in turns if t[2] is not None]
    tails = []
    for r0, r1 in rollouts:
        ends = sorted(a["end"] for a in attempts if not a["censored"] and r0 <= a["end"] <= r1)
        if len(ends) >= 10 and r1 > r0:
            tails.append((r1 - ends[int(0.9 * len(ends)) - 1]) / (r1 - r0))
    return {
        "status": "INSTRUMENTED",
        "attempts_overlapping_window": len(overlapping),
        "attempts_censored": sum(a["censored"] for a in overlapping),
        "slot_seconds": seconds,
        "slot_seconds_share": {k: v / total for k, v in seconds.items()} if total else None,
        "active_attempts": sampled([(a["slot"], a["end"]) for a in overlapping if a["slot"] is not None], lo, hi, ka),
        "generations_in_flight": sampled([s for a in overlapping for s in a["gen"]], lo, hi, ka),
        "tools_in_flight": sampled([s for a in overlapping for s in a["tool"]], lo, hi, ka),
        "attempts_ended_in_window": len(ended),
        "status_counts": {s: sum(a["status"] == s for a in ended) for s in sorted({a["status"] for a in ended})},
        "ended_attempt_seconds": ka.dist([a["end"] - a["start"] for a in ended]),
        "ended_attempt_turns": ka.dist([len(a["turns"]) for a in ended]),
        "generations_ended_in_window": len(turns),
        "generations_with_token_count": f"{len(known)} / {len(turns)}",
        "generated_tokens_counted": sum(t[2] for t in known),
        "generated_tokens_counted_per_wall_second": sum(t[2] for t in known) / (hi - lo),
        "decode_tokens_per_generation_second": (
            sum(t[2] for t in known) / sum(t[1] - t[0] for t in known)
            if known and sum(t[1] - t[0] for t in known) > 0
            else None
        ),
        "last_10pct_attempts_share_of_rollout_phase": ka.dist(tails),
    }


def server_devices(row):
    """Devices of one SGLang server: its CUDA_VISIBLE_DEVICES from base-gpu-id on, tp x dp of them."""
    ids = (row.get("cuda_visible_devices") or "").split(",")
    if not all(i.strip().isdigit() for i in ids):
        return None
    flags = row["flags"]
    base = int(flags.get("base-gpu-id") or 0)
    return {int(i) for i in ids[base : base + int(flags.get("tp-size") or 1) * int(flags.get("dp-size") or 1)]}


def gpu_groups(processes, servers, names, visible):
    groups = {}
    for proc in processes:
        if proc["role"] == "train":
            groups.setdefault("Trainer", set()).update(proc["gpus"])
        elif proc["role"] == "command":
            groups.setdefault("Schüler-Engine (miles)", set()).update(proc["gpus"])
        for topology in proc["topology"]:
            for engine in topology["engines"]:
                port = engine["addr"].rsplit(":", 1)[-1].strip("/")
                groups.setdefault(names.get(port, "Schüler-Engine (miles)"), set()).update(
                    int(g[1]) for g in engine["gpus"]
                )
    unassigned = []
    for row in servers:
        devices = server_devices(row)
        if devices is None:
            unassigned.append(names[row["port"]])
        else:
            groups.setdefault(names[row["port"]], set()).update(devices)
    owners = {}
    for group, gpus in groups.items():
        for gpu in gpus:
            owners.setdefault(gpu, []).append(group)
    return {
        "groups": {group: sorted(gpus) for group, gpus in groups.items() if gpus},
        "shared_devices": {gpu: names for gpu, names in sorted(owners.items()) if len(names) > 1},
        "unassigned_visible_devices": sorted(visible - set(owners)),
        "servers_without_device_list": unassigned,
        "visible_devices": len(visible),
    }


def gpu_samples(kpi):
    """nvidia-smi rows of the sidecar: (unix, index, util %, memory.used MiB or None)."""
    path = kpi / "gpu.csv"
    if not path.is_file():
        return None
    rows = []
    for line in path.read_text().splitlines():
        try:
            stamp, index, util, memory = (part.strip() for part in line.split(",")[:4])
            at = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append((at, int(index), int(util), int(memory) if memory.isdigit() else None))
        except ValueError:
            continue
    return rows


def gpu_kpis(rows, groups, labels, lo, hi):
    if rows is None:
        return {"status": "NOT_INSTRUMENTED"}
    starts = [t0 for t0, _, _ in labels]
    longest = max((t1 - t0 for t0, t1, _ in labels), default=0)
    per = {}
    for at, index, util, memory in rows:
        if not lo <= at <= hi:
            continue
        label = "sonst"
        # The latest-starting phase that still runs wins; nothing that started longer than `longest` ago can.
        for t0, t1, name in reversed(labels[: bisect.bisect_right(starts, at)]):
            if at - t0 > longest:
                break
            if at < t1:
                label = name
                break
        per.setdefault(index, []).append((label, util, memory))
    out = {}
    for group, gpus in {**groups["groups"], "nicht zugeordnet": groups["unassigned_visible_devices"]}.items():
        samples = [s for gpu in gpus for s in per.get(gpu, [])]
        if not samples:
            continue
        by_label = {}
        for label, util, _ in samples:
            by_label.setdefault(label, []).append(util)
        memory = [m for _, _, m in samples if m is not None]
        out[group] = {
            "gpus": sorted(gpus),
            "gpus_without_samples": sorted(g for g in gpus if g not in per),
            "samples": len(samples),
            "idle_share": sum(u == 0 for _, u, _ in samples) / len(samples),
            "mean_util_pct": sum(u for _, u, _ in samples) / len(samples),
            # the maximum of the 1 s samples, not the allocator peak between them
            "observed_peak_memory_mib": max(memory, default=None),
            "by_step_phase": {
                k: {
                    "share_of_samples": len(v) / len(samples),
                    "idle_share": sum(u == 0 for u in v) / len(v),
                    "mean_util_pct": sum(v) / len(v),
                }
                for k, v in sorted(by_label.items())
            },
        }
    return {"status": "INSTRUMENTED", "groups": out}


def log_records(patterns, marker):
    """The JSON payloads of the '<marker> {json}' lines in the given logs."""
    records = []
    for path in sorted({p for pattern in patterns for p in glob.glob(pattern)}):
        with open(path, errors="replace") as stream:
            for line in stream:
                if f"{marker} " in line:
                    try:
                        records.append(json.loads(line.split(f"{marker} ", 1)[1]))
                    except ValueError:
                        continue
    return records


def members(c):
    """The native call indices a teacher line scores: call_index up to miles 81d9900a76, call_indices (one call or a
    pair in one physical request) after it; None without either."""
    if c.get("call_indices"):
        return list(c["call_indices"])
    return [c["call_index"]] if c.get("call_index") is not None else None


def work(c):
    """Teacher positions a line delivered: positions up to miles 81d9900a76, physical_positions (the cut rows between
    pair members included) after it."""
    return c["positions"] if "positions" in c else c["physical_positions"]


def native_calls(calls):
    """One entry per native call: the HTTP chunks of a long call suffix share (sample_index, call_index) and the
    original prompt length, and the call is done with its last chunk. A line without call_index is a call of its own.
    A paired line (call_indices) gives one entry per member (REVIEW-51); its prefix_tokens is the first member's, the
    second member's prefix is not in the line and stays open (prefix_open, prefix_tokens None); REVIEW-52: its bounds
    a + cut_positions + 1 <= c <= a + physical_positions - 1 (both members non-empty) are kept as prefix_bounds.
    """
    out = {}
    for i, c in enumerate(calls):
        ids = members(c)
        for k, m in enumerate(ids or [None]):
            key = (c.get("sample_index"), m) if m is not None else i
            entry = dict(c, call_index=m, call_indices=[m]) if ids else dict(c)
            if k:
                a, cut, phys = c.get("prefix_tokens"), c.get("cut_positions"), c.get("physical_positions")
                entry.update(prefix_tokens=None, prefix_open=True,
                             prefix_bounds=(a + cut + 1, a + phys - 1) if None not in (a, cut, phys) else None)
            call = out.setdefault(key, entry)
            call["t_done"] = max(call["t_done"], c["t_done"])
    return list(out.values())


def teacher_kpis(calls, by_id, checked, lo, hi, ka):
    """Client view of the teacher calls joined with the teacher's request record (same host clock, meta_info.id).
    A call appears once parsed, so calls still open at the end of the data are missing on the right edge."""
    if not calls:
        return {"status": "NOT_INSTRUMENTED"}
    overlapping = [(c["t_send"], c["t_parsed"]) for c in calls if c["t_send"] < hi and c["t_parsed"] > lo]
    done = [c for c in calls if lo <= c["t_done"] < hi]
    if not overlapping:
        return {"status": "NO_CALL_IN_WINDOW"}
    joined = [(c, by_id[c.get("request_id")]) for c in done if c.get("request_id") in by_id]
    joined = [(c, r) for c, r in joined if r["server_total"] is not None]
    # In an attempt whose own opd_attempt_pack line shows no prefix mismatch each request re-sends the previous one's
    # whole input, so the part the cache lacked was recomputed; without any pack line that length is only an upper
    # bound. Pairs come from the client's call list: a pair without both server records or without cached_tokens is
    # uncovered, never a miss. Only neighbor calls (i, i + 1) are compared (AP-4 review R1) and the scorer sends one
    # request per call in order, so a pair is one only with both call indices and the second the next one (Planner
    # 00:47); any other pair is none, like one of a mismatched attempt. A paired line holds two members in one request
    # and has no cache transition inside; the transition between two physical requests is from the last member of the
    # first to the first member of the next (Planner 16:56).
    attempts, reusable, hit, pairs, covered, unchecked = {}, 0, 0, 0, 0, 0
    for c in calls:
        if c.get("sample_index") is not None:
            attempts.setdefault(c["sample_index"], []).append(c)
    for index, chain in attempts.items():
        if checked is not None and checked.get(index) != 0:
            unchecked += index not in checked and any(lo <= c["t_done"] < hi for c in chain)
            continue
        chain.sort(key=lambda c: c["t_send"])
        for prev, call in zip(chain, chain[1:], strict=False):
            if not lo <= call["t_done"] < hi:
                continue
            if None in (members(prev), members(call)) or members(call)[0] != members(prev)[-1] + 1:
                continue
            pairs += 1
            before, now = by_id.get(prev.get("request_id")), by_id.get(call.get("request_id"))
            if None in (before, now) or None in (before["prompt_tokens"], now["prompt_tokens"], now["cached_tokens"]):
                continue
            covered += 1
            reuse = min(before["prompt_tokens"], now["prompt_tokens"])
            reusable += reuse
            hit += min(now["cached_tokens"], reuse)
    # server parts and transport only as sums over all calls of the window, else open (the share is in joined)
    full = len(joined) == len(done)
    queue, prefill = [r["scheduler_queue"] for _, r in joined], [r["prefill"] for _, r in joined]
    # planned call fields: t_headers (status and headers in, body not yet read) and the decoded arrays' bytes
    headers = None if any(c.get("t_headers") is None for c in done) else [c["t_headers"] for c in done]
    decoded = None if any(c.get("decoded_bytes") is None for c in done) else sum(c["decoded_bytes"] for c in done)
    return {
        "status": "INSTRUMENTED",
        "calls_done_in_window": len(done),
        "megabytes_per_wall_second": sum(c["response_bytes"] for c in done) / 1e6 / (hi - lo),
        "positions_per_wall_second": sum(work(c) for c in done) / (hi - lo),
        # REVIEW-51 P2: physical rows include the cut gap between pair members (cut_positions, inkr2); useful = physical - gap
        "pair_gap_positions": sum(c.get("cut_positions", 0) for c in done),
        "share_of_wall_time_with_open_call": union(clipped(overlapping, lo, hi)) / (hi - lo),
        "calls_in_flight": sampled(overlapping, lo, hi, ka),
        "positions": ka.dist([work(c) for c in done]),
        "prefix_tokens": ka.dist([c["prefix_tokens"] for c in done if c.get("prefix_tokens") is not None]),
        "response_megabytes": ka.dist([c["response_bytes"] / 1e6 for c in done]),
        "round_trip_seconds": ka.dist([c["t_done"] - c["t_send"] for c in done]),
        "client_parse_seconds": ka.dist([c["t_parsed"] - c["t_done"] for c in done]),
        "joined_with_server_record": f"{len(joined)} / {len(done)}",
        "server_queue_seconds": ka.dist([r["scheduler_queue"] for _, r in joined]),
        "server_prefill_seconds": ka.dist([r["prefill"] for _, r in joined]),
        "server_total_seconds": ka.dist([r["server_total"] for _, r in joined]),
        # Round trip minus the server's own time: client serialization, transfer both ways and event loops.
        "rest_serialization_transfer_seconds": ka.dist(
            [(c["t_done"] - c["t_send"]) - r["server_total"] for c, r in joined]
        ),
        # Sums over the calls done in the window (parallel calls add up): bytes and seconds per step, transport and
        # parse apart from the teacher's own queue and compute.
        "response_megabytes_total": sum(c["response_bytes"] for c in done) / 1e6,
        "decoded_megabytes_total": None if decoded is None else decoded / 1e6,
        "call_seconds_total": {
            "server_queue": sum(queue) if full and None not in queue else None,
            "server_prefill": sum(prefill) if full and None not in prefill else None,
            "transport_serialization": (
                sum((c["t_done"] - c["t_send"]) - r["server_total"] for c, r in joined) if full else None
            ),
            "body_receive": (
                None if headers is None else sum(c["t_done"] - h for c, h in zip(done, headers, strict=True))
            ),
            "client_parse": sum(c["t_parsed"] - c["t_done"] for c in done),
        },
        "prefix_reuse": {
            "basis": (
                "Versuche mit eigener Packzeile ohne Präfixabweichung (opd_attempt_pack), Paare nur benachbarter Calls"
                if checked is not None
                else "Obergrenze: Präfixgleichheit unbelegt"
            ),
            "attempts_without_pack_line_left_out": None if checked is None else unchecked,
            "pairs_with_cache_count": f"{covered} / {pairs}",
            "reusable_tokens": reusable,
            "cached_tokens": hit,
            "hit_share": hit / reusable if reusable and covered == pairs else None,
            "recomputed_tokens_per_wall_second": (reusable - hit) / (hi - lo) if covered == pairs else None,
        },
    }


def timing_files(patterns, ka):
    """(path, events, unix offset) of each attempt timing.jsonl with its header."""
    out = []
    for path in sorted({Path(p) for pattern in patterns for p in glob.glob(pattern, recursive=True)}):
        events = list(ka.jsonl(path))
        if events and {"unix_time", "monotonic"} <= set(events[0]):
            out.append((path, events, events[0]["unix_time"] - events[0]["monotonic"]))
    return out


def worker_timing(timings, patterns, lo, hi, last, ka):
    """Exclusive phase seconds and stocks (open model HTTP calls, verifiers, busy attempt processes) of the
    rollout-pipeline attempt processes, from their timing.jsonl. Spans of attempts without result.json are open
    until the last observation; those of a finished attempt without an end event are left out."""
    phases, spans, workers, files = {}, {name: [] for name in WORKER_SPANS}, [], 0
    for path, events, offset in timings:
        files += 1
        running = not (path.parent / "result.json").is_file()
        ends = {e["end"]: e["t"] + offset for e in events if "end" in e}
        for e in events:
            if e.get("phase") in spans and (e["begin"] in ends or running):
                spans[e["phase"]].append((e["t"] + offset, ends.get(e["begin"], last)))
        times = [e["t"] + offset for e in events if "t" in e]
        if times:
            workers.append((min(times), last if running else max(times)))
        for name, seconds in ka.exclusive(events, lo, hi, offset).items():
            phases[name] = phases.get(name, 0.0) + seconds
    total = sum(phases.values())
    if not files:
        return {"status": "NOT_INSTRUMENTED" if not patterns else "NO_TIMING_FILE", "attempt_files": 0}
    return {
        "status": "INSTRUMENTED",
        "attempt_files": files,
        "exclusive_seconds": phases,
        # a window without exclusive worker seconds has no shares; the stocks still count
        "share_of_spanned_seconds": (
            {k: v / total for k, v in sorted(phases.items(), key=lambda kv: -kv[1])} if total else {}
        ),
        "stocks": {label: sampled(spans[name], lo, hi, ka) for name, label in WORKER_SPANS.items()},
        "busy_attempt_processes": sampled(workers, lo, hi, ka),
        "capacity": "NICHT ERFASST: der Adapter meldet weder Worker- noch Verifier-Poolgröße",
    }


def native_outcomes(timings, lo, hi, gpus, done_dir):
    """Native results beside the attempt timing.jsonl, by rollout-pipeline live_kpis' rule: finished when result.json
    was persisted, valid if completed and not stopped, `correct` boolean, validation eligible and no quarantine. While
    a finished attempt lacks its validation or its persist time the rate stays missing, never a lower count.
    A done record with `verify_timeout` (miles 791a17d9fe, 600-s cap on the final verify) has no verdict, even when a
    verify that ended late by itself left `correct` in result.json (Coder 06:32)."""
    from live_kpis import result_time

    late = set()
    for record in done_dir.glob("[0-9]*.json"):  # prepare-*.json are readiness records
        value = json.loads(record.read_text())
        if "verify_timeout" in value and value.get("attempt_path"):
            late.add(os.path.realpath(value["attempt_path"]))
    out = {}
    for path, _, _ in timings:
        attempt = path.parent
        if not (attempt / "result.json").is_file() or not (attempt / "start.json").is_file():
            continue
        row = out.setdefault(
            json.loads((attempt / "start.json").read_text())["dataset"],
            {
                "finished": 0,
                "native_valid": 0,
                "missing_validation": 0,
                "missing_result_timestamp": 0,
                "verify_timeout_without_verdict": 0,
                "by_status": {},
            },
        )
        at, _ = result_time(attempt)
        if at is None:
            row["missing_result_timestamp"] += 1
            continue
        if not lo <= at < hi:
            continue
        value = json.loads((attempt / "result.json").read_text())
        audit = (
            json.loads((attempt / "validation.json").read_text()) if (attempt / "validation.json").is_file() else None
        )
        stopped = value.get("measurement_stopped") is True or value.get("aborted_by_round_end") is True
        row["finished"] += 1
        row["by_status"][value["status"]] = row["by_status"].get(value["status"], 0) + 1
        timed_out = os.path.realpath(attempt) in late
        row["missing_validation"] += audit is None and not timed_out  # REVIEW-30 P2: a timeout has no verdict either way
        row["verify_timeout_without_verdict"] += timed_out
        row["native_valid"] += bool(
            not timed_out
            and audit is not None
            and not stopped
            and value["status"] == "completed"
            and type(value.get("correct")) is bool
            and audit.get("eligible") is True
            and not (attempt / "quarantine.json").exists()
        )
    for row in out.values():
        complete = gpus and not row["missing_validation"] and not row["missing_result_timestamp"]
        row["native_valid_per_reserved_gpu_hour"] = (
            row["native_valid"] / (gpus * (hi - lo) / 3600) if complete else None
        )
    return out or "NICHT ERFASST (kein natives result.json neben den timing.jsonl)"


def train_updates(processes):
    """Successful optimizer updates, one train/step row each with identity (rollout, step): the step axis alone
    repeats when the steps per rollout vary. Trainer ranks report a rollout's train_tokens only after all its updates,
    so its real loss-mask ones are dated at the completion of its last update. A rollout counts only once every rank of
    the trainer process group (its world size as each rank's train_tokens_done line reports it; TP = PP = 1) wrote its
    closing train_tokens_done line, with as many rows read as the line reports. Without the file of train rank 0 (the
    metrics rank that logs train/step) or with dropped trainer lines, updates and tokens are unknown (lossy)."""
    updates = {}
    for proc in processes:
        for row in proc["metrics"]:
            if row["step_key"].endswith("train/step") and row["step"] is not None:
                rollout = next((v for k, v in row["metrics"].items() if k.endswith("rollout/step")), None)
                updates[(row["step_key"], None if rollout is None else int(rollout), row["step"])] = row["ts"]
    done = {}
    for (_, rollout, _), ts in updates.items():
        if rollout is not None:
            done[rollout] = max(done.get(rollout, ts), ts)
    known, seen, closed, world, short = {}, {}, {}, {}, set()
    for event in (e for proc in processes for e in proc["train_tokens"]):
        known[event["rollout_id"]] = known.get(event["rollout_id"], 0) + sum(b - a for a, b in event["targets"])
        seen[(event["rollout_id"], event["rank"])] = seen.get((event["rollout_id"], event["rank"]), 0) + 1
    for event in (e for proc in processes for e in proc["train_tokens_done"]):
        known.setdefault(event["rollout_id"], 0)
        closed.setdefault(event["rollout_id"], set()).add(event["rank"])
        # closing lines written before the world size was recorded leave the rollout unknown
        world[event["rollout_id"]] = max(world.get(event["rollout_id"], 0), event.get("world") or 0)
        if seen.get((event["rollout_id"], event["rank"]), 0) != event["rows"]:
            short.add(event["rollout_id"])
    trainers = [proc for proc in processes if proc["role"] == "train"]
    lossy = not any(proc["rank"] == 0 for proc in trainers) or any(proc["dropped"] for proc in trainers)
    tokens = {
        r: n
        for r, n in known.items()
        if not lossy and world.get(r) and r not in short and closed[r] >= set(range(world[r]))
    }
    partial = {r: n for r, n in known.items() if r not in tokens}
    return updates, done, tokens, partial, lossy


def throughput(updates, done, tokens, partial, lossy, gpus, lo, hi, ka):
    """AP-6 counter: real loss-mask ones of the rollouts whose last update completed in the window, per wall second
    and reserved GPU; exact per update only with one update per rollout. The bound variant runs from the first to the
    last such completion, so its tokens and seconds cover the same whole rollouts."""
    per_rollout = {}
    for _, rollout, _ in updates:
        per_rollout[rollout] = per_rollout.get(rollout, 0) + 1
    counted = sorted(r for r, t in done.items() if lo <= t < hi)
    missing = [r for r in counted if r not in tokens]
    # no rollout completed in the window is a measured stall (0), unless observer lines were dropped
    trained = None if missing or lossy else sum(tokens[r] for r in counted)
    ends = sorted(done[r] for r in counted)
    out = {
        "time_reference": "Abschluss des letzten Updates je Rollout (train/step); Tokens = echte Maskeneinsen",
        "reserved_gpus": gpus or None,
        "updates_per_rollout": ka.dist(list(per_rollout.values())),
        "exact_per_update": bool(per_rollout) and max(per_rollout.values()) == 1,
        "optimizer_steps_in_window": None if lossy else sum(lo <= t < hi for t in updates.values()),
        "rollouts_completed_in_window": None if lossy else len(counted),
        "trained_target_tokens": trained,
        "per_wall_second": None if trained is None else trained / (hi - lo),
        "per_reserved_gpu_second": None if trained is None or not gpus else trained / (hi - lo) / gpus,
        "rollouts_without_update": sorted(r for r in {**tokens, **partial} if r not in done),
        "rollouts_without_complete_train_tokens": missing,
        "known_partial_tokens_of_those": sum(partial.get(r, 0) for r in missing),
    }
    if len(ends) < 2 or missing:
        out["bound"] = "NICHT AUSWERTBAR (weniger als 2 Rollout-Abschlüsse im Fenster oder fehlende train_tokens)"
        return out
    bound = sum(tokens[r] for r in counted if ends[0] < done[r])
    seconds = ends[-1] - ends[0]
    out["bound"] = {
        "window_unix": [ends[0], ends[-1]],
        "rollouts": len(ends) - 1,
        "optimizer_steps": sum(ends[0] < t <= ends[-1] for t in updates.values()),
        "trained_target_tokens": bound,
        "per_wall_second": bound / seconds,
        "per_reserved_gpu_second": bound / seconds / gpus if gpus else None,
    }
    return out


def micro_batch_kpis(processes, finished, updates, done, complete, lossy, lo, hi, ka):
    """AP-6 fill of the executed micro-batches per update and DP rank (Orchestrator 23:31, Planner 23:32 and 23:40):
    context tokens of the consumed chains / (131072 x executed micro-batches), summed quotient-correctly over the
    window, with the chains per local update, the micro-batches repacking could save at most (above ceil(tokens /
    131072), per rank and so a loose bound for unchanged chain-to-rank assignment only: DP ranks run equally many
    micro-batches, and moving chains across ranks may save more) and the rank's actor_train seconds
    (inside the train phase of its closing line, so a confirmed empty rank counts too; one rank-update without them
    leaves the totals unknown beside the known part). In the sparse OPD's precomputed schedule (torch_native with
    sparse_reverse_kl) a rank's shard holds exactly its scheduled micro-batches, so with micro_batch_size 1 and no
    dynamic batch size a row is one executed micro-batch. The technical DP filler rows (sample_index -1, no targets,
    2 tokens; Coder 00:53) count in the denominator only and apart (PLAN.md, Füllquote im ersten Lauf), real chains
    without targets (discarded attempts kept in the batch, Orchestrator 00:54) in both and apart. That configuration
    is not in the events, so the window fill stays open with it as reason (rows above the cap and unequal row counts
    across the ranks of an update add to it) and the raw estimate under it stands apart with its absolute counts and
    the actor_train seconds. Counted are the rollouts with complete rows whose single update
    completed in the window and was their only planned step (train/step == rollout/step, as miles logs rollout x
    steps + step; rollout 0 cannot show it, and with wandb_always_use_train_step rollout/step is no rollout id); a
    globally skipped zero step logs no update and stays out."""
    if lossy:
        return "NICHT ERFASST (Trainerzeilen verworfen oder Datei von Trainer-Rang 0 fehlt)"
    steps = {}
    for _, rollout, step in updates:
        steps.setdefault(rollout, []).append(step)
    counted = sorted(r for r, t in done.items() if lo <= t < hi)
    single = {r for r in counted if r in complete and r > 0 and steps[r] == [r]}
    per, closed = {}, {}
    for proc in processes:
        for e in (e for e in proc["train_tokens"] if e["rollout_id"] in single):
            row = per.setdefault((e["rollout_id"], e["rank"]), {"lengths": [], "fillers": 0, "untargeted": []})
            # a filler row is told by its sample_index before anything else (Coder 00:53)
            if e["sample_index"] == -1:
                row["fillers"] += 1
            else:
                row["lengths"].append(e["total_length"])
                row["untargeted"] += [] if e["targets"] else [e["total_length"]]
        # the closing line dates the rank's train phase, a confirmed empty rank's too
        for e in (e for e in proc["train_tokens_done"] if e["rollout_id"] in single):
            closed[(e["rollout_id"], e["rank"])] = {"rows": e["rows"], "ts": e["ts"], "file": proc["file"]}
    table = []
    for (rollout, rank), close in sorted(closed.items()):
        row = per.get((rollout, rank), {"lengths": [], "fillers": 0, "untargeted": []})
        lengths, slots = row["lengths"], len(row["lengths"]) + row["fillers"]
        phases = finished[close["file"]]
        train = next(((a, b) for n, a, b in phases if n == "train" and a <= close["ts"] <= b), None)
        inner = [(a, b) for n, a, b in phases if n == "actor_train" and train and train[0] <= a and b <= train[1]]
        table.append(
            {
                "rollout": rollout,
                "rank": rank,
                "chains": len(lengths),
                "filler_slots": row["fillers"],
                "context_tokens": sum(lengths),
                "fill": sum(lengths) / (MICRO_BATCH_TOKENS * slots) if slots else None,
                # rank-seconds of the whole update and its overlap with the window; no inner phase is unknown, not 0
                "actor_train_seconds": sum(b - a for a, b in inner) if inner else None,
                "actor_train_seconds_in_window": (
                    sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in inner) if inner else None
                ),
            }
        )
    ranks = {}
    for row in table:
        ranks.setdefault(row["rank"], [0, 0])
        ranks[row["rank"]][0] += row["context_tokens"]
        ranks[row["rank"]][1] += row["chains"] + row["filler_slots"]
    tokens = sum(row["context_tokens"] for row in table)
    chains = sum(row["chains"] for row in table)
    fillers = sum(row["filler_slots"] for row in table)
    micro = chains + fillers
    saved = sum(
        row["chains"] + row["filler_slots"] - math.ceil(row["context_tokens"] / MICRO_BATCH_TOKENS) for row in table
    )
    over = sum(n > MICRO_BATCH_TOKENS for row in per.values() for n in row["lengths"])
    untargeted = [n for row in per.values() for n in row["untargeted"]]
    rows = {}
    for (rollout, _), close in closed.items():
        rows.setdefault(rollout, set()).add(close["rows"])
    unequal = sorted(r for r, counts in rows.items() if len(counts) > 1)
    reasons = [
        "Zeile = Mikrobatch nur mit MBS 1 ohne dynamische Batchgröße im geplanten Pfad von sparse_reverse_kl; "
        "nicht in den Ereignissen, die ANALYSE prüft die Startzeile"
    ]
    reasons += [f"{over} / {micro} Zeilen über der Kappe"] if over else []
    reasons += [f"ungleiche Zeilenzahlen der Ränge in Updates {unequal}"] if unequal else []
    timed = [row for row in table if row["actor_train_seconds"] is not None]
    known = {
        "rank_updates": f"{len(timed)} / {len(table)}",
        "rank_seconds": sum(row["actor_train_seconds"] for row in timed),
        "rank_seconds_in_window": sum(row["actor_train_seconds_in_window"] for row in timed),
    }
    # a rank-update without its inner phase leaves the totals unknown, the known part stands apart
    whole = len(timed) == len(table)
    return {
        "fill": f"OFFEN ({'; '.join(reasons)})",
        "technical_filler_slots": fillers,
        "raw_estimate": {
            "assumption": "jede train_tokens-Zeile eine ausgeführte Mikrobatch (MBS 1 ohne dynamische Batchgröße im "
            "geplanten Pfad von sparse_reverse_kl), Füllzeile = sample_index -1; rollout/step = Rollout-ID "
            "(wandb_always_use_train_step aus)",
            "context_tokens": tokens,
            "rank_micro_batches": micro,
            "technical_filler_slots": f"{fillers} / {micro}",
            "chains_without_targets": f"{len(untargeted)} / {chains}",
            "context_tokens_of_chains_without_targets": sum(untargeted),
            "fill": tokens / (MICRO_BATCH_TOKENS * micro) if micro else None,
            "fill_per_rank": {
                rank: n / (MICRO_BATCH_TOKENS * m) if m else None for rank, (n, m) in sorted(ranks.items())
            },
            "fill_per_rank_and_update": ka.dist([row["fill"] for row in table if row["fill"] is not None]),
            "fill_per_micro_batch": ka.dist(
                [n / MICRO_BATCH_TOKENS for row in per.values() for n in row["lengths"]] + [0.0] * fillers
            ),
            "chains_per_rank_and_update": ka.dist([row["chains"] for row in table]),
            "rank_updates_with_one_chain": f"{sum(row['chains'] == 1 for row in table)} / {len(table)}",
            # the bound needs every chain within the cap
            "micro_batches_saved_by_repacking_at_most": (
                "unbestimmt (Zeilen über der Kappe)" if over else f"{saved} / {micro}"
            ),
            "actor_train_rank_seconds_of_these_updates": known["rank_seconds"] if whole else None,
            "actor_train_rank_seconds_in_window": known["rank_seconds_in_window"] if whole else None,
            "actor_train_known_part": known,
            "per_rank_and_update": table,
        },
        "updates_counted": f"{len(single)} / {sum(lo <= t < hi for t in updates.values())}",
        "rollouts_counted": f"{len(single)} / {len(counted)}",
        "rollouts_open": sorted(set(counted) - single),
        "micro_batches_over_cap": f"{over} / {micro}",
        "updates_with_unequal_rows_across_ranks": unequal,
    }


def pack_kpis(packs, calls, dropped, lo, hi):
    """The adapter's prefix check per attempt (one 'opd_attempt_pack' line, before any filtering): the checked
    transitions are the neighbor calls (i, i + 1) with complete native IDs on both sides (AP-4 review R1), n - 1 only
    for n consecutively observed calls; each mismatch starts a new chain at the actual prompt.
    Coverage, for the attempts packed in the window that the population rule admits ('trained'; the others never
    reach the teacher, a line without the field is counted apart) and no teacher rejection dropped (not the calls
    ending in the window of the horizon histogram): of their native calls ('calls', those without generated IDs
    included) the (sample_index, call_index) pairs with an 'opd_teacher_call' line anywhere in the log; a line without
    call_index pairs with no call and marks its attempt as unpaired; a paired line covers both members."""
    scored, unpaired = {}, set()
    for c in calls:
        if members(c) is None:
            unpaired.add(c["sample_index"])
        else:
            scored.setdefault(c["sample_index"], set()).update(members(c))
    out = {}
    for pack in (p for p in packs if lo <= p["t"] < hi):
        row = out.setdefault(
            pack.get("family") or "?",
            {
                "attempts": 0,
                "attempts_with_split": 0,
                "mismatches": 0,
                "transitions": 0,
                "extra_prefix_tokens": 0,
                "scored_calls": 0,
                "native_calls": 0,
                "kept_attempts_with_unpaired_call_lines": 0,
                "attempts_admission_unknown": 0,
            },
        )
        row["attempts"] += 1
        row["attempts_with_split"] += pack["chains"] > 1
        row["mismatches"] += pack["mismatches"]
        row["transitions"] += pack["transitions"]
        row["extra_prefix_tokens"] += pack["extra_prefix_tokens"]
        row["attempts_admission_unknown"] += "trained" not in pack
        if pack["sample_index"] not in dropped and pack.get("trained") is True:
            row["scored_calls"] += len(scored.get(pack["sample_index"], ()))
            row["native_calls"] += pack["calls"]
            row["kept_attempts_with_unpaired_call_lines"] += pack["sample_index"] in unpaired
    for row in out.values():
        row["mismatch_rate"] = f"{row['mismatches']} / {row['transitions']}" + (
            "" if row["transitions"] else " (unbestimmt)"
        )
        row["scored_native_calls_of_kept_attempts_packed_in_window"] = (
            f"{row.pop('scored_calls')} / {row.pop('native_calls')}"
        )
    return out or "NICHT ERFASST (keine opd_attempt_pack-Zeile im Fenster)"


def end_state_kpis(packs, dropped, attempts, processes, complete, lo, hi):
    """AP-4 population per family and end state (Orchestrator 23:11, Planner 23:18), one unit per source attempt packed
    (terminal) in the window: attempts and the student IDs generated in their saved calls, split by admission (the
    population rule's 'trained' and no teacher 4xx up to the end of the data); a line without these AP-4 fields (older
    schema) is counted apart, never as admitted or as 0 tokens. A sent call without saved IDs (a student 400, or a
    call still running at the abort) is no proven zero: such attempts are counted, their tokens are a lower bound.
    Actual training participation (PLAN.md, Trainingspopulation) comes apart from the consumer rows: rows in a rollout
    with complete rows prove trained targets or a 0, without them it stays open. The timeout share over the terminal
    attempts with a known end state, not admitted ones included, is a load signal (a configuration that times out
    more looks faster than it is); attempts still open at the window end come from the lifecycle, unknown without any
    lifecycle record and only preliminary once the rollout manager dropped observer lines (a lost start or end shifts
    the count). Several --log files must be disjoint sources: an identical line in two files counts twice."""
    fields = {"end_state", "trained", "generated_tokens", "observed"}
    window = [p for p in packs if lo <= p["t"] < hi]
    current = [p for p in window if fields <= p.keys()]
    lost = sum(p["dropped"] for p in processes if p["role"] == "rollout_manager")
    open_ = sum(a["start"] < hi and (a["censored"] or a["end"] >= hi) for a in attempts) if attempts else None
    out = {
        "attempts_open_at_window_end": (
            f"{open_} (vorläufig: Rollout-Manager verwarf {lost} Observer-Zeilen)" if lost and attempts else open_
        ),
        "attempts_without_end_state_fields": len(window) - len(current),
    }
    if not any(fields <= p.keys() for p in packs):
        return {
            "by_family": "NICHT ERFASST (keine opd_attempt_pack-Zeile mit allen AP-4-Feldern)",
            **out,
        }
    targets = {}
    for e in (e for p in processes for e in p["train_tokens"] if e["rollout_id"] in complete):
        targets[e["sample_index"]] = targets.get(e["sample_index"], 0) + sum(b - a for a, b in e["targets"])
    families = {}
    for pack in current:
        row = families.setdefault(
            pack.get("family") or "?", {"attempts": 0, "generated_tokens": 0, "by_end_state": {}}
        )
        kind = "admitted" if pack["trained"] and pack["sample_index"] not in dropped else "not_admitted"
        counts = row["by_end_state"].setdefault(
            pack.get("end_state") or "?",
            {
                k: dict.fromkeys(
                    (
                        "attempts",
                        "generated_tokens",
                        "with_unsaved_calls",
                        "with_trained_targets",
                        "trained_targets",
                        "with_zero_targets",
                        "participation_open",
                    ),
                    0,
                )
                for k in ("admitted", "not_admitted")
            },
        )[kind]
        for c in (row, counts):
            c["attempts"] += 1
            c["generated_tokens"] += pack["generated_tokens"]
        counts["with_unsaved_calls"] += pack["calls"] > pack["observed"]
        trained = targets.get(pack["sample_index"])
        counts[
            "participation_open" if trained is None else "with_trained_targets" if trained else "with_zero_targets"
        ] += 1
        counts["trained_targets"] += trained or 0
    for row in families.values():
        row["by_end_state"] = states = dict(sorted(row["by_end_state"].items()))
        kinds = [v[k] for v in states.values() for k in ("admitted", "not_admitted")]
        for state in states.values():
            state["share_of_generated_tokens"] = (
                (state["admitted"]["generated_tokens"] + state["not_admitted"]["generated_tokens"])
                / row["generated_tokens"]
                if row["generated_tokens"]
                else None
            )
        rejected = [v["not_admitted"] for v in states.values()]
        row["not_admitted_attempts"] = f"{sum(r['attempts'] for r in rejected)} / {row['attempts']}"
        row["not_admitted_generated_tokens"] = (
            f"{sum(r['generated_tokens'] for r in rejected)} / {row['generated_tokens']}"
        )
        row["attempts_with_trained_targets"] = f"{sum(k['with_trained_targets'] for k in kinds)} / {row['attempts']}"
        row["participation_open"] = sum(k["participation_open"] for k in kinds)
    known = [p for p in current if p["end_state"] is not None]
    return {
        "by_family": families,
        "timeout_attempts": f"{sum(p['end_state'] == 'timeout' for p in known)} / {len(known)}"
        + ("" if known else " (unbestimmt)"),
        "end_state_known": f"{len(known)} / {len(window)}",
        "attempts_with_unsaved_calls": sum(p["calls"] > p["observed"] for p in current),
        **out,
    }


def rejection_kpis(calls, rejections, settled, lo, hi):
    """Teacher 4xx per family ('opd_teacher_rejection', one line per rejected request): it drops its whole attempt,
    whose earlier scored calls stay teacher load. The dropped set comes from all lines up to the end of the data, as
    a rejection may follow scored calls across a cycle edge. An attempt with a line in the window is settled once its
    last line lies within a closed rollout phase (before 'settled'); later ones may still be rejected and stay
    provisional, so dropped / settled attempts count the same attempts. Attempts and delivered positions come from
    every answered HTTP request at its own end; only the count of native calls groups the chunks of one call."""
    if not calls and not rejections:
        return "NICHT ERFASST (keine opd_teacher_call- oder opd_teacher_rejection-Zeile)"
    dropped = {r["sample_index"] for r in rejections if r.get("source_rejected", True)}  # inkr2: a pair 4xx keeps its source
    natives = native_calls(calls)
    family, latest = {}, {}
    for line in [*calls, *rejections]:
        family.setdefault(line["sample_index"], line.get("family") or "?")
        latest[line["sample_index"]] = max(latest.get(line["sample_index"], line["t_done"]), line["t_done"])
    out = {}
    for line in [*calls, *rejections]:
        if lo <= line["t_done"] < hi:
            out.setdefault(family[line["sample_index"]], {"attempts": set()})["attempts"].add(line["sample_index"])
    for f, row in out.items():
        attempts = row.pop("attempts")
        settled_attempts = {s for s in attempts if latest[s] <= settled}
        here = [r for r in rejections if lo <= r["t_done"] < hi and family[r["sample_index"]] == f]
        own = [c for c in natives if lo <= c["t_done"] < hi and family[c["sample_index"]] == f]
        answers = [c for c in calls if lo <= c["t_done"] < hi and family[c["sample_index"]] == f]
        row["dropped_of_settled_attempts"] = f"{len(settled_attempts & dropped)} / {len(settled_attempts)}"
        row["provisional_attempts"] = len(attempts - settled_attempts)
        row["rejections_by_status"] = {
            s: sum(r["status"] == s for r in here) for s in sorted({r["status"] for r in here})
        }
        row["rejection_reasons"] = {
            s: sum(r["reason"] == s for r in here) for s in sorted({r["reason"] for r in here})
        }
        row["rejected_request_seconds"] = sum(r["t_done"] - r["t_send"] for r in here)
        row["rejected_response_bytes"] = sum(r["response_bytes"] for r in here)
        # inkr2 (Coder 16:46): a pair 4xx and its single controls are teacher load, only a single 4xx drops the source
        row["rejections_without_source_drop"] = sum(not r.get("source_rejected", True) for r in here)
        row["rejected_control_requests"] = sum(bool(r.get("control")) for r in here)
        row["scored_calls_of_dropped_attempts"] = f"{sum(c['sample_index'] in dropped for c in own)} / {len(own)}"
        row["scored_positions_of_dropped_attempts"] = (
            f"{sum(work(c) for c in answers if c['sample_index'] in dropped)} / "
            f"{sum(work(c) for c in answers)}"
        )
        row["pair_gap_positions_of_dropped_attempts"] = (
            f"{sum(c.get('cut_positions', 0) for c in answers if c['sample_index'] in dropped)} / "
            f"{sum(c.get('cut_positions', 0) for c in answers)}"
        )
    return out


def horizon_kpis(processes, calls, rejections, packs, requests, done, complete, lossy, segment, lo, hi, ka):
    """Observed horizons per family: real calls by the segment count of their active prefix, trained target tokens
    by prediction segment (target p sees p tokens, its predictor is p - 1, segment (p - 1) // S; p absolute in the
    trained chain, prompt and tool results included), dated at their rollout's update completion, and the full chain
    lengths. Several chains of one attempt (a broken prefix) are counted, never added up into one length. The family
    map keeps every teacher line; scored calls leave out attempts a teacher rejection dropped. A source discarded
    before the teacher has no teacher line and is named by its pack line (REVIEW-21); the exactness check for
    rejected attempts still needs a teacher line. 'lossy' (dropped trainer lines or no metrics rank) makes the
    primary count and the dating of rollouts by their last step unknown."""
    family = {c["sample_index"]: c["family"] for c in [*calls, *rejections] if c.get("family")}
    named = {**{p["sample_index"]: p["family"] for p in packs if p.get("family")}, **family}
    dropped = {r["sample_index"] for r in rejections if r.get("source_rejected", True)}  # inkr2: a pair 4xx keeps its source
    out = {"S": segment}

    def segments(tokens):
        return max(1, -(-tokens // segment))

    by_family = {}
    natives = [c for c in native_calls(calls) if c["sample_index"] not in dropped]
    open_prefix = {}
    for c in natives:
        p, bounds = c.get("prefix_tokens"), c.get("prefix_bounds")
        if p is None and bounds and segments(bounds[0]) == segments(bounds[1]):
            p = bounds[0]  # REVIEW-52: both bounds of the open member prefix lie in one segment class
        if lo <= c["t_done"] < hi and p is None and c.get("prefix_open"):
            open_prefix[c.get("family") or "?"] = open_prefix.get(c.get("family") or "?", 0) + 1
        if lo <= c["t_done"] < hi and p is not None:
            counts = by_family.setdefault(c.get("family") or "?", {})
            counts[segments(p)] = counts.get(segments(p), 0) + 1
    if open_prefix:  # REVIEW-51: second pair members, their prefix is not in the line
        out["scored_calls_prefix_open"] = open_prefix
    out["scored_calls_by_prefix_segments"] = by_family or (
        "NICHT ERFASST (opd_teacher_call ohne prefix_tokens)"
        if any(lo <= c["t_done"] < hi for c in natives)
        else "kein nativer Call endet im Fenster"
    )
    for name, rows in requests.items():
        counts = {}
        for r in rows:
            if lo <= r["arrive"] < hi and r["prompt_tokens"] is not None:
                counts[segments(r["prompt_tokens"])] = counts.get(segments(r["prompt_tokens"]), 0) + 1
        out[f"server_requests_by_prompt_segments {name}"] = dict(sorted(counts.items()))
    trained = {}
    observed = [e for p in processes for e in p["train_tokens"] if lo <= done.get(e["rollout_id"], hi) < hi]
    # only rollouts with complete consumer rows; the others are listed, never counted partly
    consumed = [e for e in observed if e["rollout_id"] in complete]
    # a DP filler row (sample_index -1) belongs to no attempt and has no targets
    for event in (e for e in consumed if e["sample_index"] != -1):
        counts = trained.setdefault(named.get(event["sample_index"], "?"), {})
        for start, stop in event["targets"]:
            for k in range((start - 1) // segment, (stop - 2) // segment + 1):
                n = min(stop, (k + 1) * segment + 1) - max(start, k * segment + 1)
                counts[k] = counts.get(k, 0) + n
    out["trained_target_tokens_by_prediction_segment"] = {
        f: dict(sorted(c.items())) for f, c in sorted(trained.items())
    } or "NICHT ERFASST (kein vollständiger Rollout mit Update-Abschluss im Fenster)"

    # a dropped attempt trains with an all-zero mask: its trained targets should be 0, counted apart and never
    # subtracted. Every observed row of a dropped attempt is a sure lower bound; the exact value is unknown when the
    # primary count is, or once a consumed row with targets has no teacher line to join its sample_index to.
    def dropped_targets(rows):
        return {
            f: sum(
                b - a
                for e in rows
                if e["sample_index"] in dropped and family.get(e["sample_index"], "?") == f
                for a, b in e["targets"]
            )
            for f in sorted({family.get(s, "?") for s in dropped})
        }

    # the rollouts with their last update in the window but no complete consumer rows, as in throughput
    missing = sorted(r for r, t in done.items() if lo <= t < hi and r not in complete)
    exact = not lossy and not missing
    out["trained_target_tokens_of_dropped_attempts"] = (
        None
        if dropped and (not exact or any(e["targets"] and e["sample_index"] not in family for e in consumed))
        else dropped_targets(consumed)
    )
    # a lost step line may date a rollout before its real last update: no window bound then, only the whole data's
    out["trained_target_tokens_of_dropped_attempts_at_least"] = None if lossy else dropped_targets(observed)
    out["trained_target_tokens_of_dropped_attempts_whole_data_at_least"] = dropped_targets(
        [e for p in processes for e in p["train_tokens"]]
    )
    out["rollouts_left_out_incomplete"] = missing
    # p > S is prediction segment 1 or later
    out["trained_targets_beyond_S_share"] = {
        f: sum(n for k, n in c.items() if k >= 1) / sum(c.values())
        for f, c in sorted(trained.items())
        if sum(c.values())
    } or "NICHT ERFASST"
    samples = [s for p in processes for s in p["sample"] if not s["evaluation"] and lo <= s["ts"] < hi]
    kept = [s for s in samples if not s["remove_sample"]]
    provided, chains = {}, {}
    for s in kept:
        provided[s["rollout_id"]] = provided.get(s["rollout_id"], 0) + s["target_tokens"]
        attempts = chains.setdefault(named.get(s["sample_index"], "?"), {})
        attempts.setdefault(s["sample_index"], []).append(s["tokens"])
    out.update(
        {
            "samples_provided": len(samples),
            "samples_removed": len(samples) - len(kept),
            "provided_target_tokens_per_rollout": dict(sorted(provided.items())),
            "chains_by_family": {
                f: {
                    "chains": len(tokens),
                    "chain_tokens": {**ka.dist(tokens), "max": max(tokens)},
                    "over_S": sum(t > segment for t in tokens),
                    "chains_per_attempt": ka.dist([len(v) for v in attempts.values()]),
                }
                for f, attempts in sorted(chains.items())
                for tokens in [[t for v in attempts.values() for t in v]]
            },
            # Every call re-sends its prefix: server work, no attempt length, never compared with S.
            "teacher_prompt_tokens_summed_over_calls_per_sample": ka.dist(
                [s["prompt_tokens_over_calls"] for s in kept if s["prompt_tokens_over_calls"]]
            ),
        }
    )
    return out


def server_kpis(kpi, names, client, lo, hi, ka):
    out = {}
    for row in ka.jsonl(kpi / "servers.jsonl"):
        arm, directory = f"port{row['port']}", kpi / f"server-{row['port']}" / "server"
        ranks = int(row["flags"].get("dp-size") or 1)
        server = ka.server_kpis(directory, arm, lo, hi, ranks, eval_mode=True)
        scrapes = [r for r in ka.jsonl(directory / "metrics.jsonl.gz") if lo <= r.get("unix", 0) <= hi]
        errors = {}
        for r in scrapes:
            if "error" in r:
                errors[r["error"]] = errors.get(r["error"], 0) + 1
        # tokens the radix cache really evicted (base_prefix_cache); misses and retracts alone prove no eviction. The
        # series' labels bind at the first eviction, so a successful scrape without it is a measured zero.
        evicted = [
            sum(v for _, v in metrics.get("sglang:evicted_tokens_total", []))
            for metrics in (ka.prom(r["text"]) for r in scrapes if "text" in r)
        ]
        value = {
            "role": names[row["port"]],
            "flags": row["flags"],
            "evicted_tokens_in_window": (
                evicted[-1] - evicted[0] if len(evicted) >= 2 and evicted[-1] >= evicted[0] else None
            ),
            "scrapes_ok": f"{sum('text' in r for r in scrapes)} / {len(scrapes)}",
            "scrape_errors": errors,
            "server": server,
            "process_cpu": ka.process_cpu(directory, arm, lo, hi, stride=5),
            "pyspy": ka.pyspy(directory, arm),
            "scheduler_log_prefill": ka.eval_prefill(Path(row["log"]), lo, hi),
        }
        if row["port"] in client:
            value["client"] = client[row["port"]]
        value["bottleneck_summary"] = ka.bottlenecks(value, eval_mode=True)
        for rank, metrics in server.get("per_dp_rank", {}).items():
            if (metrics.get("mamba_usage", {}).get("p95") or 0) > 0.8:
                value["bottleneck_summary"].append(f"DP{rank}: Mamba-p95 {metrics['mamba_usage']['p95']:.2f} > 0,8")
        out[arm] = value
    return out


def request_rows(kpi, ka):
    """SGLang request-metrics records under <kpi>/request_metrics/<arm>/<engine>/, keyed by that relative directory
    (plus the record's engine field where the directory does not name it). Stage definitions as in rollout-pipeline
    kpi_analyze.request_path, which reads another layout."""
    out = {}
    for path in sorted((kpi / "request_metrics").glob("**/*.log")):
        arm = str(path.parent.relative_to(kpi / "request_metrics"))
        for rec in ka.jsonl(path):
            arrive = rec.get("request_received_ts")
            if arrive is None:
                continue
            fwd, queue, disp = (
                rec.get("forward_entry_time"),
                rec.get("queue_time"),
                rec.get("api_server_dispatch_finish_ts"),
            )
            first = arrive + rec["first_token_latency"] if rec.get("first_token_latency") else None
            finished, sent = rec.get("request_finished_ts"), rec.get("response_sent_to_client_ts")
            engine = rec.get("engine")
            name = f"{arm}/{engine}" if engine and arm.rsplit("/", 1)[-1] != engine else arm
            out.setdefault(name, []).append(
                {
                    "id": rec.get("id"),
                    "arrive": arrive,
                    "sent": sent,
                    "prompt_tokens": rec.get("prompt_tokens"),
                    "cached_tokens": rec.get("cached_tokens"),
                    "completion_tokens": rec.get("completion_tokens"),
                    # SGLang's own per-request MTP counters and the weight version the request finished on
                    "weight_version": rec.get("weight_version"),
                    "spec_verify_ct": rec.get("spec_verify_ct"),
                    "spec_num_correct_drafts": rec.get("spec_num_correct_drafts"),
                    "spec_num_proposed_drafts": rec.get("spec_num_proposed_drafts"),
                    "tokenize_dispatch": disp - arrive if disp else None,
                    "to_scheduler_queue": (fwd - queue) - disp if fwd and queue is not None and disp else None,
                    "scheduler_queue": queue,
                    "prefill": (
                        rec["prefill_finished_time"] - fwd if fwd and rec.get("prefill_finished_time") else None
                    ),
                    "arrival_to_first_token": first - arrive if first else None,
                    "decode": finished - first if first and finished else None,
                    "send_response": sent - finished if sent and finished else None,
                    "server_total": sent - arrive if sent else None,
                }
            )
    return out


def request_path(rows, lo, hi, ka):
    # whether the engine runs MTP at all is a property of the whole export, not of the window
    speculative = any(r["spec_verify_ct"] or r["spec_num_proposed_drafts"] for r in rows)
    rows = [r for r in rows if lo <= r["arrive"] < hi]
    stages = (
        "tokenize_dispatch",
        "to_scheduler_queue",
        "scheduler_queue",
        "prefill",
        "arrival_to_first_token",
        "decode",
        "send_response",
        "server_total",
    )
    # MTP acceptance per weight version (Orchestrator 02:23: OPD leaves the MTP head untrained), summed as SGLang
    # defines it per request: length = completion tokens / verify passes, rate = correct / proposed drafts. A request
    # counts under the version it finished on; a version without verify passes or with a missing counter is unknown,
    # and the rate takes every request with proposed drafts, a partial export's too
    mtp = {}
    if speculative:
        for r in sorted(rows, key=lambda r: r["arrive"]):
            mtp.setdefault(r["weight_version"] or "?", []).append(r)
    return {
        "requests": len(rows),
        "all": {k: ka.dist([r[k] for r in rows]) for k in stages},
        "mtp_by_weight_version": {
            v: {
                "requests_with_verify": f"{len(spec)} / {len(group)}",
                "accept_length": (
                    sum(r["completion_tokens"] for r in spec) / sum(r["spec_verify_ct"] for r in spec)
                    if spec and all(r["completion_tokens"] is not None for r in spec)
                    else None
                ),
                "accept_rate": (
                    sum(r["spec_num_correct_drafts"] for r in drafts)
                    / sum(r["spec_num_proposed_drafts"] for r in drafts)
                    if drafts
                    and all(r["spec_num_correct_drafts"] is not None and r["spec_num_proposed_drafts"] for r in drafts)
                    else None
                ),
            }
            for v, group in mtp.items()
            for spec in [[r for r in group if r["spec_verify_ct"]]]
            for drafts in [[r for r in group if r["spec_verify_ct"] or r["spec_num_proposed_drafts"]]]
        },
    }


def step_metrics(processes, lo, hi):
    steps = {}
    for proc in processes:
        for row in proc["metrics"]:
            if row["step_key"] == "rollout/step" and row["step"] is not None and lo <= row["ts"] < hi:
                steps.setdefault(row["step"], {}).update(row["metrics"])
    return dict(sorted(steps.items()))


def bottlenecks(result):
    flags = []
    window = result["window_seconds"]
    split = result["trainer_rank0"]
    if split:
        share = {k: v / window for k, v in split.items()}
        flags.append("Trainer-Rang 0: " + ", ".join(f"{k} {v:.0%}" for k, v in share.items()) + " der Wanduhr")
        if share["Warten während Rollout"] >= 0.5:
            flags.append("ENGPASS ROLLOUT-SEITE: Trainer wartet mehr als die Hälfte der Zeit auf laufende Rollouts")
        elif share["Training: Datenübernahme"] + share["Training: Rechnen"] >= 0.5:
            flags.append("ENGPASS TRAINER: Vorwärts/Rückwärts und Datenübernahme dominieren")
        if share["Gewichtssync"] >= 0.15:
            flags.append(f"Gewichtssync kostet {share['Gewichtssync']:.0%} der Wanduhr (Engines stehen währenddessen)")
        if share["Warten sonst (unzugeordnet)"] >= 0.2:
            flags.append(
                f"Trainer wartet {share['Warten sonst (unzugeordnet)']:.0%} außerhalb jeder Rollout-Phase "
                "(Checkpoint, Eval, Offload): nicht dem Rollout zugeordnet"
            )
    micro = result["micro_batches"]
    if isinstance(micro, dict):
        raw = micro["raw_estimate"]
        known = raw["actor_train_known_part"]
        seconds = (
            f"{raw['actor_train_rank_seconds_of_these_updates']:.1f} Rang-Sekunden dieser Updates "
            f"({raw['actor_train_rank_seconds_in_window']:.1f} im Fenster)"
            if raw["actor_train_rank_seconds_of_these_updates"] is not None
            else f"unbekannt (bekannte Teilzeit {known['rank_seconds']:.1f} Rang-Sekunden, "
            f"{known['rank_seconds_in_window']:.1f} im Fenster, aus {known['rank_updates']} Rang-Updates)"
        )
        flags.append(
            f"Mikrobatch-Füllquote {micro['fill']}; Rohschätzung {fmt(raw['fill'], '.3f')} = {raw['context_tokens']} "
            f"Kontexttokens / (131072 × {raw['rank_micro_batches']} Rang-Mikrobatches, davon "
            f"{micro['technical_filler_slots']} Füllplätze; Ketten ohne Ziele {raw['chains_without_targets']}) über "
            f"{micro['updates_counted']} Updates im Fenster, actor_train {seconds}; Ketten je Rang und Update "
            f"Median {raw['chains_per_rank_and_update']['median']}, eine Kette {raw['rank_updates_with_one_chain']}; "
            f"durch Umpacken höchstens {raw['micro_batches_saved_by_repacking_at_most']} Rang-Mikrobatches "
            "einsparbar (Summe der Schranken je Rang und Update, locker, nur bei unveränderter Zuordnung der Ketten "
            "zu den DP-Rängen; rangübergreifendes Umpacken kann mehr sparen)"
        )
    else:
        flags.append(f"Mikrobatch-Füllquote {micro}")
    rollout = result["rollout"]
    if rollout.get("slot_seconds_share"):
        share = rollout["slot_seconds_share"]
        top = max(share, key=share.get)
        flags.append(
            "Versuchszeit: " + ", ".join(f"{k} {v:.0%}" for k, v in share.items()) + f" (größter Anteil: {top})"
        )
        if share["Warten auf Slot"] > 0.2:
            flags.append("Versuche warten vor dem Generierungs-Semaphor: Slots/Parallelität zu knapp")
    workers = result["worker_timing"]
    if workers.get("status") == "INSTRUMENTED":
        flags.append(
            "Worker-Phasen (Anteil gespannter Versuchszeit): "
            + (
                ", ".join(f"{k} {v:.0%}" for k, v in list(workers["share_of_spanned_seconds"].items())[:4])
                or "kein Worker-Zeitanteil im Fenster"
            )
        )
        flags.append(
            "Worker-Bestände (Mittel): "
            + ", ".join(f"{k} {v['mean']:.1f}" for k, v in workers["stocks"].items())
            + f", belegte Versuchsprozesse {workers['busy_attempt_processes']['mean']:.1f}; {workers['capacity']}"
        )
    horizon = result["horizon"]
    trained = horizon["trained_target_tokens_by_prediction_segment"]
    if isinstance(trained, dict):
        flags.append(
            f"Trainierte Ziel-Tokens je Vorhersagesegment (S={horizon['S']}): "
            + "; ".join(f"{f}: {c}" for f, c in trained.items())
        )
        for f, chain in horizon["chains_by_family"].items():
            if f not in trained:
                flags.append(f"Horizont {f}: trainierte Ziele unbekannt (kein train_tokens dieser Familie)")
            elif not any(k >= 1 for k in trained[f]):
                flags.append(
                    f"{'WARNSIGNAL ' if chain['over_S'] else ''}Horizont {f}: belegt 0 trainierte Ziele jenseits von S, "
                    f"Segmente ab 1 nicht abgedeckt ({chain['over_S']} / {chain['chains']} Ketten länger als S)"
                    + (
                        f"; gilt nur für vollständige Rollouts, ausgelassen {horizon['rollouts_left_out_incomplete']}"
                        if horizon["rollouts_left_out_incomplete"]
                        else ""
                    )
                )
    lost, least, whole = (
        horizon[f"trained_target_tokens_of_dropped_attempts{k}"] for k in ("", "_at_least", "_whole_data_at_least")
    )
    if any(whole.values()):
        window = (
            lost
            if lost is not None
            else "zeitlich nicht belegt (Schrittzeilen verworfen)" if least is None else f"mindestens {least}"
        )
        flags.append(
            f"WIDERSPRUCH zum 4xx-Vertrag (Soll 0): trainierte Ziel-Tokens verworfener Versuche in allen Daten "
            f"mindestens {whole}, im Fenster {window}"
        )
    elif lost is None:
        flags.append(
            "Trainierte Ziel-Tokens verworfener Versuche unbekannt (Trainerdaten unvollständig oder Trainerzeile ohne "
            "Lehrerzeile)"
        )
    packing = result["prefix_packing"]
    if isinstance(packing, dict):
        flags.append(
            "Präfixabweichungen je geprüftem Call-Übergang: "
            + "; ".join(
                f"{f}: {v['mismatch_rate']} ({v['attempts_with_split']} Versuche mit Split)"
                for f, v in packing.items()
            )
        )
    states = result["end_states"]
    families = states["by_family"]
    flags.append(
        f"Am Fensterende offene Versuche {states['attempts_open_at_window_end']}"
        + (
            f"; Timeout-Quote (Lastsignal) über alle terminalen Versuche mit bekanntem Endzustand "
            f"{states['timeout_attempts']} (Endzustand bekannt {states['end_state_known']}); "
            + "; ".join(
                f"{f}: nicht zugelassen {v['not_admitted_attempts']} Versuche, {v['not_admitted_generated_tokens']} "
                f"Schülertokens; mit trainierten Zielen belegt {v['attempts_with_trained_targets']} "
                f"({v['participation_open']} offen)"
                for f, v in families.items()
            )
            + (
                f" (Tokens aus gespeicherten Calls, Untergrenze bei {states['attempts_with_unsaved_calls']} Versuchen "
                "mit ungespeichertem Call)"
                if states["attempts_with_unsaved_calls"]
                else ""
            )
            if isinstance(families, dict)
            else f"; Endzustände {families}"
        )
    )
    rejected = result["teacher_rejections"]
    if isinstance(rejected, dict):
        flags.append(
            "Lehrerablehnungen, verworfene von abgeschlossenen Versuchen: "
            + "; ".join(
                f"{f}: {v['dropped_of_settled_attempts']} ({v['provisional_attempts']} vorläufig)"
                for f, v in rejected.items()
            )
        )
    tail = rollout.get("last_10pct_attempts_share_of_rollout_phase", {}).get("median")
    if tail and tail > 0.25:
        flags.append(f"NACHZÜGLER: die letzten 10 % der Versuche belegen im Median {tail:.0%} der Rollout-Phase")
    for group, value in result["gpus"].get("groups", {}).items():
        if value["idle_share"] > 0.3:
            worst = max(value["by_step_phase"].items(), key=lambda kv: kv[1]["idle_share"] * kv[1]["share_of_samples"])
            flags.append(
                f"{group}-GPUs {value['gpus']}: {value['idle_share']:.0%} Leerlauf, am meisten während {worst[0]} "
                f"({worst[1]['idle_share']:.0%} Leerlauf in dieser Phase)"
            )
    devices = result["devices"]
    if devices["shared_devices"] or devices["unassigned_visible_devices"] or devices["servers_without_device_list"]:
        flags.append(
            f"GPU-Zuordnung unvollständig: geteilt {devices['shared_devices']}, sichtbar ohne Rolle "
            f"{devices['unassigned_visible_devices']}, Server ohne Geräteliste {devices['servers_without_device_list']}"
        )
    teacher = result["teacher"]
    if teacher.get("status") == "INSTRUMENTED":
        flags.append(
            f"Lehrer: {teacher['calls_done_in_window']} Aufrufe, {teacher['megabytes_per_wall_second']:.1f} MB/s und "
            f"{teacher['positions_per_wall_second']:.0f} berechnete Zeilen/s Wanduhr (physisch, davon Paarlücken "
            f"{teacher['pair_gap_positions']} im Fenster), mindestens ein Aufruf offen in "
            f"{teacher['share_of_wall_time_with_open_call']:.0%} der Zeit"
        )
        sums, handoff = teacher["call_seconds_total"], result["rollout_to_trainer_handoff_seconds"]
        flags.append(
            f"Lehrerzeilen: {teacher['response_megabytes_total']:.0f} MB im Fenster; Aufrufsekunden Lehrer-Queue "
            f"{fmt(sums['server_queue'], '.0f')} und Lehrer-Prefill {fmt(sums['server_prefill'], '.0f')} (über "
            f"{teacher['joined_with_server_record']} Aufrufe) gegen Transport {fmt(sums['transport_serialization'], '.0f')} "
            f"und Parsen {sums['client_parse']:.0f}; Übergabe Rollout→Trainer Median {fmt(handoff['median'], '.1f')} s "
            f"über {handoff['n']} Zyklen"
        )
        reuse = teacher["prefix_reuse"]
        evicted = [v["evicted_tokens_in_window"] for v in result["servers"].values() if v["role"].startswith("lehrer")]
        if any(evicted):
            flags.append(
                f"LEHRER-VERDRÄNGUNG (Zähler): {evicted} Tokens verdrängt bei im Mittel "
                f"{teacher['calls_in_flight']['mean']:.1f} offenen Aufrufen, Präfix im Cache {fmt(reuse['hit_share'], '.0%')} "
                f"({reuse['basis']}): Lehrer-Breite senken oder Lehrer-GPUs erhöhen"
            )
        elif reuse["hit_share"] is not None and reuse["hit_share"] < 0.9:
            flags.append(
                f"Lehrer-Präfix nur zu {reuse['hit_share']:.0%} im Cache ohne gezählte Verdrängung ({reuse['basis']}): "
                "Präfixgleichheit der Folgeaufrufe prüfen"
            )
        trip, parse = teacher["round_trip_seconds"]["median"], teacher["client_parse_seconds"]["median"]
        rest = teacher["rest_serialization_transfer_seconds"]["median"]
        if trip and parse and parse > 0.3 * trip:
            flags.append(
                f"Lehrer-Antwort parsen dauert {parse:.2f} s gegen {trip:.2f} s Rundlauf (Client-Dekodierung)"
            )
        if trip and rest and rest > 0.3 * trip:
            flags.append(
                f"Lehrer: {rest:.2f} s von {trip:.2f} s Rundlauf liegen außerhalb des Servers "
                "(Serialisierung, Übertragung, Eventloops; keine reine Netzwerkzeit)"
            )
    for port, value in result["expected_servers"].items():
        if not value["found_by_sidecar"] or value["scrapes_ok"].startswith("0 "):
            flags.append(f"SERVER NICHT ABGEFRAGT: {value['name']} :{port} ({value})")
    for flag in result["student_feed"]:
        flags.append(f"Schüler gesamt: {flag}")
    for arm, value in result["servers"].items():
        flags += [f"{value['role']} {arm}: {flag}" for flag in value["bottleneck_summary"]]
    steps = list(result["steps"].values())
    third = max(1, len(steps) // 3)
    for key in QUALITY:
        early = [s[key] for s in steps[:third] if key in s]
        late = [s[key] for s in steps[-third:] if key in s]
        if early and late and len(steps) >= 3:
            a, b = sum(early) / len(early), sum(late) / len(late)
            if key.endswith("repetition_frac") and (b > 0.2 or b > a + 0.05):
                flags.append(
                    f"WARNSIGNAL Wiederholungen: Anteil {a:.1%} im ersten, {b:.1%} im letzten Drittel der Schritte"
                )
            if key.endswith("response_len/mean") and b > 1.3 * a:
                flags.append(f"WARNSIGNAL Länge: mittlere Antwortlänge {a:.0f} → {b:.0f} Tokens")
            if key.endswith("truncated_ratio") and b > 0.3:
                flags.append(f"Abschneidequote {b:.0%} im letzten Drittel (Budget, kein Durchsatzengpass)")
    flow = result["throughput"]
    if flow["rollouts_without_update"] or flow["rollouts_without_complete_train_tokens"]:
        flags.append(
            f"AP-6-ZÄHLER UNVOLLSTÄNDIG, Rate unbekannt: Rollouts mit Tokens ohne Update {flow['rollouts_without_update']}, "
            f"mit Update ohne vollständige train_tokens {flow['rollouts_without_complete_train_tokens']} "
            f"(bekannte Teilzählung {flow['known_partial_tokens_of_those']})"
        )
    if result["window_unix"][1] - result["last_observation_unix"] > 60:
        flags.append(
            f"Daten enden {result['window_unix'][1] - result['last_observation_unix']:.0f} s vor dem Fensterende"
        )
    if result["observer_lines_dropped"]:
        flags.append(
            f"Observer hat {result['observer_lines_dropped']} Zeilen verworfen (Schreibfehler oder Puffer voll)"
        )
    missing = [
        name
        for name, value in (
            ("Observer-Phasen", result["trainer_rank0"]),
            ("GPU-Proben", result["gpus"].get("groups")),
            ("Versuchs-Lebenszyklen", rollout.get("status") == "INSTRUMENTED"),
            ("Worker-timing.jsonl", workers.get("status") == "INSTRUMENTED"),
            ("trainierte Ziel-Tokens", isinstance(trained, dict)),
            ("Lehrer-Anfragen", teacher.get("status") == "INSTRUMENTED"),
            ("SGLang-Server", result["servers"]),
            ("Anfragepfad (Request-Metriken)", result["request_path"]),
        )
        if not value
    ]
    if missing:
        flags.append("NICHT ERFASST (kein Nullwert): " + ", ".join(missing))
    return flags


def fmt(value, spec=".3g"):
    return "" if value is None else format(value, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kpi", type=Path, required=True)
    parser.add_argument("--rollout-pipeline", type=Path, required=True)
    parser.add_argument("--window", type=float, nargs=2)
    parser.add_argument("--log", action="append", default=[])
    parser.add_argument("--timing", action="append", default=[], help="glob of the attempt timing.jsonl files")
    parser.add_argument("--segment-length", type=int, default=16384)
    args = parser.parse_args()
    sys.path.insert(0, str(args.rollout_pipeline / "tools/compaction_run"))
    import kpi_analyze as ka

    processes = load_observer(args.kpi, ka)
    gpu_rows = gpu_samples(args.kpi)
    servers = list(ka.jsonl(args.kpi / "servers.jsonl"))
    calls = log_records(args.log, "opd_teacher_call")
    packs = log_records(args.log, "opd_attempt_pack")
    rejections = log_records(args.log, "opd_teacher_rejection")
    requests = request_rows(args.kpi, ka)
    timings = timing_files(args.timing, ka)
    stamps = [t for p in processes for _, a, b in p["phases"] for t in (a, b) if t != float("inf")]
    stamps += [e["ts"] for p in processes for e in p["trajectory"] + p["sample"] + p["train_tokens"] + p["metrics"]]
    # Sidecar, servers and workers keep reporting while a long teacher, sandbox or training call leaves miles silent.
    stamps += [row[0] for row in gpu_rows or []] + [row["unix"] for row in servers if "unix" in row]
    stamps += [t for c in calls for t in (c["t_send"], c["t_parsed"])]
    stamps += [t for r in rejections for t in (r["t_send"], r["t_done"])] + [p["t"] for p in packs]
    stamps += [t for rows in requests.values() for r in rows for t in (r["arrive"], r["sent"]) if t]
    stamps += [e["t"] + offset for _, events, offset in timings for e in events if "t" in e]
    if not stamps and not args.window:
        raise SystemExit("no observer data and no --window")
    last = max(stamps) if stamps else args.window[1]
    finished = {}
    for proc in processes:
        finished[proc["file"]] = [(n, a, b) for n, a, b in proc["phases"] if b != float("inf")]
        proc["phases"] = [(n, a, last if b == float("inf") else b) for n, a, b in proc["phases"]]
    rollouts = sorted(
        (a, b) for p in processes if p["role"] == "rollout_manager" for n, a, b in p["phases"] if n == "rollout"
    )
    # the default half-open window keeps an event at the last observation
    lo, hi = args.window or ((rollouts[0][0] if rollouts else min(stamps)), math.nextafter(last, math.inf))
    if last <= lo and not args.window:
        status = {"status": "MESSDAUER FEHLT: erst ein Zeitpunkt beobachtet", "first_unix": lo, "last_unix": last}
        (args.kpi / "analysis.json").write_text(json.dumps(status) + "\n")
        (args.kpi / "summary.md").write_text(f"# OPD-KPIs · {args.kpi.parent.name}\n{status['status']}\n")
        print(status["status"])
        return
    if hi <= lo:
        raise SystemExit("empty --window")
    rollout_union = merged(rollouts)
    trainer0 = next((p for p in processes if p["role"] == "train" and p["rank"] == 0 and p["phases"]), None)
    pieces = {}
    for proc in processes:
        name = f"{proc['role']} rank {proc['rank']}" if proc["role"] == "train" else proc["role"]
        if proc["phases"] and name not in pieces:
            pieces[name] = exclusive(proc["phases"])
    train0 = pieces.get("train rank 0", {})
    sidecar = json.loads((args.kpi / "sidecar.json").read_text()) if (args.kpi / "sidecar.json").is_file() else {}
    visible = {int(g) for g in sidecar.get("cuda_visible_devices", "").split(",") if g.strip().isdigit()}
    topology_ports = {
        e["addr"].rsplit(":", 1)[-1].strip("/") for p in processes for t in p["topology"] for e in t["engines"]
    }
    names = {port: "Schüler-Engine (miles)" for port in topology_ports}
    # the runner's start list (role gpu port pid) names servers the sidecar might have missed
    started = args.kpi.parent / "servers.txt"
    for line in started.read_text().splitlines() if started.is_file() else []:
        if len(line.split()) == 4:
            names[line.split()[2]] = line.split()[0]
    for row in servers:
        # OPD_ENGINE names a server the runner started itself (lehrer, schueler<j>).
        names[row["port"]] = row.get("engine") or names.get(row["port"]) or f"Server :{row['port']}"
    devices = gpu_groups(processes, servers, names, visible)
    labels = sorted(
        (a, b, label)
        for role, phase, label in STEP_LABELS
        for p in processes
        if p["role"] == role and (role != "train" or p["rank"] == 0)
        for n, a, b in p["phases"]
        if n == phase
    )
    labels.sort(key=lambda r: (r[0], [label for _, _, label in STEP_LABELS].index(r[2])))
    attempts = attempts_of([e for p in processes if p["role"] == "rollout_manager" for e in p["trajectory"]], last)
    cycles_done = sorted(
        b for n, a, b in (finished[trainer0["file"]] if trainer0 else []) if n == "train" and lo <= b < hi
    )
    updates, done, rollout_tokens, partial_tokens, lossy = train_updates(processes)
    checked = {p["sample_index"]: p["mismatches"] for p in packs} if packs else None
    optimizer_steps = None if lossy else [t for t in updates.values() if lo <= t < hi]
    by_id = {r["id"]: r for rows in requests.values() for r in rows if r["id"]}
    workers = worker_timing(timings, args.timing, lo, hi, last, ka)
    teacher = teacher_kpis(calls, by_id, checked, lo, hi, ka)
    client = {}
    if teacher.get("status") == "INSTRUMENTED":
        teachers = [row for row in servers if row.get("engine", "").startswith("lehrer")]
        # Orchestrator 13:43: with several teachers a port counts only its own calls (request id -> engine directory of
        # the server record); calls without a server record stay unattributed instead of repeating the global count.
        # REVIEW-49: the started teachers (servers.txt and sidecar finds) decide whether there are several, so a
        # teacher the sidecar missed does not hand its calls to the other one
        started_teachers = {n for n in names.values() if n.startswith("lehrer")}
        engine_of = {r["id"]: name.rsplit("/", 1)[-1] for name, rows in requests.items() for r in rows if r["id"]}
        for row in teachers:
            own = [(c["t_send"], c["t_parsed"]) for c in calls if c["t_send"] < hi and c["t_parsed"] > lo
                   and (len(started_teachers) == 1 or engine_of.get(c.get("request_id")) == row["engine"])]
            client[row["port"]] = {"open_http_requests": sampled(own, lo, hi, ka)}
            if len(started_teachers) > 1:
                # REVIEW-49: a call without a request join belongs to no port, so the per-port stock is then a lower bound
                lost = sum(1 for c in calls if c["t_send"] < hi and c["t_parsed"] > lo and c.get("request_id") not in engine_of)
                client[row["port"]].update(calls_without_request_join=lost, open_http_requests_is_lower_bound=lost > 0)
    server_values = server_kpis(args.kpi, names, client, lo, hi, ka)
    expected = {}
    for port, name in names.items():
        value = server_values.get(f"port{port}", {})
        expected[port] = {
            "name": name,
            "found_by_sidecar": bool(value),
            "scrapes_ok": value.get("scrapes_ok", "0 / 0"),
            "scrape_errors": value.get("scrape_errors", {}),
        }
    # The workers' open model calls go to all student engines together: one feeding check over their ranks.
    student_feed = []
    if workers.get("status") == "INSTRUMENTED":
        ranks = {
            f"{arm}:{rank}": values
            for arm, value in server_values.items()
            if value["role"] != "lehrer" and not value["role"].startswith("lehrer")
            for rank, values in value["server"].get("per_dp_rank", {}).items()
        }
        feed = {
            "server": {"per_dp_rank": ranks},
            "client": {"open_http_requests": workers["stocks"]["offene HTTP-Anfragen"]},
        }
        student_feed = [f for f in ka.bottlenecks(feed, eval_mode=True) if f.startswith("Zufuhr")]
    cycle_starts = [a for a, _ in rollouts]
    train_starts = sorted(a for n, a, _ in (trainer0["phases"] if trainer0 else []) if n == "train")
    memory_rows = list(ka.jsonl(args.kpi / "memory.jsonl")) if (args.kpi / "memory.jsonl").is_file() else []
    manager = pieces.get("rollout_manager", {})
    object_bytes = [
        (row["ts"], v)
        for p in processes
        if p["role"] == "rollout_manager"
        for row in p["metrics"]
        for k, v in row["metrics"].items()
        if k.endswith("rollout/train_data_object_bytes")
    ]
    cycles = []
    for k, (a, b) in enumerate(rollouts):
        stop = cycle_starts[k + 1] if k + 1 < len(cycle_starts) else last
        following = cycle_starts[k + 1] if k + 1 < len(cycle_starts) else math.inf
        c0, c1 = max(lo, a), min(hi, stop)
        if c1 <= c0:
            continue
        flow = teacher_kpis(calls, by_id, checked, c0, c1, ka) if calls else {}
        memory = [r for r in memory_rows if c0 <= r["unix"] < c1]
        objects = [v for t, v in object_bytes if c0 <= t < c1]
        cycles.append(
            {
                "cycle": k,
                "start_unix": a,
                "open": k + 1 == len(cycle_starts),
                "seconds_in_window": c1 - c0,
                "rollout_phase_seconds": union(clipped([(a, b)], c0, c1)),
                "trainer_rank0": trainer_split(train0, rollout_union, c0, c1) if train0 else None,
                "teacher": {
                    key: flow.get(key)
                    for key in (
                        "calls_done_in_window",
                        "megabytes_per_wall_second",
                        "positions_per_wall_second",
                        "share_of_wall_time_with_open_call",
                    )
                }
                | {
                    key: flow.get(key, {}).get("median")
                    for key in ("server_prefill_seconds", "round_trip_seconds", "client_parse_seconds")
                }
                | {
                    key: flow.get(key)
                    for key in ("response_megabytes_total", "decoded_megabytes_total", "call_seconds_total")
                },
                # rollout timer end to the train start inside the same cycle (a running train phase included):
                # samples report, conversion, split, object-store put, driver call; synchronous cycles only
                "handoff_seconds": next((t - b for t in train_starts if b <= t < following), None),
                "train_data_pack_seconds": (
                    union(clipped(manager["train_data_pack"], c0, c1)) if "train_data_pack" in manager else None
                ),
                "train_data_put_seconds": (
                    union(clipped(manager["train_data_put"], c0, c1)) if "train_data_put" in manager else None
                ),
                # Ray's local metadata may know only some objects: an unknown size leaves the cell open
                "train_data_object_megabytes": None if not objects or None in objects else sum(objects) / 1e6,
                "host_mem_available_gib_min": min((r["mem_available_kib"] / 2**20 for r in memory), default=None),
                "own_step_gib_max": {
                    key: max((r["step_bytes"][key] / 2**30 for r in memory), default=None) for key in ("anon", "shmem")
                },
                "trained_target_tokens_at_update_completion": (
                    None
                    if lossy or any(r not in rollout_tokens for r, t in done.items() if c0 <= t < c1)
                    else sum(rollout_tokens[r] for r, t in done.items() if c0 <= t < c1)
                ),
            }
        )
    window_memory = [r for r in memory_rows if lo <= r["unix"] < hi]
    dropped = {r["sample_index"] for r in rejections if r.get("source_rejected", True)}  # inkr2: a pair 4xx keeps its source
    # teacher scoring of an attempt ends inside its rollout phase
    settled = max(
        (b for p in processes if p["role"] == "rollout_manager" for n, _, b in finished[p["file"]] if n == "rollout"),
        default=-math.inf,
    )
    result = {
        "window_unix": [lo, hi],
        "window_seconds": hi - lo,
        "last_observation_unix": last,
        "rollout_cycles_done": None if lossy else len(cycles_done),
        "rollout_cycles_per_hour": None if lossy else len(cycles_done) * 3600 / (hi - lo),
        "optimizer_steps": None if lossy else len(optimizer_steps),
        "throughput": throughput(updates, done, rollout_tokens, partial_tokens, lossy, len(visible), lo, hi, ka),
        "micro_batches": micro_batch_kpis(processes, finished, updates, done, rollout_tokens, lossy, lo, hi, ka),
        "native_outcomes": native_outcomes(timings, lo, hi, len(visible), args.kpi.parent / "native/done"),
        "memory": (
            {
                "samples": len(window_memory),
                "host_mem_available_gib_min": min(r["mem_available_kib"] for r in window_memory) / 2**20,
                "own_step_gib_max": {
                    key: max(r["step_bytes"][key] for r in window_memory) / 2**30 for key in ("anon", "shmem", "file")
                },
                "own_step_cgroup_peak_gib": max(r["step_peak_bytes"] for r in window_memory) / 2**30,
            }
            if window_memory
            else "NICHT ERFASST (keine memory.jsonl-Probe des Sidecars im Fenster)"
        ),
        "optimizer_steps_per_hour": None if lossy else len(optimizer_steps) * 3600 / (hi - lo),
        "cycle_seconds": ka.dist([b - a for a, b in zip(cycles_done, cycles_done[1:], strict=False)]),
        "trainer_rank0": trainer_split(train0, rollout_union, lo, hi) if train0 else {},
        "phases": {name: phase_seconds(p, lo, hi) for name, p in pieces.items()},
        "cycles": cycles,
        "rollout_to_trainer_handoff_seconds": ka.dist([c["handoff_seconds"] for c in cycles]),
        "rollout": rollout_kpis(attempts, [r for r in rollouts if lo <= r[1] <= hi], lo, hi, ka),
        "devices": devices,
        "gpus": gpu_kpis(gpu_rows, devices, labels, lo, hi),
        "teacher": teacher,
        "worker_timing": workers,
        "horizon": horizon_kpis(
            processes,
            calls,
            rejections,
            packs,
            requests,
            done,
            rollout_tokens,
            lossy,
            args.segment_length,
            lo,
            hi,
            ka,
        ),
        "prefix_packing": pack_kpis(packs, calls, dropped, lo, hi),
        "end_states": end_state_kpis(packs, dropped, attempts, processes, rollout_tokens, lo, hi),
        "teacher_rejections": rejection_kpis(calls, rejections, settled, lo, hi),
        "expected_servers": expected,
        "student_feed": student_feed,
        "servers": server_values,
        "request_path": {name: request_path(rows, lo, hi, ka) for name, rows in requests.items()},
        "steps": step_metrics(processes, lo, hi),
        "observer_lines_dropped": sum(p["dropped"] for p in processes),
    }
    result["bottleneck_summary"] = bottlenecks(result)
    lines = [
        f"# OPD-KPIs · {args.kpi.parent.name}",
        f"Fenster {datetime.fromtimestamp(lo):%F %T} bis {datetime.fromtimestamp(hi):%T} ({hi - lo:.0f} s). "
        + (
            "Abgeschlossene Rollout-Zyklen und Optimizer-Schritte unbekannt (Datei von Trainer-Rang 0 fehlt oder "
            "Trainerzeilen verworfen), "
            if lossy
            else f"Abgeschlossene Rollout-Zyklen {len(cycles_done)} ({result['rollout_cycles_per_hour']:.1f}/h), "
            f"Optimizer-Schritte {len(optimizer_steps)} ({result['optimizer_steps_per_hour']:.1f}/h), "
        )
        + f"Zyklusdauer Median {fmt(result['cycle_seconds']['median'], '.1f')} s.",
        "",
        "Gestartete Kontextlimits: "
        + (", ".join(f"{v['role']} {v['flags'].get('context-length', '?')}" for v in server_values.values()) or "?"),
        "",
        "## Durchsatz (AP-6-Zähler)",
        json.dumps(result["throughput"], ensure_ascii=False),
        "",
        "## Mikrobatch-Füllquote (AP-6)",
        json.dumps(result["micro_batches"], ensure_ascii=False),
        "",
        "## Native Abschlüsse je Familie",
        json.dumps(result["native_outcomes"], ensure_ascii=False),
        "",
        "## Engpass-Zusammenfassung",
    ]
    lines += [f"- {flag}" for flag in result["bottleneck_summary"]]
    lines += ["", "## Exklusive Phasenanteile je Prozess (Anteil der Wanduhr im Fenster)"]
    for name, phases in result["phases"].items():
        lines.append(
            f"- {name}: "
            + ", ".join(
                f"{k} {v / (hi - lo):.1%}"
                for k, v in sorted(phases.items(), key=lambda kv: -kv[1])
                if v > 0.005 * (hi - lo)
            )
        )
    lines += [
        "",
        "## Je Rollout-Zyklus (Sekunden im Fenster; Trainer-Rang 0 exklusiv)",
        "| Zyklus | Dauer | Rollout | Warten während Rollout | Datenübernahme Trainer | Rechnen Trainer "
        "| Gewichtssync | Warten sonst | Lehrer-Aufrufe | Lehrer offen | trainierte Ziel-Tokens (am Update-Abschluss) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cycles:
        split, t = c["trainer_rank0"] or {}, c["teacher"]
        lines.append(
            f"| {c['cycle']}{' (offen)' if c['open'] else ''} | {c['seconds_in_window']:.0f} | "
            f"{c['rollout_phase_seconds']:.0f} | "
            + " | ".join(
                fmt(split.get(k), ".0f")
                for k in (
                    "Warten während Rollout",
                    "Training: Datenübernahme",
                    "Training: Rechnen",
                    "Gewichtssync",
                    "Warten sonst (unzugeordnet)",
                )
            )
            + f" | {fmt(t['calls_done_in_window'], 'd')} | {fmt(t['share_of_wall_time_with_open_call'], '.0%')} | "
            f"{fmt(c['trained_target_tokens_at_update_completion'], 'd')} |"
        )
    lines += [
        "",
        "## Weg der Lehrerzeilen je Rollout-Zyklus (Aufrufsekunden summiert über parallele Aufrufe; Transport = "
        "Rundlauf minus Serverzeit, mit Serialisierung und Warteschlangen; Body-Empfang ab Header, kann Serverarbeit "
        "überlappen; Übergabe = Rollout-Ende bis Trainingsbeginn im selben Zyklus; leer = nicht vollständig gemessen)",
        "| Zyklus | HTTP MB | Lehrer-Queue s | Lehrer-Prefill s | Transport s | Body-Empfang s | Parsen und Prüfung s "
        "| dekodiert MB | Pack s | Put s | Objekt MB | Übergabe s | Datenübernahme Trainer s | Host frei min GiB "
        "| eigener Step anon max GiB | eigener Step shmem max GiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cycles:
        t, sums = c["teacher"], c["teacher"]["call_seconds_total"] or {}
        lines.append(
            f"| {c['cycle']}{' (offen)' if c['open'] else ''} | {fmt(t['response_megabytes_total'], '.0f')} | "
            + " | ".join(
                fmt(sums.get(k), ".1f")
                for k in ("server_queue", "server_prefill", "transport_serialization", "body_receive", "client_parse")
            )
            + f" | {fmt(t['decoded_megabytes_total'], '.0f')} | {fmt(c['train_data_pack_seconds'], '.1f')} | "
            f"{fmt(c['train_data_put_seconds'], '.1f')} | {fmt(c['train_data_object_megabytes'], '.0f')} | "
            f"{fmt(c['handoff_seconds'], '.1f')} | {fmt((c['trainer_rank0'] or {}).get('Training: Datenübernahme'), '.1f')} | "
            f"{fmt(c['host_mem_available_gib_min'], '.0f')} | {fmt(c['own_step_gib_max']['anon'], '.1f')} | "
            f"{fmt(c['own_step_gib_max']['shmem'], '.1f')} |"
        )
    lines += [
        "",
        f"## GPU-Gruppen (NVML, 1 s; {devices['visible_devices']} sichtbare Geräte; geteilt "
        f"{devices['shared_devices']}; ohne Rolle {devices['unassigned_visible_devices']})",
    ]
    for group, value in result["gpus"].get("groups", {}).items():
        lines.append(
            f"- {group} {value['gpus']} ({len(value['gpus'])} GPUs, ohne Proben {value['gpus_without_samples']}): "
            f"Auslastung {value['mean_util_pct']:.0f} %, Leerlauf {value['idle_share']:.0%}, beobachteter "
            f"Spitzenspeicher {value['observed_peak_memory_mib']} MiB; je Schrittphase "
            + ", ".join(
                f"{k}: {v['mean_util_pct']:.0f} % / Leerlauf {v['idle_share']:.0%}"
                for k, v in value["by_step_phase"].items()
            )
        )
    rollout = result["rollout"]
    lines += ["", "## Rollouts"]
    if rollout.get("status") == "INSTRUMENTED":
        lines += [
            f"Bestand (zeitgewichtet; {rollout['attempts_overlapping_window']} Versuche im Fenster, davon "
            f"{rollout['attempts_censored']} offen und bei der letzten Beobachtung zensiert): aktive Versuche "
            f"{rollout['active_attempts']['mean']:.2f} (max {rollout['active_attempts']['max']}), Generierungen in "
            f"Arbeit {rollout['generations_in_flight']['mean']:.2f}, Werkzeuge in Arbeit "
            f"{rollout['tools_in_flight']['mean']:.2f}.",
            f"Abschlüsse im Fenster: {rollout['attempts_ended_in_window']} Versuche {rollout['status_counts']}, Dauer "
            f"Median {fmt(rollout['ended_attempt_seconds']['median'], '.0f')} s / p90 "
            f"{fmt(rollout['ended_attempt_seconds']['p90'], '.0f')} s; Generierungen mit Tokenzahl "
            f"{rollout['generations_with_token_count']}, gezählte Tokens {rollout['generated_tokens_counted']} = "
            f"{rollout['generated_tokens_counted_per_wall_second']:.0f} Tok/s Wanduhr, "
            f"{fmt(rollout['decode_tokens_per_generation_second'], '.0f')} Tok/s je Generierungssekunde.",
        ]
    else:
        lines.append(f"Versuchs-Lebenszyklen: {rollout.get('status')}")
    lines += [
        "",
        f"## Worker aus timing.jsonl ({workers.get('attempt_files')} Versuche, Anteil gespannter Zeit)",
    ]
    lines += [
        f'- {k}: {v:.1%} ({workers["exclusive_seconds"][k]:.1f} s)'
        for k, v in workers.get("share_of_spanned_seconds", {}).items()
        if v > 0.005
    ] or [workers["status"]]
    if workers.get("status") == "INSTRUMENTED":
        lines += [
            f"- Bestand {k}: Mittel {v['mean']:.2f}, Median {v['median']}, max {v['max']}"
            for k, v in {**workers["stocks"], "belegte Versuchsprozesse": workers["busy_attempt_processes"]}.items()
        ] + [f"- Kapazität: {workers['capacity']}"]
    lines += ["", "## Lehrer-Anfragen", json.dumps(teacher, ensure_ascii=False)]
    lines += ["", f"## Horizont (S = {args.segment_length})", json.dumps(result["horizon"], ensure_ascii=False)]
    lines += ["", "## Präfixpackung je Familie", json.dumps(result["prefix_packing"], ensure_ascii=False)]
    lines += [
        "",
        "## Endzustände je Familie (Zulassung / belegte Trainingsbeteiligung)",
        json.dumps(result["end_states"], ensure_ascii=False),
    ]
    lines += ["", "## Lehrerablehnungen je Familie", json.dumps(result["teacher_rejections"], ensure_ascii=False)]
    lines += ["", "## Erwartete Server"]
    lines += [
        f"- {v['name']} :{port}: vom Sidecar gefunden {'ja' if v['found_by_sidecar'] else 'NEIN'}, Scrapes ok "
        f"{v['scrapes_ok']}, Fehler {v['scrape_errors']}"
        for port, v in expected.items()
    ] or ["keine"]
    for arm, value in server_values.items():
        server = value["server"]
        prefill = value["scheduler_log_prefill"]
        lines += [
            "",
            f"## {value['role']} {arm} ({', '.join(f'{k}={v}' for k, v in value['flags'].items() if k != 'model-path')})",
            f"Decode-Tok/s je DP-Rang {server.get('decode_tok_s_per_gpu')}, Prompt-Tok/s {server.get('prompt_tok_s')}, "
            f"Cache-Treffer (Zähler) {server.get('prefix_cache_hit_tokenweighted')}, verdrängte Tokens (Zähler) "
            f"{value['evicted_tokens_in_window']}, Cache aus Scheduler-Log "
            f"{prefill['cached_tokens']} / {prefill['new_tokens'] + prefill['cached_tokens']}.",
        ]
        for rank, ranked in server.get("per_dp_rank", {}).items():
            window = server.get("per_dp_rank_window", {}).get(rank, {})
            lines.append(
                f"DP{rank}: Decode {window.get('decode_tok_s')} Tok/s, Scheduler-Leerlauf {window.get('scheduler_idle_share')}, "
                f"Cache-Treffer {window.get('prefix_cache_hit')}, laufend {ranked.get('running', {}).get('median')}, "
                f"wartend {ranked.get('queue', {}).get('median')}, "
                f"KV p95 {ranked.get('kv_usage', {}).get('p95')}, Mamba p95 {ranked.get('mamba_usage', {}).get('p95')}, "
                f"MTP-Akzeptanz {ranked.get('mtp_accept_rate', {}).get('median')}, Retracts>0 {ranked.get('retracted', {}).get('frac_gt0')}."
            )
        lines += [
            f"- {r['name']} (PID {r['pid']}): Mittel {r['mean_cores']:.2f}, p95 {r['p95_cores']:.2f} CPU-Kerne"
            for r in value["process_cpu"].get("top", [])[:6]
        ]
    for name, path in result["request_path"].items():
        lines += ["", f'## Anfragepfad {name} (Median / p90 s, {path["requests"]} Anfragen)']
        lines += [f"- {k}: {v['median']} / {v['p90']}" for k, v in path["all"].items()]
        lines += [
            f"- MTP-Akzeptanz nach Endversion abgeschlossener Requests (Fenster nach Ankunft, live vorläufig), "
            f"Version {v}: Länge {fmt(m['accept_length'], '.2f') or 'unbestimmt'}, Rate "
            f"{fmt(m['accept_rate'], '.3f') or 'unbestimmt'} ({m['requests_with_verify']} Anfragen mit Verify)"
            for v, m in path["mtp_by_weight_version"].items()
        ]
    lines += [
        "",
        "## Je Rollout-Schritt (miles-Metriken im Fenster)",
        "| Schritt | Rollout s | Antwortlänge | Wiederholung | abgeschnitten | Tok/s/GPU Rollout | Train-Tok/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for step, metrics in result["steps"].items():
        cells = [
            metrics.get(k)
            for k in (
                "perf/rollout_time",
                "rollout/response_len/mean",
                "rollout/repetition_frac",
                "rollout/truncated_ratio",
                "perf/tokens_per_gpu_per_sec",
                "perf/actor_train_tok_per_s",
            )
        ]
        lines.append(f"| {step} | " + " | ".join(fmt(c) for c in cells) + " |")
    (args.kpi / "analysis.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str) + "\n")
    (args.kpi / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: len(result["bottleneck_summary"]) + 5]))


if __name__ == "__main__":
    main()
