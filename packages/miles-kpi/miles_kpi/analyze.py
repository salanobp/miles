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
        for kind in ("metrics", "trajectory", "topology", "sample", "train_tokens"):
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
            elif kind in ("metrics", "trajectory", "topology", "sample", "train_tokens"):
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
    """Exclusive trainer seconds: waiting while a rollout phase runs, waiting otherwise (checkpoint, eval, offload:
    not attributed), weight sync, and the rest (training compute, data intake, other timed trainer phases)."""
    out = {"Warten während Rollout": 0.0, "Warten sonst (unzugeordnet)": 0.0, "Gewichtssync": 0.0, "Training": 0.0}
    for name, parts in pieces.items():
        parts = clipped(parts, lo, hi)
        if name == "train_wait":
            during = sum(union(clipped(rollout, a, b)) for a, b in parts)
            out["Warten während Rollout"] += during
            out["Warten sonst (unzugeordnet)"] += union(parts) - during
        elif any(key in name for key in SYNC):
            out["Gewichtssync"] += union(parts)
        else:
            out["Training"] += union(parts)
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
        slot = a["slot"] if a["slot"] is not None else a["start"]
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
        "active_attempts": sampled([(a["slot"] or a["start"], a["end"]) for a in overlapping], lo, hi, ka),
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


def gpu_kpis(kpi, groups, labels, lo, hi):
    path = kpi / "gpu.csv"
    if not path.is_file():
        return {"status": "NOT_INSTRUMENTED"}
    starts = [t0 for t0, _, _ in labels]
    longest = max((t1 - t0 for t0, t1, _ in labels), default=0)
    per = {}
    for line in path.read_text().splitlines():
        try:
            stamp, index, util = (part.strip() for part in line.split(",")[:3])
            at = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
            util = int(util)
        except ValueError:
            continue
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
        per.setdefault(int(index), []).append((label, util))
    out = {}
    for group, gpus in {**groups["groups"], "nicht zugeordnet": groups["unassigned_visible_devices"]}.items():
        samples = [s for gpu in gpus for s in per.get(gpu, [])]
        if not samples:
            continue
        by_label = {}
        for label, util in samples:
            by_label.setdefault(label, []).append(util)
        out[group] = {
            "gpus": sorted(gpus),
            "gpus_without_samples": sorted(g for g in gpus if g not in per),
            "samples": len(samples),
            "idle_share": sum(u == 0 for _, u in samples) / len(samples),
            "mean_util_pct": sum(u for _, u in samples) / len(samples),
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


def teacher_calls(patterns):
    calls = []
    for path in sorted({p for pattern in patterns for p in glob.glob(pattern)}):
        with open(path, errors="replace") as stream:
            for line in stream:
                if "opd_teacher_call " in line:
                    try:
                        calls.append(json.loads(line.split("opd_teacher_call ", 1)[1]))
                    except ValueError:
                        continue
    return calls


def teacher_kpis(calls, by_id, lo, hi, ka):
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
    return {
        "status": "INSTRUMENTED",
        "calls_done_in_window": len(done),
        "megabytes_per_wall_second": sum(c["response_bytes"] for c in done) / 1e6 / (hi - lo),
        "positions_per_wall_second": sum(c["positions"] for c in done) / (hi - lo),
        "share_of_wall_time_with_open_call": union(clipped(overlapping, lo, hi)) / (hi - lo),
        "calls_in_flight": sampled(overlapping, lo, hi, ka),
        "positions": ka.dist([c["positions"] for c in done]),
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
    }


def worker_timing(patterns, lo, hi, last, ka):
    """Exclusive phase seconds and stocks (open model HTTP calls, verifiers, busy attempt processes) of the
    rollout-pipeline attempt processes, from their timing.jsonl. Spans of attempts without result.json are open
    until the last observation; those of a finished attempt without an end event are left out."""
    phases, spans, workers, files = {}, {name: [] for name in WORKER_SPANS}, [], 0
    for path in sorted({Path(p) for pattern in patterns for p in glob.glob(pattern, recursive=True)}):
        events = list(ka.jsonl(path))
        if not events or not {"unix_time", "monotonic"} <= set(events[0]):
            continue
        files += 1
        offset = events[0]["unix_time"] - events[0]["monotonic"]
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
        "share_of_spanned_seconds": {k: v / total for k, v in sorted(phases.items(), key=lambda kv: -kv[1])},
        "stocks": {label: sampled(spans[name], lo, hi, ka) for name, label in WORKER_SPANS.items()},
        "busy_attempt_processes": sampled(workers, lo, hi, ka),
        "capacity": "NICHT ERFASST: der Adapter meldet weder Worker- noch Verifier-Poolgröße",
    }


def horizon_kpis(processes, calls, requests, segment, lo, hi, ka):
    """Observed horizons per family: real calls by the segment count of their active prefix, trained target tokens
    by prediction segment (target p sees p tokens, its predictor is p - 1, segment (p - 1) // S), and tokens summed
    over the compaction windows of one attempt, which never form one chain."""
    family = {c["sample_index"]: c["family"] for c in calls if c.get("family")}
    out = {"S": segment}

    def segments(tokens):
        return max(1, -(-tokens // segment))

    by_family = {}
    for c in calls:
        if lo <= c["t_done"] < hi and c.get("prefix_tokens") is not None:
            counts = by_family.setdefault(c.get("family") or "?", {})
            counts[segments(c["prefix_tokens"])] = counts.get(segments(c["prefix_tokens"]), 0) + 1
    out["scored_calls_by_prefix_segments"] = by_family or "NICHT ERFASST (opd_teacher_call ohne prefix_tokens)"
    for name, rows in requests.items():
        counts = {}
        for r in rows:
            if lo <= r["arrive"] < hi and r["prompt_tokens"] is not None:
                counts[segments(r["prompt_tokens"])] = counts.get(segments(r["prompt_tokens"]), 0) + 1
        out[f"server_requests_by_prompt_segments {name}"] = dict(sorted(counts.items()))
    trained = {}
    for event in (e for p in processes for e in p["train_tokens"] if lo <= e["ts"] < hi):
        counts = trained.setdefault(family.get(event["sample_index"], "?"), {})
        for start, stop in event["targets"]:
            for k in range((start - 1) // segment, (stop - 2) // segment + 1):
                n = min(stop, (k + 1) * segment + 1) - max(start, k * segment + 1)
                counts[k] = counts.get(k, 0) + n
    out["trained_target_tokens_by_prediction_segment"] = {
        f: dict(sorted(c.items())) for f, c in sorted(trained.items())
    } or "NICHT ERFASST (kein train_tokens im Fenster)"
    samples = [s for p in processes for s in p["sample"] if not s["evaluation"] and lo <= s["ts"] < hi]
    kept = [s for s in samples if not s["remove_sample"]]
    provided, windows, summed = {}, {}, {}
    for s in kept:
        provided[s["rollout_id"]] = provided.get(s["rollout_id"], 0) + s["target_tokens"]
        windows.setdefault(s["sample_index"], []).append(s)
    for event in (e for p in processes for e in p["train_tokens"] if lo <= e["ts"] < hi):
        # every trainer row counts: one attempt index carries several windows and context-parallel slices
        summed[event["sample_index"]] = summed.get(event["sample_index"], 0) + sum(b - a for a, b in event["targets"])
    out.update(
        {
            "samples_provided": len(samples),
            "samples_removed": len(samples) - len(kept),
            "provided_target_tokens_per_rollout": dict(sorted(provided.items())),
            "chain_tokens_per_sample": {
                **ka.dist([s["tokens"] for s in kept]),
                "max": max((s["tokens"] for s in kept), default=None),
                "over_S": f"{sum(s['tokens'] > segment for s in kept)} / {len(kept)}",
            },
            "windows_per_attempt": ka.dist([len(v) for v in windows.values()]),
            "chain_tokens_summed_over_windows_per_attempt": ka.dist(
                [sum(s["tokens"] for s in v) for v in windows.values()]
            ),
            "trained_targets_summed_over_windows_per_attempt": ka.dist(list(summed.values())),
            # Every call re-sends its prefix, so this sum is no chain length and never compared with S.
            "prompt_tokens_summed_over_calls_per_sample": ka.dist(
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
        value = {
            "role": names[row["port"]],
            "flags": row["flags"],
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
                    "tokenize_dispatch": disp - arrive if disp else None,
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
    rows = [r for r in rows if lo <= r["arrive"] < hi]
    stages = (
        "tokenize_dispatch",
        "scheduler_queue",
        "prefill",
        "arrival_to_first_token",
        "decode",
        "send_response",
        "server_total",
    )
    return {"requests": len(rows), "all": {k: ka.dist([r[k] for r in rows]) for k in stages}}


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
        elif share["Training"] >= 0.5:
            flags.append("ENGPASS TRAINER: Vorwärts/Rückwärts und Datenübernahme dominieren")
        if share["Gewichtssync"] >= 0.15:
            flags.append(f"Gewichtssync kostet {share['Gewichtssync']:.0%} der Wanduhr (Engines stehen währenddessen)")
        if share["Warten sonst (unzugeordnet)"] >= 0.2:
            flags.append(
                f"Trainer wartet {share['Warten sonst (unzugeordnet)']:.0%} außerhalb jeder Rollout-Phase "
                "(Checkpoint, Eval, Offload): nicht dem Rollout zugeordnet"
            )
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
            + ", ".join(f"{k} {v:.0%}" for k, v in list(workers["share_of_spanned_seconds"].items())[:4])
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
        if all(set(c) <= {0} for c in trained.values()):
            flags.append(
                "Kein trainiertes Ziel mit mehr als S sichtbaren Tokens: unter W=S erwartbar, State-Übertrag über "
                "Segmente wird in diesem Lauf nicht trainiert"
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
            f"{teacher['positions_per_wall_second']:.0f} Zielpositionen/s Wanduhr, mindestens ein Aufruf offen in "
            f"{teacher['share_of_wall_time_with_open_call']:.0%} der Zeit"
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
    stamps = [t for p in processes for _, a, b in p["phases"] for t in (a, b) if t != float("inf")]
    stamps += [e["ts"] for p in processes for e in p["trajectory"] + p["sample"] + p["train_tokens"] + p["metrics"]]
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
    lo, hi = args.window or ((rollouts[0][0] if rollouts else min(stamps)), last)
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
    servers = list(ka.jsonl(args.kpi / "servers.jsonl"))
    topology_ports = {
        e["addr"].rsplit(":", 1)[-1].strip("/") for p in processes for t in p["topology"] for e in t["engines"]
    }
    names = {port: "Schüler-Engine (miles)" for port in topology_ports}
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
    optimizer_steps = {
        (row["step_key"], row["step"])
        for p in processes
        for row in p["metrics"]
        if row["step_key"].endswith("train/step") and row["step"] is not None and lo <= row["ts"] < hi
    }
    calls = teacher_calls(args.log)
    requests = request_rows(args.kpi, ka)
    by_id = {r["id"]: r for rows in requests.values() for r in rows if r["id"]}
    workers = worker_timing(args.timing, lo, hi, last, ka)
    teacher = teacher_kpis(calls, by_id, lo, hi, ka)
    client = {}
    if teacher.get("status") == "INSTRUMENTED":
        for row in servers:
            if row.get("engine", "").startswith("lehrer"):
                client[row["port"]] = {"open_http_requests": teacher["calls_in_flight"]}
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
    cycles = []
    for k, (a, b) in enumerate(rollouts):
        stop = cycle_starts[k + 1] if k + 1 < len(cycle_starts) else last
        c0, c1 = max(lo, a), min(hi, stop)
        if c1 <= c0:
            continue
        flow = teacher_kpis(calls, by_id, c0, c1, ka) if calls else {}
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
                },
                "trained_target_tokens": sum(
                    stop_ - start_
                    for p in processes
                    for e in p["train_tokens"]
                    if c0 <= e["ts"] < c1
                    for start_, stop_ in e["targets"]
                ),
            }
        )
    result = {
        "window_unix": [lo, hi],
        "window_seconds": hi - lo,
        "last_observation_unix": last,
        "rollout_cycles_done": len(cycles_done),
        "rollout_cycles_per_hour": len(cycles_done) * 3600 / (hi - lo),
        "optimizer_steps": len(optimizer_steps),
        "optimizer_steps_per_hour": len(optimizer_steps) * 3600 / (hi - lo),
        "cycle_seconds": ka.dist([b - a for a, b in zip(cycles_done, cycles_done[1:], strict=False)]),
        "trainer_rank0": trainer_split(train0, rollout_union, lo, hi) if train0 else {},
        "phases": {name: phase_seconds(p, lo, hi) for name, p in pieces.items()},
        "cycles": cycles,
        "rollout": rollout_kpis(attempts, [r for r in rollouts if lo <= r[1] <= hi], lo, hi, ka),
        "devices": devices,
        "gpus": gpu_kpis(args.kpi, devices, labels, lo, hi),
        "teacher": teacher,
        "worker_timing": workers,
        "horizon": horizon_kpis(processes, calls, requests, args.segment_length, lo, hi, ka),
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
        f"Abgeschlossene Rollout-Zyklen {len(cycles_done)} ({result['rollout_cycles_per_hour']:.1f}/h), "
        f"Optimizer-Schritte {len(optimizer_steps)} ({result['optimizer_steps_per_hour']:.1f}/h), "
        f"Zyklusdauer Median {fmt(result['cycle_seconds']['median'], '.1f')} s.",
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
        "## Je Rollout-Zyklus (Sekunden im Fenster; Trainer-Rang 0 exklusiv; Lehrer über abgeschlossene Aufrufe)",
        "| Zyklus | Dauer | Rollout | Warten während Rollout | Training | Gewichtssync | Warten sonst | Lehrer-Aufrufe "
        "| Lehrer MB/s | Zielpos./s | Lehrer offen | Prefill Median | Rundlauf Median | Parse Median | trainierte Ziel-Tokens |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in cycles:
        split, t = c["trainer_rank0"] or {}, c["teacher"]
        lines.append(
            f"| {c['cycle']}{' (offen)' if c['open'] else ''} | {c['seconds_in_window']:.0f} | "
            f"{c['rollout_phase_seconds']:.0f} | "
            + " | ".join(
                fmt(split.get(k), ".0f")
                for k in ("Warten während Rollout", "Training", "Gewichtssync", "Warten sonst (unzugeordnet)")
            )
            + f" | {fmt(t['calls_done_in_window'], 'd')} | {fmt(t['megabytes_per_wall_second'], '.1f')} | "
            f"{fmt(t['positions_per_wall_second'], '.0f')} | {fmt(t['share_of_wall_time_with_open_call'], '.0%')} | "
            f"{fmt(t['server_prefill_seconds'], '.2f')} | {fmt(t['round_trip_seconds'], '.2f')} | "
            f"{fmt(t['client_parse_seconds'], '.2f')} | {c['trained_target_tokens']} |"
        )
    lines += [
        "",
        f"## GPU-Gruppen (NVML, 1 s; {devices['visible_devices']} sichtbare Geräte; geteilt "
        f"{devices['shared_devices']}; ohne Rolle {devices['unassigned_visible_devices']})",
    ]
    for group, value in result["gpus"].get("groups", {}).items():
        lines.append(
            f"- {group} {value['gpus']} ({len(value['gpus'])} GPUs, ohne Proben {value['gpus_without_samples']}): "
            f"Auslastung {value['mean_util_pct']:.0f} %, Leerlauf {value['idle_share']:.0%}; je Schrittphase "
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
            f"Cache-Treffer (Zähler) {server.get('prefix_cache_hit_tokenweighted')}, Cache aus Scheduler-Log "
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
