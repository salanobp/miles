"""Bottleneck analysis of one OPD run (stdlib only) from what observer.py and sidecar.py recorded.

python3 -E -s -B analyze.py --kpi RUN/kpi --rollout-pipeline ROLLOUT_PIPELINE [--window START_UNIX STOP_UNIX]
        [--log PATH_OR_GLOB ...]   (logs with 'opd_teacher_call {json}' lines, e.g. the Ray worker logs)
Writes RUN/kpi/analysis.json and RUN/kpi/summary.md. Default window: start of the first rollout phase to
the last observed event. SGLang server KPIs reuse rollout-pipeline tools/compaction_run/kpi_analyze.py.
Missing sources are reported as missing, never as zero.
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


def union(intervals):
    total, end = 0.0, float("-inf")
    for a, b in sorted(intervals):
        if b > end:
            total += b - max(a, end)
            end = b
    return total


def load_observer(kpi, ka):
    processes = []
    for path in sorted((kpi / "observer").glob("*.jsonl")):
        proc = {
            "file": path.name,
            "role": "?",
            "rank": -1,
            "gpus": [],
            "phases": [],
            "open": {},
            "metrics": [],
            "trajectory": [],
            "topology": [],
            "sample": [],
        }
        for row in ka.jsonl(path):
            kind = row.pop("ev", None)
            if kind == "process":
                proc.update(role=row["role"], rank=row["rank"], gpus=row["gpus"])
            elif kind == "phase_start":
                proc["open"][(row["name"], row["t0"])] = True
            elif kind == "phase":
                proc["phases"].append((row["name"], row["t0"], row["t1"]))
                proc["open"].pop((row["name"], row["t0"]), None)
            elif kind in ("metrics", "trajectory", "topology", "sample"):
                proc[kind].append(row)
        # A phase still running when the run ended (or hung) is censored at the end of the data.
        proc["phases"] += [(name, t0, float("inf")) for name, t0 in proc["open"]]
        processes.append(proc)
    return processes


def exclusive(phases, lo, hi):
    """Seconds per phase name without the time of phases nested inside it; '(ohne Phase)' is the uncovered rest."""
    rows = sorted(
        ((max(lo, a), min(hi, b), n) for n, a, b in phases if min(hi, b) > max(lo, a)), key=lambda r: (r[0], -r[1])
    )
    out = {}
    for i, (a, b, name) in enumerate(rows):
        inner = [
            (c, d) for j, (c, d, _) in enumerate(rows) if j != i and a <= c and d <= b and ((c, d) != (a, b) or j > i)
        ]
        out[name] = out.get(name, 0.0) + (b - a) - union(inner)
    out["(ohne Phase)"] = (hi - lo) - union([(a, b) for a, b, _ in rows])
    return out


def attempts_of(events):
    """Exact attempt lifecycles in emission order: per-turn spans of agent sessions arrive at attempt_end."""
    open_, done = {}, []
    for event in events:
        key, kind = event["sample_index"], event["kind"]
        if kind == "attempt_start":
            open_[key] = {"start": event["ts"], "slot": None, "gen": [], "tool": [], "tokens": 0, "turns": 0}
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
                attempt["turns"] += 1
                attempt["tokens"] += int(event["detail"]) if str(event["detail"]).isdigit() else 0
        elif kind == "attempt_end":
            attempt.update(end=event["ts"], status=event["detail"])
            done.append(open_.pop(key))
    return done


def rollout_kpis(attempts, rollouts, lo, hi, ka):
    inside = [a for a in attempts if lo <= a["end"] <= hi]
    if not inside:
        return {"status": "NOT_INSTRUMENTED" if not attempts else "NO_ATTEMPT_IN_WINDOW"}
    seconds = {"Warten auf Slot": 0.0, "Schüler-Generierung": 0.0, "Werkzeuge/Sandbox": 0.0, "Rest im Versuch": 0.0}
    for a in inside:
        slot = a["slot"] if a["slot"] is not None else a["start"]
        gen = union(a["gen"])
        busy = union(a["gen"] + a["tool"])
        seconds["Warten auf Slot"] += slot - a["start"]
        seconds["Schüler-Generierung"] += gen
        seconds["Werkzeuge/Sandbox"] += busy - gen
        seconds["Rest im Versuch"] += max(0.0, a["end"] - slot - busy)
    total = sum(seconds.values())
    tails = []
    for r0, r1 in rollouts:
        ends = sorted(a["end"] for a in attempts if r0 <= a["end"] <= r1)
        if len(ends) >= 10 and r1 > r0:
            tails.append((r1 - ends[int(0.9 * len(ends)) - 1]) / (r1 - r0))
    gen_seconds = sum(union(a["gen"]) for a in inside)
    tokens = sum(a["tokens"] for a in inside)
    return {
        "status": "INSTRUMENTED",
        "attempts_ended_in_window": len(inside),
        "status_counts": {s: sum(a["status"] == s for a in inside) for s in sorted({a["status"] for a in inside})},
        "slot_seconds": seconds,
        "slot_seconds_share": {k: v / total for k, v in seconds.items()} if total else None,
        "attempt_seconds": ka.dist([a["end"] - a["start"] for a in inside]),
        "turns": ka.dist([a["turns"] for a in inside]),
        "generated_tokens": tokens,
        "generated_tokens_per_wall_second": tokens / (hi - lo),
        "decode_tokens_per_generation_second": tokens / gen_seconds if gen_seconds else None,
        "active_attempts": gauge(ka, [(a["slot"] or a["start"], a["end"]) for a in attempts], lo, hi),
        "generations_in_flight": gauge(ka, [s for a in attempts for s in a["gen"]], lo, hi),
        "tools_in_flight": gauge(ka, [s for a in attempts for s in a["tool"]], lo, hi),
        "last_10pct_attempts_share_of_rollout_phase": ka.dist(tails),
    }


def gauge(ka, intervals, lo, hi):
    if not intervals:
        return None
    value = ka._pool_gauge(intervals, lo, hi)
    return {k: value[k] for k in ("mean", "min", "max")}


def gpu_kpis(kpi, groups, labels, lo, hi, ka):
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
    for group, gpus in groups.items():
        samples = [s for gpu in gpus for s in per.get(gpu, [])]
        if not samples:
            continue
        by_label = {}
        for label, util in samples:
            by_label.setdefault(label, []).append(util)
        out[group] = {
            "gpus": sorted(gpus),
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


def teacher_kpis(patterns, lo, hi, ka):
    calls = []
    for path in sorted({p for pattern in patterns for p in glob.glob(pattern)}):
        with open(path, errors="replace") as stream:
            for line in stream:
                if "opd_teacher_call " in line:
                    try:
                        call = json.loads(line.split("opd_teacher_call ", 1)[1])
                    except ValueError:
                        continue
                    if lo <= call["t_send"] <= hi:
                        calls.append(call)
    if not calls:
        return {"status": "NOT_INSTRUMENTED" if not patterns else "NO_CALL_IN_WINDOW"}
    transfer = sum(c["response_bytes"] for c in calls)
    return {
        "status": "INSTRUMENTED",
        "calls": len(calls),
        "round_trip_seconds": ka.dist([c["t_done"] - c["t_send"] for c in calls]),
        "client_decode_seconds": ka.dist([c["t_parsed"] - c["t_done"] for c in calls]),
        "positions": ka.dist([c["positions"] for c in calls]),
        "response_megabytes": transfer / 1e6,
        "megabytes_per_round_trip_second": transfer / 1e6 / sum(c["t_done"] - c["t_send"] for c in calls),
        "calls_in_flight": gauge(ka, [(c["t_send"], c["t_parsed"]) for c in calls], lo, hi),
    }


def worker_timing(patterns, lo, hi, ka):
    """Exclusive seconds per phase of the rollout-pipeline attempt processes, from their timing.jsonl."""
    phases, files = {}, 0
    for path in sorted({p for pattern in patterns for p in glob.glob(pattern, recursive=True)}):
        events = list(ka.jsonl(Path(path)))
        if not events or not {"unix_time", "monotonic"} <= set(events[0]):
            continue
        files += 1
        for name, seconds in ka.exclusive(events, lo, hi, events[0]["unix_time"] - events[0]["monotonic"]).items():
            phases[name] = phases.get(name, 0.0) + seconds
    total = sum(phases.values())
    if not total:
        return {"status": "NOT_INSTRUMENTED" if not patterns else "NO_SPAN_IN_WINDOW", "attempt_files": files}
    return {
        "status": "INSTRUMENTED",
        "attempt_files": files,
        "exclusive_seconds": phases,
        "share_of_spanned_seconds": {k: v / total for k, v in sorted(phases.items(), key=lambda kv: -kv[1])},
    }


def length_kpis(processes, calls, segment, lo, hi, ka):
    """Trained target tokens per step and real prefix lengths per call, kept apart from prompts summed over calls."""
    samples = [s for p in processes for s in p["sample"] if not s["evaluation"] and lo <= s["ts"] <= hi]
    if not samples and not calls:
        return {"status": "NOT_INSTRUMENTED"}
    kept = [s for s in samples if not s["remove_sample"]]
    per_step = {}
    for s in kept:
        per_step[s["rollout_id"]] = per_step.get(s["rollout_id"], 0) + s["target_tokens"]

    def over(values):
        return {**ka.dist(values), "max": max(values, default=None), "over_S": sum(v > segment for v in values)}

    out = {
        "status": "INSTRUMENTED",
        "S": segment,
        "samples": len(samples),
        "removed_samples": len(samples) - len(kept),
        "target_tokens_per_step": dict(sorted(per_step.items())),
        "target_tokens_per_step_dist": ka.dist(list(per_step.values())),
        "chain_tokens_per_sample": over([s["tokens"] for s in kept]),
        # Every call re-sends its prefix, so this sum is no chain length and never compared with S.
        "prompt_tokens_summed_over_calls_per_sample": ka.dist(
            [s["prompt_tokens_over_calls"] for s in kept if s["prompt_tokens_over_calls"]]
        ),
        "calls_per_sample": ka.dist([s["turns"] for s in kept]),
    }
    for name, rows in calls.items():
        out[f"prompt_tokens_per_call {name}"] = over(
            [r["prompt_tokens"] for r in rows if r["prompt_tokens"] is not None]
        )
    return out


def server_kpis(kpi, roles, lo, hi, ka):
    out, request_dirs = {}, set()
    for row in ka.jsonl(kpi / "servers.jsonl"):
        arm, directory = f"port{row['port']}", kpi / f"server-{row['port']}" / "server"
        ranks = int(row["flags"].get("dp-size") or 1)
        server = ka.server_kpis(directory, arm, lo, hi, ranks, eval_mode=True)
        prefill = ka.eval_prefill(Path(row["log"]), lo, hi)
        value = {
            "role": roles.get(row["port"], "Lehrer/extern"),
            "flags": row["flags"],
            "server": server,
            "process_cpu": ka.process_cpu(directory, arm, lo, hi, stride=5),
            "pyspy": ka.pyspy(directory, arm),
            "scheduler_log_prefill": prefill,
        }
        value["bottleneck_summary"] = ka.bottlenecks(value, eval_mode=True)
        for rank, metrics in server.get("per_dp_rank", {}).items():
            if (metrics.get("mamba_usage", {}).get("p95") or 0) > 0.8:
                value["bottleneck_summary"].append(f"DP{rank}: Mamba-p95 {metrics['mamba_usage']['p95']:.2f} > 0,8")
        out[arm] = value
        if row["flags"].get("export-metrics-to-file-dir"):
            request_dirs.add((Path(row["flags"]["export-metrics-to-file-dir"]), value["role"]))
    paths, calls = {}, {}
    for directory, role in sorted(request_dirs):
        if directory.name == "request_metrics":
            name = f"{role} ({directory.parent.name})"
            paths[name], rows = ka.request_path(directory.parents[1], directory.parent.name, lo, hi)
            calls[name] = list(rows.values())
    return out, paths, calls


def step_metrics(processes):
    steps = {}
    for proc in processes:
        for row in proc["metrics"]:
            if row["step_key"] == "rollout/step" and row["step"] is not None:
                steps.setdefault(row["step"], {}).update(row["metrics"])
    return dict(sorted(steps.items()))


def bottlenecks(result):
    flags = []
    train = result["phases"].get("train rank 0", {})
    window = result["window_seconds"]
    if train:
        wait = train.get("train_wait", 0) / window
        compute = sum(train.get(k, 0) for k in ("actor_train", "log_probs", "ref_log_probs", "train")) / window
        sync = sum(v for k, v in train.items() if "update_weights" in k or "finalize_and_resume" in k) / window
        flags.append(
            f"Trainer-Rang 0: Warten auf Rollouts {wait:.0%}, Rechnen und Datenübernahme {compute:.0%}, "
            f"Gewichtssync {sync:.0%} der Wanduhr"
        )
        if wait >= 0.5:
            flags.append("ENGPASS ROLLOUT-SEITE: Trainer wartet mehr als die Hälfte der Zeit auf Daten")
        elif compute >= 0.5:
            flags.append("ENGPASS TRAINER: Vorwärts/Rückwärts und Datenübernahme dominieren den Schritt")
        if sync >= 0.15:
            flags.append(f"Gewichtssync kostet {sync:.0%} der Wanduhr (Engines stehen währenddessen)")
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
    lengths = result["lengths"]
    if lengths.get("status") == "INSTRUMENTED":
        chains = lengths["chain_tokens_per_sample"]
        flags.append(
            f"Ziel-Tokens je Schritt Median {lengths['target_tokens_per_step_dist']['median']}; Ketten länger als "
            f"S={lengths['S']}: {chains['over_S']} / {chains['n']}"
        )
        if chains["n"] and not chains["over_S"]:
            flags.append(
                "KEINE Trainingskette länger als S: der State-Übertrag über Segmente wird in diesem Lauf nicht trainiert"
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
    teacher = result["teacher"]
    if teacher.get("status") == "INSTRUMENTED":
        trip, decode = teacher["round_trip_seconds"]["median"], teacher["client_decode_seconds"]["median"]
        if trip and decode and decode > 0.3 * trip:
            flags.append(
                f"Lehrer-Antwort dekodieren dauert {decode:.2f} s gegen {trip:.2f} s Rundlauf: Transport/Dekodierung"
            )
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
    missing = [
        name
        for name, value in (
            ("Observer-Phasen", result["phases"]),
            ("GPU-Proben", result["gpus"].get("groups")),
            ("Versuchs-Lebenszyklen", rollout.get("status") == "INSTRUMENTED"),
            ("Worker-timing.jsonl", workers.get("status") == "INSTRUMENTED"),
            ("Sample-Längen", lengths.get("status") == "INSTRUMENTED"),
            ("Lehrer-Anfragen", teacher.get("status") == "INSTRUMENTED"),
            ("SGLang-Server", result["servers"]),
        )
        if not value
    ]
    if missing:
        flags.append("NICHT ERFASST (kein Nullwert): " + ", ".join(missing))
    return flags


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
    stamps += [e["ts"] for p in processes for e in p["trajectory"] + p["sample"]]  # samples come after their step
    if not stamps and not args.window:
        raise SystemExit("no observer data and no --window")
    last = max(stamps) if stamps else args.window[1]
    for proc in processes:
        proc["phases"] = [(n, a, last if b == float("inf") else b) for n, a, b in proc["phases"]]
    rollouts = sorted(
        (a, b) for p in processes if p["role"] == "rollout_manager" for n, a, b in p["phases"] if n == "rollout"
    )
    lo, hi = args.window or ((rollouts[0][0] if rollouts else min(stamps)), last)
    names = {}
    for proc in processes:
        name = f"{proc['role']} rank {proc['rank']}" if proc["role"] == "train" else proc["role"]
        if proc["phases"] and name not in names:
            names[name] = exclusive(proc["phases"], lo, hi)
    groups = {}
    for proc in processes:
        group = {"train": "Trainer", "command": "Rollout-Engine"}.get(proc["role"])
        if group:
            groups.setdefault(group, set()).update(proc["gpus"])
    sidecar = json.loads((args.kpi / "sidecar.json").read_text()) if (args.kpi / "sidecar.json").is_file() else {}
    visible = {int(g) for g in sidecar.get("cuda_visible_devices", "").split(",") if g.strip().isdigit()}
    if visible - set().union(*groups.values()):
        groups["Lehrer/sonstige"] = visible - set().union(*groups.values())
    labels = sorted(
        (a, b, label)
        for role, phase, label in STEP_LABELS
        for p in processes
        if p["role"] == role and (role != "train" or p["rank"] == 0)
        for n, a, b in p["phases"]
        if n == phase
    )
    labels.sort(key=lambda r: (r[0], [label for _, _, label in STEP_LABELS].index(r[2])))
    roles = {
        e["addr"].rsplit(":", 1)[-1]: "Schüler-Engine" for p in processes for t in p["topology"] for e in t["engines"]
    }
    attempts = attempts_of([e for p in processes if p["role"] == "rollout_manager" for e in p["trajectory"]])
    train_ends = sorted(
        b
        for p in processes
        if p["role"] == "train" and p["rank"] == 0
        for n, a, b in p["phases"]
        if n == "train" and lo <= b <= hi
    )
    servers, paths, calls = server_kpis(args.kpi, roles, lo, hi, ka)
    result = {
        "window_unix": [lo, hi],
        "window_seconds": hi - lo,
        "phases": names,
        "train_steps_in_window": len(train_ends),
        "steps_per_hour": len(train_ends) * 3600 / (hi - lo),
        "step_seconds": ka.dist([b - a for a, b in zip(train_ends, train_ends[1:], strict=False)]),
        "rollout_phase_seconds": ka.dist([b - a for a, b in rollouts if lo <= b <= hi]),
        "rollout": rollout_kpis(attempts, [r for r in rollouts if lo <= r[1] <= hi], lo, hi, ka),
        "gpus": gpu_kpis(args.kpi, groups, labels, lo, hi, ka),
        "teacher": teacher_kpis(args.log, lo, hi, ka),
        "worker_timing": worker_timing(args.timing, lo, hi, ka),
        "lengths": length_kpis(processes, calls, args.segment_length, lo, hi, ka),
        "servers": servers,
        "request_path": paths,
        "steps": step_metrics(processes),
    }
    result["bottleneck_summary"] = bottlenecks(result)
    lines = [
        f"# OPD-KPIs · {args.kpi.parent.name}",
        f"Fenster {datetime.fromtimestamp(lo):%F %T} bis {datetime.fromtimestamp(hi):%T} ({hi - lo:.0f} s), "
        f"{len(train_ends)} Trainingsschritte, {result['steps_per_hour']:.1f} Schritte/h, "
        f"Schrittdauer Median {result['step_seconds']['median'] or float('nan'):.1f} s.",
        "",
        "## Engpass-Zusammenfassung",
    ]
    lines += [f"- {flag}" for flag in result["bottleneck_summary"]]
    lines += ["", "## Exklusive Phasenanteile je Prozess (Anteil der Wanduhr im Fenster)"]
    for name, phases in names.items():
        lines.append(
            f"- {name}: "
            + ", ".join(
                f"{k} {v / (hi - lo):.1%}"
                for k, v in sorted(phases.items(), key=lambda kv: -kv[1])
                if v > 0.005 * (hi - lo)
            )
        )
    lines += ["", "## GPU-Gruppen (NVML, 1 s)"]
    for group, value in result["gpus"].get("groups", {}).items():
        lines.append(
            f"- {group} {value['gpus']}: Auslastung {value['mean_util_pct']:.0f} %, Leerlauf {value['idle_share']:.0%}; je Schrittphase "
            + ", ".join(
                f"{k}: {v['mean_util_pct']:.0f} % / Leerlauf {v['idle_share']:.0%}"
                for k, v in value["by_step_phase"].items()
            )
        )
    rollout = result["rollout"]
    lines += ["", "## Rollouts"]
    if rollout.get("status") == "INSTRUMENTED":
        lines += [
            f"Versuche im Fenster {rollout['attempts_ended_in_window']} ({rollout['status_counts']}), Dauer Median "
            f"{rollout['attempt_seconds']['median']:.0f} s / p90 {rollout['attempt_seconds']['p90']:.0f} s, Turns Median {rollout['turns']['median']}.",
            f"Erzeugte Tokens {rollout['generated_tokens']} = {rollout['generated_tokens_per_wall_second']:.0f} Tok/s Wanduhr, "
            f"{rollout['decode_tokens_per_generation_second'] or float('nan'):.0f} Tok/s je Generierungssekunde.",
            f"Aktive Versuche (zeitgewichtet) {rollout['active_attempts']}, Generierungen in Arbeit {rollout['generations_in_flight']}, "
            f"Werkzeuge in Arbeit {rollout['tools_in_flight']}.",
        ]
    else:
        lines.append(f"Versuchs-Lebenszyklen: {rollout.get('status')}")
    workers = result["worker_timing"]
    lines += [
        "",
        f"## Worker-Phasen aus timing.jsonl ({workers.get('attempt_files')} Versuche, Anteil gespannter Zeit)",
    ]
    lines += [
        f'- {k}: {v:.1%} ({workers["exclusive_seconds"][k]:.0f} s)'
        for k, v in workers.get("share_of_spanned_seconds", {}).items()
        if v > 0.005
    ] or [workers["status"]]
    lengths = result["lengths"]
    lines += ["", f"## Ziel-Tokens und Längen (S = {args.segment_length})"]
    if lengths.get("status") == "INSTRUMENTED":
        lines.append(
            f"Ziel-Tokens (Loss-Maske, behaltene Samples) je Rollout-ID: {lengths['target_tokens_per_step']}; "
            f"{lengths['removed_samples']} / {lengths['samples']} Samples entfernt."
        )
        for key in [k for k in lengths if k.startswith(("chain_tokens", "prompt_tokens_per_call"))]:
            value = lengths[key]
            lines.append(
                f"- {key}: n {value['n']}, Median {value['median']}, p90 {value['p90']}, Max {value['max']}, "
                f"über S {value['over_S']} / {value['n']}"
            )
        summed = lengths["prompt_tokens_summed_over_calls_per_sample"]
        lines.append(
            f"- über Aufrufe aufsummierte Prompt-Tokens je Sample (keine Kettenlänge): Median {summed['median']}, "
            f"p90 {summed['p90']} (n {summed['n']}); Aufrufe je Sample Median {lengths['calls_per_sample']['median']}"
        )
    else:
        lines.append(lengths["status"])
    lines += ["", "## Lehrer-Anfragen", json.dumps(result["teacher"], ensure_ascii=False)]
    for arm, value in servers.items():
        server = value["server"]
        lines += [
            "",
            f"## {value['role']} {arm} ({', '.join(f'{k}={v}' for k, v in value['flags'].items() if k != 'model-path')})",
            f"Decode-Tok/s je DP-Rang {server.get('decode_tok_s_per_gpu')}, Prompt-Tok/s {server.get('prompt_tok_s')}, "
            f"Cache-Treffer (Zähler) {server.get('prefix_cache_hit_tokenweighted')}, Cache aus Scheduler-Log "
            f"{value['scheduler_log_prefill']['cached_tokens']} / {value['scheduler_log_prefill']['new_tokens'] + value['scheduler_log_prefill']['cached_tokens']}.",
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
    for name, path in paths.items():
        lines += ["", f'## Anfragepfad {name} (Median / p90 s, {path["requests"]} Anfragen)']
        lines += [f"- {k}: {v['median']} / {v['p90']}" for k, v in path["all"].items()]
    lines += [
        "",
        "## Je Schritt",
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
        lines.append(f"| {step} | " + " | ".join("" if c is None else f"{c:.3g}" for c in cells) + " |")
    (args.kpi / "analysis.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str) + "\n")
    (args.kpi / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: len(result["bottleneck_summary"]) + 5]))


if __name__ == "__main__":
    main()
