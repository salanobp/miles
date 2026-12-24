"""The resident executor of native sandbox work for on-policy distillation: the batch step of one CPU-only pool job
runs it with a family root's interpreter, ``<root>/.venv-runner/bin/python native_pool.py --run-dir <run>
--root r2e_gym=<root> --root swe_smith=<root>``. It imports only the standard library and the roots' identical
``code/``, never miles.

Its workers start as the pipeline's own bounded steps (``ResourcePool``, 1 core / 8 GiB each) in this job. Files in
``<run>/native/``:

- ``tickets/<name>.json``: work to do; a pool takes one by renaming it to ``running/<job>/``, so one pool owns it,
  and names an attempt's ``attempt_path`` in it before its worker starts.
  ``<sample_index>.json`` from miles is one attempt ``{family, task_id, sample_index, caller, student}``;
  ``prepare-<n>.json`` prepares a Smith task's image and template ``{kind: "prepare", family, task_id}`` or the R2E
  readiness of some tasks ``{kind: "readiness", family, task_ids}``.
- ``miles.heartbeat``: miles' caller ID, rewritten every 10 s. Attempts start only for the caller of a fresh
  heartbeat; an attempt stops once the pool's reads have found its caller's heartbeat missing, older than 60 s or
  another caller's for over 20 s without a fresh read between, so that a single failed read on Lustre does not stop it.
- ``stop/<sample_index>`` holding the caller: stops that attempt.
- ``agent_end/<name>.json`` holding the caller: the attempt's worker is dead, so its agent calls its student no more;
  written before its native cleanup and done record.
- ``done/<name>.json``: written after the work's native cleanup; an attempt's names its ``attempt_path`` with a
  ``result.json`` (one is recovered as timeout or infrastructure_error when the worker left none) and its ``calls``
  (``attempt_outcome``), or none when the attempt never ran. A worker whose cleanup is not confirmed keeps its slot
  taken for good, as the native campaign quarantines it, and its done record says ``quarantined``. An attempt whose
  final verification gave no verdict within ``VERIFY_SECONDS`` says ``verify_timeout``.
- ``pools/<job>.json``: this pool, rewritten every 10 s while it runs and removed when it ends. A pool whose QoS
  preemption can take (``*_preemptible``) takes tickets only while no other pool has a free slot.
- ``student-<j>.json``: the server record of miles' student engine j, which its attempts run against.

``<run>/pool-stop`` or SIGTERM stops every running worker, cleans it up and ends the executor.
"""

import argparse
import hashlib
import json
import math
import os
import signal
import socket
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace

HEARTBEAT_SECONDS = 10
STALE_SECONDS = 60
# two heartbeat intervals of failed reads of an attempt's caller's heartbeat, from the first, stop the attempt
CALLER_GONE_SECONDS = 2 * HEARTBEAT_SECONDS
# an attempt's final verification runs at most this long on its worker's clock, then the pool stops the worker
VERIFY_SECONDS = 600


def code_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((root / "code").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def attempt_outcome(path: Path, response_usage, retry_responses) -> dict:
    """The done record's outcome of the attempt at ``path`` after its confirmed cleanup: its end state and its recorded
    calls as ``[call_index, http_status, completion_tokens]`` in the native accounting of ``common``, the final
    answer's status and known output count (None unknown), both None without an answer. An unreadable record, or HTTP
    retries that do not bind their zero output, give an ``evidence_error`` instead: they cost the attempt, not the
    slot."""
    outcome = {"attempt_path": str(path)}
    try:
        outcome["end_state"] = json.loads((path / "result.json").read_text())["status"]
        calls = []
        for request in sorted(path.glob("call_*.request.json")):
            index = int(request.name[5:].split(".")[0])
            retry_responses(path, index, lambda file: json.loads(file.read_text()))
            response = path / f"call_{index:04d}.response.json"
            status = completion = None
            if response.exists():
                record = json.loads(response.read_text())
                status = record.get("http_status")
                completion = response_usage(status, record.get("body"))[1]
            calls.append([index, status, completion])
        outcome["calls"] = calls
    except Exception as error:
        outcome["evidence_error"] = f"{type(error).__name__}: {error}"
    return outcome


def _read_quietly(path: Path) -> tuple[int, float]:
    """Reads ``path`` into the page cache for the code that reads it next: its size and when the read ended, 0 bytes
    if it is unreadable. Never raises."""
    try:
        size = len(path.read_bytes())
    except OSError:
        size = 0
    return size, time.monotonic()


def worker_time(value) -> float:
    """A time read from a worker's ``timing.jsonl``; anything but a finite number makes its line damaged."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"No worker time: {value!r}")
    return value


def read_verify(work: SimpleNamespace) -> list | None:
    """The attempt's final verification as ``[span, begin, end]`` on its worker's ``time.monotonic``, the end None
    while it runs: the last ``verify`` span inside ``adapter_run`` of the worker's ``timing.jsonl``
    (``common.PhaseTiming``), not the readiness check's under ``image_preflight``. Reads on from ``work.timing``, the
    offset after the last complete line read; a file it cannot read or that vanished after the first read, or a
    damaged line, ends the reading for good, and the attempt has no verification the pool could time."""
    if work.timing is None:
        return None
    try:
        with open(work.path / "timing.jsonl", "rb") as handle:
            handle.seek(work.timing)
            lines = handle.read()
        lines = lines[: lines.rfind(b"\n") + 1]
        for line in lines.splitlines():
            span = json.loads(line)
            # the open spans inside adapter_run: the worker's spans nest strictly
            if "phase" in span and (span["phase"] == "adapter_run" or span["parent"] in work.inside):
                work.inside.add(span["begin"])
                if span["phase"] == "verify":
                    work.verify = [span["begin"], worker_time(span["t"]), None]
            elif "end" in span:
                work.inside.discard(span["end"])
                if work.verify is not None and span["end"] == work.verify[0]:
                    work.verify[2] = worker_time(span["t"])
        work.timing += len(lines)
    except FileNotFoundError:
        # the worker has not yet written its first line
        if work.timing:
            work.timing = work.verify = None
    except (OSError, ValueError, KeyError, TypeError):
        work.timing = work.verify = None
    return work.verify


def verify_due(work: SimpleNamespace, now: float) -> bool:
    """The attempt's final verification still runs at ``now`` (the worker's host's ``time.monotonic``) and began
    ``VERIFY_SECONDS`` or longer before."""
    verify = read_verify(work)
    return verify is not None and verify[2] is None and now >= verify[1] + VERIFY_SECONDS


def verify_stoppable(work: SimpleNamespace) -> bool:
    """On the cleaner, just before the pool stops the worker for its verification: the verification still runs past its
    deadline, in the worker's live process (``process.poll()``: ``Worker.poll`` is None for a while after the exit)."""
    return work.worker.process.poll() is None and verify_due(work, time.monotonic())


def verify_timeout(work: SimpleNamespace, reason: str | None, stopped: float, cleaned: float) -> dict | None:
    """The done record's ``verify_timeout`` after the worker's confirmed cleanup, None if the final verification kept
    its verdict or the attempt keeps its own end. ``reason`` "verify_timeout" is the pool's stop of the running
    verification at ``stopped``; without a reason the worker ended by itself, and a verification ended after its
    deadline lost its verdict, unless a native infrastructure error ended the attempt. Another stop reason, an open
    span the pool did not stop, and the worker's process limit keep the attempt's own end as well."""
    if reason not in (None, "verify_timeout") or (work.dispatch / "process_limit.json").exists():
        return None
    verify = read_verify(work)
    if verify is None or verify[2] is None and reason is None:
        return None
    if verify[2] is not None and verify[2] <= verify[1] + VERIFY_SECONDS:
        return None
    result = json.loads((work.path / "result.json").read_text())
    # shared_campaign._exit_reason's recovery of the stopped worker, which left no result
    recovered = reason == "verify_timeout" and result.get("error") == "Worker exited before terminal result"
    if result["status"] == "infrastructure_error" and not recovered:
        return None
    # on the host's time.monotonic, as the worker's timing.jsonl
    return {"verify_began": verify[1], "verify_ended": verify[2], "stopped": stopped if reason else None,
            "cleaned": cleaned}


def read_heartbeat(native: Path, alive: dict[str, float | None]) -> tuple[str | None, bool]:
    """miles' caller in its heartbeat and whether that is fresh. ``alive`` maps each caller taken for alive to the time
    the first read since its last fresh one that failed to find it fresh returned, None while none did; a caller leaves
    it with a line why once its reads failed for over CALLER_GONE_SECONDS from that first one, which takes two failed
    reads however long the pool's poll or a read took, and a fresh read in between starts over."""
    heartbeat = native / "miles.heartbeat"
    try:
        caller = heartbeat.read_text().strip()
        age = time.time() - heartbeat.stat().st_mtime
    except FileNotFoundError:
        caller, age = None, None
    now, fresh = time.monotonic(), age is not None and age <= STALE_SECONDS
    for one, failed in list(alive.items()):
        if fresh and one == caller:
            continue
        if failed is None:
            alive[one] = now
        elif now - failed > CALLER_GONE_SECONDS:
            state = "missing" if age is None else f"written by {caller}" if fresh else f"{age:.0f} s old"
            print(f"caller {one} gone: its heartbeat is {state}", flush=True)
            del alive[one]
    if fresh:
        alive[caller] = None
    return caller, fresh


def supervise(work: SimpleNamespace, now: float, stopping: bool, alive: dict[str, float | None], native: Path,
              cleaner, finish) -> bool:
    """One poll of the running ``work``: hands it to ``finish`` on ``cleaner`` once its worker ended or must stop, and
    is true once ``finish`` returned its outcome or raised. ``finish`` returning None leaves the worker to this
    watch. ``alive`` holds the callers ``read_heartbeat`` still takes for alive."""
    if work.future is None:
        reason = None
        if stopping:
            reason = "pool_stop"
        elif now - work.started >= work.limit:
            reason = "timeout"
        elif work.kind == "attempt":
            stop = native / "stop" / str(work.ticket["sample_index"])
            if work.ticket["caller"] not in alive:
                reason = "caller_gone"
            elif stop.exists() and stop.read_text().strip() == work.ticket["caller"]:
                reason = "stopped"
            elif work.worker.process.poll() is None and verify_due(work, now):
                reason = "verify_timeout"
        if reason is not None or work.worker.process.poll() is not None:
            work.reason = reason
            work.future = cleaner.submit(finish, work, reason)
        return False
    if not work.future.done():
        return False
    if work.future.exception() is None and work.future.result() is None:
        work.future = work.reason = None
        return False
    return True


def free_slot_beyond_preemption(pools: Path) -> bool:
    """Some pool that preemption cannot take keeps a free slot: its pool file is fresh and it is not stopping."""
    for path in pools.glob("*.json"):
        try:
            pool = json.loads(path.read_text())
            fresh = time.time() - path.stat().st_mtime <= STALE_SECONDS
        except FileNotFoundError:
            continue
        # a pool started before pool files named ``preemptible`` takes tickets without waiting for any other
        if fresh and not pool.get("preemptible", False) and not pool["stopping"]:
            if pool["active"] + pool["quarantined"] < pool["slots"]:
                return True
    return False


def mark_agent_end(native: Path, name: str, caller: str) -> None:
    """Named as ``publish`` names the done record: miles counts the attempt back from its student from here, while its
    cleanup and pack go on (native_attempt)."""
    (native / "agent_end" / f"{name}.json").write_text(caller)


def pool_budget(allocation: dict):
    """The workers an allocation of physical cores holds: one worker is 1 core and 8 GiB, the executor keeps 4 cores
    and 16 GiB, at most 48 workers; ``-c 104 --mem 400G`` (52 cores, 409600 MiB) holds all 48."""
    from resources import ResourceBudget, WorkerLimits

    slots = min(48, allocation["cpus"] - 4, (allocation["memory_mib"] - 16384) // 8192)
    return ResourceBudget(slots, WorkerLimits(1, 8192), 4, 16384, allocation["cpus"], allocation["memory_mib"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--root", action="append", required=True, help="FAMILY=ROOT")
    args = parser.parse_args()
    roots = [(family, Path(root)) for family, root in (item.split("=", 1) for item in args.root)]
    configs = {root: json.loads((root / "config.json").read_text()) for _, root in roots}
    if all("selected_attempt_keys" in config for config in configs.values()):
        # Hardened campaigns may bind different adapter revisions. Frozen adapter calls run
        # in their own roots, but the coordinator must share its resource and record contracts.
        for module in ("resources.py", "common.py"):
            if len({(root / "code" / module).read_bytes() for _, root in roots}) != 1:
                raise SystemExit(f"The roots' coordinator {module} differs")
    elif len({code_digest(root) for _, root in roots}) != 1:
        raise SystemExit("The roots' code/ differs")
    sys.path.insert(0, str(roots[0][1] / "code"))
    import run_dataset as runner
    from common import _write_new, attempt_timeout_seconds, response_usage, retry_responses
    from resources import ResourcePool, WorkerLimits, allocation_limits, inspect_step
    from shared_campaign import (
        PREPARE_TIMEOUT_SECONDS,
        FrozenAdapter,
        _finalize_attempt_exit,
        _finish_preparation,
        _frozen,
        _poll_worker,
    )

    job, host = os.environ["SLURM_JOB_ID"], socket.gethostname().split(".")[0]
    # gpu_preemptible and cpu_preemptible: such a pool leaves the tickets to the others until they are full
    preemptible = os.environ["SLURM_JOB_QOS"].endswith("_preemptible")
    native = args.run_dir / "native"
    # outside a batch step, as a bounded task step of another job (a lane job: srun -c/--mem under resources.py
    # --bootstrap), the executor holds the step's limits, which the pool checks against its reserve, and the pool is
    # the step, so that one job runs pools one after another on the same native/
    coordinator = None
    if "/step_batch/" not in Path("/proc/self/cgroup").read_text():
        step = inspect_step()
        coordinator = WorkerLimits(len(step["affinity"]), int(step["step_memory_max"]) // 2**20)
        job = f"{job}.{os.environ['SLURM_STEP_ID']}"
    running = native / "running" / job
    for directory in ("tickets", "done", "stop", "agent_end", "pools", "readiness"):
        (native / directory).mkdir(parents=True, exist_ok=True)
    running.mkdir(parents=True)
    allocation = allocation_limits()
    budget = pool_budget(allocation)
    slots = budget.workers
    pool = ResourcePool(budget, native / "pools" / job, coordinator_limits=coordinator)

    families, selected_tasks = {}, {}
    for family, root in roots:
        control = str((root / "audits/controls" / family / "control_receipt.json").resolve())
        facts = _frozen(
            root,
            {"dataset": family, "phase": "full", "shard_count": 1, "image_only": False,
             "control_receipt": control, "approval_receipt": None},
            "--campaign-family",
            timeout=None,
        )
        config = configs[root]
        runtime = SimpleNamespace(
            root=root, config=config, plan=facts["plan"], control=control, adapter=FrozenAdapter(root, family, facts),
            python=str(root / ".venv-runner/bin/python"), timeout=attempt_timeout_seconds(config),
        )
        if "selected_attempt_keys" in config:
            for dataset, task_id, _ in config["selected_attempt_keys"]:
                key = (dataset, task_id)
                if selected_tasks.setdefault(key, runtime) is not runtime:
                    raise ValueError(f"{key} occurs in multiple runtime roots")
        else:
            families[family] = runtime
    owner = runner._owner_identity(os.getpid())

    def launch(name: str, ticket: dict) -> SimpleNamespace:
        kind = ticket.get("kind", "attempt")
        dataset = ticket["family"]
        family = selected_tasks.get((dataset, ticket.get("task_id"))) or families[dataset]
        work = SimpleNamespace(name=name, ticket=ticket, family=family, kind=kind, future=None, published=False)
        if kind == "readiness":
            # the R2E tool's own worker (tools/prepare_r2e_readiness.py), as its coordinator starts it
            directory = native / "readiness" / f"{name}.{job}"
            (directory / "results").mkdir(parents=True)
            (directory / "scratch").mkdir(mode=0o700)
            work.shard = directory / "shard.json"
            _write_new(work.shard, {"task_ids": ticket["task_ids"]})
            work.worker = pool.spawn(
                [family.python, str(family.root / "tools/prepare_r2e_readiness.py"), "--worker", str(work.shard)],
                cwd=family.root, env={"PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(directory / "scratch")},
            )
            work.started, work.limit = time.monotonic(), PREPARE_TIMEOUT_SECONDS
            return work
        dataset, task_id = ticket["family"], ticket["task_id"]
        spec = {
            "root": str(family.root), "dataset": dataset, "phase": "full", "task_id": task_id, "kind": kind,
            "shard_index": 0, "spawned_at": time.monotonic(), "owner": owner, "plan": family.plan,
            "control_receipt": family.control, "templates": dataset == "swe_smith",
        }
        if kind == "prepare":
            unit = f"{name}.{job}"
            work.evidence = family.root / "results" / dataset / "prepare" / unit
            work.evidence.parent.mkdir(parents=True, exist_ok=True)
            work.dispatch = family.root / "results" / dataset / "full" / "prepare_dispatch" / unit
            spec.update(rollout_index=0, server=None, evidence=str(work.evidence))
            work.limit = PREPARE_TIMEOUT_SECONDS
        else:
            # Miles uses a global sample ID for tickets. The native pre-bound attempt key
            # uses the index within the prompt group, which Miles draws consecutively.
            index = ticket["sample_index"]
            if "selected_attempt_keys" in family.config:
                index %= family.config["rollouts_per_task"]
            work.rollout_index = index
            work.path = runner._attempt_path(family.root, dataset, "full", task_id, index)
            work.dispatch = runner._ticket_path(family.root, dataset, "full", task_id, index)
            if work.path.exists() or work.dispatch.exists():
                raise RuntimeError(f"The root already has attempt {index} of {task_id}")
            # the run's own student: runs on one root each keep theirs
            server = runner._load_server(native, family.config, f"student-{ticket['student']}.json")
            spec.update(rollout_index=index, server=server, evidence=None)
            work.limit = family.timeout
            work.timing, work.inside, work.verify = 0, set(), None
            # miles follows the attempt's records from here (native_attempt.py, --opd-teacher-incremental)
            runner._atomic_json(running / f"{name}.json", {**ticket, "attempt_path": str(work.path)})
        work.worker = runner._launch_worker(
            pool, family.root, spec, work.dispatch, python=family.python, adapter=family.adapter
        )
        # an attempt's clock starts once its worker runs, as in run_dataset, not when miles wrote its ticket
        work.started = time.monotonic() if kind == "attempt" else spec["spawned_at"]
        return work

    def finish(work: SimpleNamespace, reason: str | None) -> dict | None:
        """Stops the worker for ``reason``, cleans it up natively and returns its done record's outcome; None leaves
        the worker to the pool's watch, as the verification it was to stop ended meanwhile or its process did."""
        if reason == "verify_timeout" and not verify_stoppable(work):
            return None
        # an attempt's call files go cold on Lustre over its run: while the worker stops, read them ahead in parallel,
        # so that recover and attempt_outcome, which read them one by one, find them warm
        started, wall = time.monotonic(), time.time()
        warm = []
        if work.kind == "attempt":
            warm = [reader.submit(_read_quietly, file) for file in sorted(work.path.glob("call_*.json"))]
        worker, timed_out = work.worker, reason == "timeout"
        killed = reason is not None and worker.poll() is None
        if reason == "verify_timeout" and not killed:
            # the worker ended by itself after verify_stoppable: the pool stops nothing
            reason = work.reason = None
        stopped = time.monotonic()
        if killed and timed_out and work.kind == "prepare":
            # as shared_campaign's poll_preparation: the timeout receipt is a file in the evidence directory
            work.evidence.mkdir(parents=True, exist_ok=True)
        if killed and not worker.terminate():
            raise RuntimeError(f"Worker cleanup unconfirmed: {worker.evidence_dir}")
        while (exitcode := _poll_worker(worker)) is None:
            time.sleep(0.5)
        ticket = work.ticket
        if work.kind == "readiness":
            results = [json.loads(path.read_text()) for path in sorted(work.shard.parent.glob("results/*.json"))]
            done = {result["task_id"] for result in results}
            missing = [task_id for task_id in ticket["task_ids"] if task_id not in done]
            return {"results": results, "missing": missing, "exitcode": exitcode}
        if work.kind == "prepare":
            _finish_preparation(
                work.family.root, ticket["family"], ticket["task_id"], work.evidence,
                "runner_timeout" if timed_out else "worker_exit", worker.evidence_dir, exitcode,
                (work.started, work.limit, "default", worker.cleanup_confirmed) if killed and timed_out else None,
            )
            complete = work.evidence / "complete.json"
            images = json.loads(complete.read_text()).get("images", []) if complete.exists() else []
            item = images[0] if len(images) == 1 else {}
            # as shared_campaign.EnvironmentExclusions.preparation: complete.json can hold a failed readiness
            template = item.get("readiness_ok") is True and bool(item.get("template"))
            ok = (
                item.get("task_id") == ticket["task_id"] and item.get("status") == "ready"
                and item.get("image_ready") is True and (ticket["family"] != "swe_smith" or template)
            )
            return {"ok": ok, "status": item.get("status"), "evidence": str(work.evidence), "exitcode": exitcode}
        if runner._record_start_refused(work.dispatch) is not None:
            return {"end_state": None, "reason": "step_start_refused"}
        mark_agent_end(native, work.name, ticket["caller"])
        waited = time.monotonic()
        wait(warm)
        waited = time.monotonic() - waited
        reads = [future.result() for future in warm]
        took = max(end for _, end in reads) - started if reads else 0
        megabytes = sum(size for size, _ in reads) / 1e6
        print(f"vorlesen {work.name} {reason} dateien {len(warm)} MB {megabytes:.1f} start {wall:.1f} "
              f"dauer {took:.2f} wartezeit {waited:.2f}", flush=True)
        _finalize_attempt_exit(
            work.family.adapter, work.path, worker, ticket["task_id"], work.rollout_index,
            work.dispatch / "process_limit.json", timed_out,
        )
        cleaned = time.monotonic()
        outcome = attempt_outcome(work.path, response_usage, retry_responses)
        if "calls" in outcome and (timeout := verify_timeout(work, reason, stopped, cleaned)) is not None:
            outcome["verify_timeout"] = timeout
        return outcome

    def publish(name: str, ticket: dict, outcome: dict):
        runner._atomic_json(
            native / "done" / f"{name}.json", {**ticket, "name": name, "job": job, "host": host, **outcome}
        )
        (running / f"{name}.json").unlink(missing_ok=True)

    def finish_and_publish(work: SimpleNamespace, reason: str | None) -> dict | None:
        """``finish``, then its done record right away on the cleaner, not at the head of the next pass of the main
        loop; the slot and the quarantine count stay with the main loop."""
        outcome = finish(work, reason)
        if outcome is not None:
            publish(work.name, work.ticket, {"stop_reason": work.reason, **outcome})
            work.published = True
        return outcome

    stop_signal = []
    signal.signal(signal.SIGTERM, lambda *_: stop_signal.append(True))
    active, pool_file, published, quarantined = {}, native / "pools" / f"{job}.json", [0.0], 0

    def beat(stopping: bool):
        """Rewrites this pool's file every HEARTBEAT_SECONDS, between the launches of one admission pass as well."""
        if time.monotonic() - published[0] >= HEARTBEAT_SECONDS:
            runner._atomic_json(pool_file, {"job": job, "host": host, "pid": os.getpid(), "cpus": allocation["cpus"],
                                            "memory_mib": allocation["memory_mib"], "slots": slots,
                                            "active": len(active) + len(launching), "quarantined": quarantined,
                                            "stopping": stopping,
                                            "preemptible": preemptible, "time": time.time()})
            published[0] = time.monotonic()

    cleaner = ThreadPoolExecutor(16)
    # the read-ahead of the attempts' call files, for the read load of this pool host
    reader = ThreadPoolExecutor(16)
    # the claimed tickets' launches, each its ticket's files and srun step, as the main loop claims on meanwhile
    launcher = ThreadPoolExecutor(8)
    alive, launching = {}, {}
    try:
        while True:
            now = time.monotonic()
            stopping = bool(stop_signal) or (args.run_dir / "pool-stop").exists() or pool.uncertain
            caller, fresh = read_heartbeat(native, alive)
            for name, work in list(active.items()):
                if supervise(work, now, stopping, alive, native, cleaner, finish_and_publish):
                    error = work.future.exception()
                    outcome = (
                        work.future.result() if error is None else {"error": f"{type(error).__name__}: {error}"}
                    )
                    if error is not None:
                        # the worker's cleanup is unconfirmed: its slot is never given to another worker
                        traceback.print_exception(error)
                        quarantined += 1
                        outcome["quarantined"] = True
                    if not work.published:
                        publish(name, work.ticket, {"stop_reason": work.reason, **outcome})
                    del active[name]
            for name, (ticket, future) in list(launching.items()):
                if not future.done():
                    continue
                del launching[name]
                if (error := future.exception()) is None:
                    active[name] = future.result()
                else:
                    traceback.print_exception(error)
                    publish(name, ticket, {"error": f"{type(error).__name__}: {error}"})
            if stopping and not active and not launching:
                break
            if not stopping:
                # preparations first, then attempts in miles' order
                names = sorted(
                    (path.stem for path in (native / "tickets").glob("[!.]*.json")),
                    key=lambda stem: (0, stem) if stem.startswith("prepare-") else (1, int(stem)),
                )
                for name in names:
                    # a launch that failed uncertainly stops the claims, as no further worker can start
                    if len(active) + len(launching) + quarantined >= slots or pool.uncertain:
                        break
                    # before each claim, as another pool's slot may free up meanwhile
                    if preemptible and free_slot_beyond_preemption(native / "pools"):
                        break
                    beat(stopping)
                    path = native / "tickets" / f"{name}.json"
                    try:
                        ticket = json.loads(path.read_text())
                        if "caller" in ticket and (not fresh or ticket["caller"] != caller):
                            continue
                        os.rename(path, running / path.name)
                    except FileNotFoundError:
                        continue  # another pool took it
                    launching[name] = ticket, launcher.submit(launch, name, ticket)
            beat(stopping)
            time.sleep(1)
    finally:
        pool_file.unlink(missing_ok=True)
        cleaner.shutdown(wait=True)
    return 1 if pool.uncertain or quarantined else 0


if __name__ == "__main__":
    sys.exit(main())
