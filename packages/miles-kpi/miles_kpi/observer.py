"""Run observer for the OPD bottleneck KPIs: what miles reports goes to one JSONL file per process.

On when ``MILES_KPI_DIR`` is set. Each process appends to ``{MILES_KPI_DIR}/observer/{host}-{pid}.jsonl``
its role and GPUs, every timer phase (start and end), scalar metrics, sample lifecycles and per-sample
token counts (rollout manager), engine topology and sandbox reports. Lines are buffered in memory and written by a daemon
thread, so a slow shared filesystem never blocks the event loop of the reporting process.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path

from miles.utils.observers import Observer

ENABLE_ENV = "MILES_KPI_DIR"
FLUSH_INTERVAL_S = 2.0


class KpiObserver(Observer):
    def __init__(self):
        self._lines: list[str] = []
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()  # one writer at a time keeps each batch contiguous
        self._writer: threading.Thread | None = None

    def enabled(self) -> bool:
        return bool(os.environ.get(ENABLE_ENV))

    def start_run(self, run) -> dict[str, str]:
        self._add("run", run)
        return {ENABLE_ENV: os.environ[ENABLE_ENV]}

    def start_process(self, process) -> None:
        self._add("process", {**process, "ts": time.time(), "pid": os.getpid(), "host": socket.gethostname()})

    def phase_start(self, name: str, t0: float) -> None:
        self._add("phase_start", {"name": name, "t0": t0})

    def phase_end(self, name: str, t0: float, t1: float) -> None:
        self._add("phase", {"name": name, "t0": t0, "t1": t1})

    def metrics(self, metrics, *, step_key: str, step: int | None) -> None:
        scalars = {}
        for key, value in metrics.items():
            try:
                scalars[key] = float(value)
            except (TypeError, ValueError):
                continue  # strings and non-scalar tensors carry no KPI
        self._add("metrics", {"ts": time.time(), "step_key": step_key, "step": step, "metrics": scalars})

    def trajectory_event(self, event) -> None:
        self._add("trajectory", event)

    def engine_topology(self, engines) -> None:
        self._add("topology", {"ts": time.time(), "engines": engines})

    def data_buffer(self, length: int) -> None:
        self._add("data_buffer", {"ts": time.time(), "length": length})

    def sandbox_report(self, report) -> None:
        self._add("sandbox", report)

    def rollout_samples(self, rollout_id: int, *, evaluation: bool, samples) -> None:
        # Counts only: trained target tokens, the length of the chain and the prompt tokens summed over its calls.
        for sample in samples:
            mask = sample["loss_mask"]
            self._add(
                "sample",
                {
                    "ts": time.time(),
                    "rollout_id": rollout_id,
                    "evaluation": evaluation,
                    "sample_index": sample["sample_index"],
                    "status": sample["status"],
                    "remove_sample": sample["remove_sample"],
                    "tokens": len(sample["tokens"]),
                    "response_length": sample["response_length"],
                    "target_tokens": sum(mask) if mask is not None else sample["response_length"],
                    "turns": sample["turns"],
                    "tool_calls": sample["tool_calls"],
                    "non_generation_time": sample["non_generation_time"],
                    "prompt_tokens_over_calls": sample["prefix_prompt_tokens"],
                    "cached_tokens_over_calls": sample["prefix_cached_tokens"],
                },
            )

    def end_process(self) -> None:
        self._flush()

    def end_run(self, *, succeeded: bool) -> None:
        self._add("end_run", {"ts": time.time(), "succeeded": succeeded})
        self._flush()

    def _add(self, kind: str, payload) -> None:
        line = json.dumps({"ev": kind, **payload}, default=str) + "\n"
        with self._lock:
            self._lines.append(line)
            if self._writer is None:
                self._writer = threading.Thread(target=self._write_periodically, daemon=True, name="miles-kpi-writer")
                self._writer.start()

    def _write_periodically(self) -> None:
        while True:
            time.sleep(FLUSH_INTERVAL_S)
            try:
                self._flush()
            except OSError:
                pass  # the lines stay buffered and go out with the next flush

    def _flush(self) -> None:
        with self._flush_lock:
            with self._lock:
                lines, self._lines = self._lines, []
            if not lines:
                return
            path = Path(os.environ[ENABLE_ENV]) / "observer" / f"{socket.gethostname()}-{os.getpid()}.jsonl"
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a") as stream:
                    stream.write("".join(lines))
            except OSError:
                with self._lock:
                    self._lines[:0] = lines
                raise
