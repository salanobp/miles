"""Side process of one OPD run (stdlib only). Start it as a plain child inside the run's own Slurm step:

python3 -E -s -B sidecar.py --out RUN/kpi --collector ROLLOUT_PIPELINE/tools/compaction_run/kpi_collect.py --owner PID

  gpu.csv         nvidia-smi every second for the GPUs in CUDA_VISIBLE_DEVICES (physical indices)
  servers.jsonl   every sglang.launch_server process of this Slurm step: pid, port, log, selected flags and its
                  CUDA_VISIBLE_DEVICES and OPD_ENGINE (no other variable of its environment is kept)
  server-<port>/  the rollout-pipeline server collector for it (process CPU, /metrics, /v1/loads, py-spy,
                  live summary.md every 5 min)
Stops when --owner exits or on SIGTERM. It only reads /proc and the servers' HTTP endpoints.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

FLAGS = (
    "--model-path",
    "--host",
    "--port",
    "--dp-size",
    "--tp-size",
    "--speculative-algorithm",
    "--mem-fraction-static",
    "--max-running-requests",
    "--chunked-prefill-size",
    "--state-passing-segment-length",
    "--context-length",
    "--attention-backend",
    "--export-metrics-to-file-dir",
    "--base-gpu-id",
)
stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
signal.signal(signal.SIGINT, lambda *_: stop.append(True))


def step_of(pid):
    """The Slurm step cgroup of a process; two runs on one node live in different steps."""
    path = Path(f"/proc/{pid}/cgroup").read_text().split("::", 1)[1].strip()
    match = re.match(r".*/step_[^/]+", path)
    return match.group() if match else path


def step_memory(own_step):
    """The node's MemAvailable and this Slurm step's own cgroup memory (anon, shmem with Ray's object store, file
    cache, peak); no other process, step or job is read."""
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    cgroup = Path("/sys/fs/cgroup" + own_step)
    stat = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
    return {
        "unix": time.time(),
        "mem_available_kib": int(meminfo["MemAvailable"].split()[0]),
        "step_bytes": {key: int(stat[key]) for key in ("anon", "shmem", "file")},
        "step_peak_bytes": int((cgroup / "memory.peak").read_text()),
    }


def servers(own_step):
    found = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            # Only processes of this Slurm step are read any further.
            if step_of(entry.name) != own_step:
                continue
            argv = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if "sglang.launch_server" not in argv:
                continue
            ppid = int((entry / "stat").read_text().rsplit(")", 1)[1].split()[1])
            flags = {}
            for index, arg in enumerate(argv):
                key, _, value = arg.partition("=")
                if key in FLAGS:
                    flags[key[2:]] = value or (argv[index + 1] if index + 1 < len(argv) else "")
            log = os.readlink(entry / "fd/1")
            # Only these two variables are kept; nothing else of a server's environment is read into the output.
            env = dict(
                v.decode(errors="replace").split("=", 1)
                for v in (entry / "environ").read_bytes().split(b"\0")
                if v.startswith((b"CUDA_VISIBLE_DEVICES=", b"OPD_ENGINE="))
            )
            found[int(entry.name)] = {
                "pid": int(entry.name),
                "ppid": ppid,
                "port": flags.get("port"),
                "log": log if log.startswith("/") else "/dev/null",
                "flags": flags,
                "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
                "engine": env.get("OPD_ENGINE"),  # the runner's name for a server it starts (lehrer, schueler<j>)
            }
        except (OSError, ValueError, IndexError):
            continue
    # A forked child keeps its parent's argv; only the topmost server process is the server.
    return {pid: row for pid, row in found.items() if row["ppid"] not in found and row["port"]}


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--collector", type=Path, required=True, help="rollout-pipeline tools/compaction_run/kpi_collect.py"
    )
    parser.add_argument("--owner", type=int, required=True, help="run process whose exit ends the sidecar")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    own_step = step_of("self")
    children = []
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if gpus:
        with (args.out / "gpu.csv").open("a") as stream:
            children.append(
                subprocess.Popen(
                    [
                        "nvidia-smi",
                        "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,clocks.sm,clocks.max.sm,power.limit,temperature.gpu,clocks_throttle_reasons.active",
                        "--format=csv,noheader,nounits",
                        "-lms",
                        "1000",
                        "-i",
                        gpus,
                    ],
                    stdout=stream,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                )
            )
    with (args.out / "sidecar.json").open("w") as stream:
        json.dump(
            {
                "started_unix": time.time(),
                "host": os.uname().nodename,
                "cuda_visible_devices": gpus,
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "step_id": os.environ.get("SLURM_STEP_ID"),
                "step_cgroup": own_step,
                "owner": args.owner,
            },
            stream,
        )
    seen = set()
    while not stop and alive(args.owner):
        try:
            with (args.out / "memory.jsonl").open("a") as stream:
                stream.write(json.dumps(step_memory(own_step)) + "\n")
        except (OSError, ValueError, KeyError):
            pass
        for pid, row in servers(own_step).items():
            if pid in seen:
                continue
            seen.add(pid)
            row["unix"] = time.time()
            with (args.out / "servers.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-E",
                        "-s",
                        "-B",
                        str(args.collector),
                        "server",
                        "--output",
                        str(args.out / f"server-{row['port']}"),
                        "--target",
                        f"port{row['port']}",
                        str(pid),
                        row["port"],
                        row["log"],
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )
        time.sleep(10)
    for child in children:
        if child.poll() is None:
            child.terminate()
    deadline = time.time() + 60  # the collectors write their final summary on SIGTERM
    for child in children:
        try:
            child.wait(timeout=max(1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            child.kill()


if __name__ == "__main__":
    main()
