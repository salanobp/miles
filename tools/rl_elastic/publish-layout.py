"""Publish the one active endpoint list to native pools and return Miles's argv entries."""
import argparse
import json
from pathlib import Path


def publish(run, layout, primary, secondary):
    profiles = {}
    endpoints = {}
    allocations = [(primary, 0, 4)]
    if secondary:
        allocations.append((secondary, 4, 8))
    for (job, host), start, count in allocations:
        receipt = json.loads((run / "logs" / job / "server_info.json").read_text())
        roles = [f"schueler{i}" for i in range(start, start + count)]
        if receipt["job_id"] != job or receipt["host"] != host or set(receipt["engines"]) != set(roles):
            raise ValueError(f"Engine receipt does not match Slurm allocation {job} on {host}")
        for index, role in enumerate(roles, start):
            profile = receipt["engines"][role]
            port = profile["port"]
            profiles[role] = {**profile, "host": host, "job_id": job}
            endpoints[index] = {"base_url": f"http://{host}:{port}", "model": "Qwen/Qwen3.5-4B",
                                "job_id": job, "host": host, "port": port}
    paths = {run / "native" / f"student-{index}.json": value for index, value in endpoints.items()}
    paths[run / "state/server_info.json"] = {"layout": layout, "engines": profiles}
    for path, value in paths.items():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value) + "\n")
        temporary.replace(path)
    for old in (run / "native").glob("student-*.json"):
        if old not in paths:
            old.unlink()
    return " ".join(f"{endpoint['host']}:{endpoint['port']}" for endpoint in endpoints.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("layout")
    parser.add_argument("primary", nargs=2)
    parser.add_argument("secondary", nargs="*")
    args = parser.parse_args()
    if (args.layout, len(args.secondary)) not in (("4-4", 0), ("4-12", 2)):
        parser.error("The layout must match the supplied allocations")
    print(publish(args.run, args.layout, args.primary, args.secondary))


if __name__ == "__main__":
    main()
