"""The ``--prompt-data`` of on-policy distillation on native sandbox attempts: one row per task of each family's frozen
runtime root, as its own ``code/task_manifest.py`` lists them, without the tasks of Golden-reserved repositories
(``golden_sperre.py``), mixed in one fixed-seed order. A row carries no prompt text the student sees;
``native_attempt.generate`` runs the task's attempt from ``metadata``.

Runs with a root's interpreter: ``<root>/.venv-runner/bin/python native_prompt_data.py --root r2e_gym=<root>
--root swe_smith=<root> --seed <seed> --out <jsonl>``.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from golden_sperre import repo_name, reserved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", action="append", required=True, help="FAMILY=ROOT")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    roots = [(family, Path(root)) for family, root in (item.split("=", 1) for item in args.root)]
    # the roots' frozen code/ is the same, so one import serves them all
    sys.path.insert(0, str(roots[0][1] / "code"))
    from task_manifest import load_manifest

    rows, held_out = [], 0
    for family, root in roots:
        config = json.loads((root / "config.json").read_text())
        with load_manifest(root, family, config) as manifest:
            for task in manifest.iter_tasks():
                if repo_name(family, task["task_id"]) in reserved():
                    held_out += 1
                else:
                    rows.append((family, task["task_id"]))
    random.Random(args.seed).shuffle(rows)

    with open(args.out, "x") as f:
        for family, task_id in rows:
            f.write(json.dumps({"input": f"{family}/{task_id}", "metadata": {"family": family, "task_id": task_id}}))
            f.write("\n")
    counts = {family: sum(row[0] == family for row in rows) for family in dict(rows)}
    print(json.dumps({"rows": len(rows), "golden_held_out": held_out, "families": counts, "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
