"""The Golden eval's repository holdout for OPD and RL: no task of a reserved repository may train.

``SPERRE`` is the one current list (the Golden-v1 and Golden-v2 repositories and their reserves). A repository counts by
its name alone, lowercased to letters and digits, so that a renamed owner or a SWE-smith fork of it matches too. A
missing list raises: nothing trains unchecked.
"""

import functools
import json
import re
from pathlib import Path

SPERRE = Path(
    "/ictstr01/scratch/users/salan.isaqzoi/distillation-rollouts/inputs/golden-sperre/rollout_repository_reservations.json"
)


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


@functools.cache
def reserved() -> frozenset[str]:
    """The names of the reserved repositories."""
    return frozenset(_key(repo.split("/")[-1]) for repo in json.loads(SPERRE.read_text())["normalized_repositories"])


def repo_name(family: str, task_id: str) -> str:
    """The repository name of a coding task: ``repo:commit`` in R2E-Gym, ``owner__repo.<8 hex>.<bug>`` in SWE-smith,
    ``owner__repo-<number>`` in the SWE-rebench, SWE-Lego and SWE-Gym families; any other task raises."""
    if family == "r2e_gym":
        return _key(task_id.split(":")[0])
    patterns = dict.fromkeys(("swe_rebench_v2", "swe_rebench_v21", "swe_lego", "swe_gym"), r"(.+)-\d+")
    patterns["swe_smith"] = r"(.+?)\.[0-9a-f]{8}\..+"
    match = re.fullmatch(patterns[family], task_id) if family in patterns else None
    if match is None:
        raise ValueError(f"No repository in the {family} task {task_id}")
    return _key(match[1].split("__")[-1])
