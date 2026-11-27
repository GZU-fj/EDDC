"""Explicit episode-atomic partition: no labels, rewards or output-based strata."""
from __future__ import annotations

from copy import deepcopy

from .contracts import digest, validate_input


def freeze_splits(rows: list[dict], assignment: dict) -> dict:
    """Require the author to declare already-used development episodes.

    Exact episode assignments are frozen before any method-specific selection.
    Merely splitting an old dataset does not turn it into unseen test data.
    """
    if set(assignment) != {"train", "dev", "evaluation", "retrospective"}:
        raise ValueError("assignment needs train/dev/evaluation/retrospective")
    if type(assignment["retrospective"]) is not bool:
        raise ValueError("retrospective must be a Boolean")
    if not rows:
        raise ValueError("cannot split an empty source")
    ids, episodes = set(), set()
    for row in rows:
        validate_input(row)
        if row["sample_id"] in ids:
            raise ValueError("duplicate source sample ID")
        ids.add(row["sample_id"])
        episodes.add(row["episode_id"])
    seen = set()
    for name in ("train", "dev", "evaluation"):
        values = assignment[name]
        if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
            raise ValueError(f"{name}: episode IDs must be a list of strings")
        if len(values) != len(set(values)) or seen.intersection(values):
            raise ValueError("duplicate or cross-split episode")
        seen.update(values)
    if seen != episodes:
        raise ValueError("split must assign every source episode exactly once")
    if not assignment["dev"] or not assignment["evaluation"]:
        raise ValueError("nonempty dev and evaluation sets required")
    result = {
        "schema_version": "frozen-verifiability-splits-v1",
        "assignment": deepcopy(assignment),
        "input_set_hash": digest(sorted((r["sample_id"], r["input_hash"]) for r in rows)),
        "splits": {},
    }
    for name in ("train", "dev", "evaluation"):
        selected = [r for r in rows if r["episode_id"] in set(assignment[name])]
        result["splits"][name] = {
            "episode_ids": sorted(assignment[name]),
            "sample_ids": sorted(r["sample_id"] for r in selected),
        }
    result["manifest_hash"] = digest(result)
    return result
