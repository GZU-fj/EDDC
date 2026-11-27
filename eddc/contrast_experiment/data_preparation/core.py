"""Pure helpers for dual-track offline-XAI data preparation.

This module is intentionally independent from the online EDDC entrypoint.  It
contains no network client and never writes to source run directories.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickletools
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, Sequence, Tuple


SCHEMA_VERSION = "dual-track-data-preparation-v1"
EDDC_SALT = "eddc-offline-xai-stage1-panel-v1|2026-09-05"
PPO_SALT = "ppo-offline-xai-stage1-panel-v1|2026-09-05"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield line_number, value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")


def hash_rank(salt: str, purpose: str, row: Mapping[str, Any]) -> Tuple[str, str]:
    identity = {
        "record_id": row.get("record_id"),
        "source_key": row.get("source_key"),
        "episode": row.get("episode"),
        "step": row.get("step"),
        "agent": row.get("agent"),
    }
    return canonical_hash([salt, purpose, identity]), str(row.get("record_id"))


def _action_text(value: Any) -> str:
    if isinstance(value, Mapping):
        for key in ("normalized_action", "action_text", "__repr__", "__type__"):
            if value.get(key):
                return str(value[key])
    return str(value or "")


def action_semantics(value: Any) -> Dict[str, str | None]:
    """Parse action identity without depending on display formatting.

    Network controls are compared by action type plus from/to endpoints. Host
    actions are compared by action type plus hostname. Brackets and repeated
    whitespace are display-only differences.
    """

    text = " ".join(_action_text(value).strip().strip("[]").split())
    action_type_match = re.search(
        r"\b(AllowTrafficZone|BlockTrafficZone|DeployDecoy|Analyse|Remove|Restore|Monitor|Sleep)\b",
        text,
        flags=re.IGNORECASE,
    )
    action_type = action_type_match.group(1) if action_type_match else (text.split(" ", 1)[0] if text else "")
    canonical_types = {
        name.lower(): name
        for name in (
            "AllowTrafficZone", "BlockTrafficZone", "DeployDecoy", "Analyse",
            "Remove", "Restore", "Monitor", "Sleep",
        )
    }
    action_type = canonical_types.get(action_type.lower(), action_type)
    source_match = re.search(r"\bfrom\s*:\s*([^\s,;\]\}]+)", text, flags=re.IGNORECASE)
    target_match = re.search(r"\bto\s*:\s*([^\s,;\]\}]+)", text, flags=re.IGNORECASE)
    host_match = re.search(r"\bhost\s*:\s*([^\s,;\]\}]+)", text, flags=re.IGNORECASE)
    hostname = host_match.group(1) if host_match else None
    if hostname is None and action_type in {"Analyse", "Remove", "Restore", "DeployDecoy"}:
        tail = text[action_type_match.end():].strip(" :") if action_type_match else ""
        hostname = tail.split()[0].strip(",;]") if tail else None
    return {
        "action_type": action_type or None,
        "source": source_match.group(1) if source_match else None,
        "target": target_match.group(1) if target_match else None,
        "hostname": hostname,
    }


def compare_action_semantics(expected: Any, observed: Any) -> Dict[str, Any]:
    left = action_semantics(expected)
    right = action_semantics(observed)
    fields = {
        field: {"expected": left[field], "observed": right[field], "match": left[field] == right[field]}
        for field in ("action_type", "source", "target", "hostname")
    }
    return {"status": "PASS" if all(item["match"] for item in fields.values()) else "FAIL", "fields": fields}


def extract_pickle_strings(path: Path) -> set[str]:
    """Read string tokens from a torch ZIP pickle without executing it."""

    with zipfile.ZipFile(path) as archive:
        pickle_names = [name for name in archive.namelist() if name.endswith("/data.pkl") or name == "data.pkl"]
        if len(pickle_names) != 1:
            raise ValueError(f"{path}: expected one data.pkl member")
        payload = archive.read(pickle_names[0])
    values: set[str] = set()
    for opcode, argument, _ in pickletools.genops(payload):
        if opcode.name in {"BINUNICODE", "SHORT_BINUNICODE", "UNICODE", "BINUNICODE8"} and isinstance(argument, str):
            values.add(argument)
    return values


def reference_status(
    source: Path,
    reference: Any,
    string_index: Mapping[str, set[str]],
    errors: Mapping[str, str],
    *,
    expected_field: str | None = None,
) -> str:
    if not isinstance(reference, Mapping):
        return "MISSING_REFERENCE"
    relative = reference.get("file")
    if not isinstance(relative, str) or not relative:
        return "MISSING_FILE"
    candidate = (Path(source) / relative).resolve()
    try:
        relative_posix = candidate.relative_to(Path(source).resolve()).as_posix()
    except ValueError:
        return "UNSAFE_FILE"
    if not candidate.is_file():
        return "MISSING_FILE"
    if relative_posix in errors:
        return "UNREADABLE_FILE"
    strings = string_index.get(relative_posix, set())
    if str(reference.get("key")) not in strings:
        return "MISSING_KEY"
    if expected_field is not None and (reference.get("field") != expected_field or expected_field not in strings):
        return "MISSING_FIELD"
    return "PASS"


def record_identity_issues(
    rows: Sequence[Mapping[str, Any]],
    expected_source_keys: set[str] | None = None,
) -> Dict[str, list[str]]:
    record_counts = Counter(str(row.get("record_id") or "") for row in rows)
    source_counts = Counter(
        f"episode={int(row['episode'])};step={int(row['step'])};agent={row['agent']}"
        for row in rows
    )
    actual = set(source_counts)
    expected = actual if expected_source_keys is None else expected_source_keys
    return {
        "duplicate_record_ids": sorted(key for key, count in record_counts.items() if not key or count > 1),
        "duplicate_source_keys": sorted(key for key, count in source_counts.items() if count > 1),
        "missing_source_keys": sorted(expected - actual),
        "foreign_source_keys": sorted(actual - expected),
    }


def inventory_files(root: Path) -> Dict[str, Dict[str, Any]]:
    root = Path(root).resolve()
    return {
        path.relative_to(root).as_posix(): {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def classify_eddc_route(pipeline_output: Mapping[str, Any], proposed_action: Any) -> str:
    decision = str(pipeline_output.get("control_decision") or pipeline_output.get("decision") or "")
    final_action = pipeline_output.get("final_action")
    original_audit = pipeline_output.get("original_action_audit") or {}
    audit_decision = str(original_audit.get("decision") or "") if isinstance(original_audit, Mapping) else ""
    if decision == "downgrade":
        return "generated_override"
    if decision == "veto" and action_semantics(final_action).get("action_type") == "Monitor":
        return "monitor_override"
    same_original = compare_action_semantics(proposed_action, final_action)["status"] == "PASS"
    if decision == "approve" and same_original and audit_decision in {"revise", "reject"}:
        return "preserve_original"
    if decision == "approve" and same_original:
        return "original_approved"
    return "unclassified"


def select_eddc_samples(rows: Sequence[Mapping[str, Any]]) -> Dict[str, list[Dict[str, Any]]]:
    eligible = [dict(row) for row in rows if row.get("formal_eligible") is True]
    by_episode: Dict[int, list[Dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_episode[int(row["episode"])].append(row)
    if set(by_episode) != set(range(5)):
        raise ValueError(f"EDDC sampling requires episodes 0..4, got {sorted(by_episode)}")

    main: list[Dict[str, Any]] = []
    for episode in range(5):
        episode_rows = by_episode[episode]
        deterministic = [row for row in episode_rows if not row.get("audit_executed")]
        audited = [row for row in episode_rows if row.get("audit_executed")]
        deterministic.sort(key=lambda row: hash_rank(EDDC_SALT, f"main:auto:{episode}", row))
        audited.sort(key=lambda row: hash_rank(EDDC_SALT, f"main:audit:{episode}", row))
        deterministic_routes = [row for row in deterministic if row.get("decision_route") == "monitor_override"]
        selected = deterministic_routes[:1]
        selected_ids = {str(row["record_id"]) for row in selected}
        selected.extend(row for row in deterministic if str(row["record_id"]) not in selected_ids and len(selected) < 4)
        if len(selected) != 4:
            raise ValueError(f"episode {episode}: deterministic/auto-approve quota shortfall")
        selected_ids = {str(row["record_id"]) for row in selected}
        for route in ("generated_override", "monitor_override", "preserve_original"):
            route_rows = [
                row for row in audited
                if row.get("decision_route") == route and str(row["record_id"]) not in selected_ids
            ]
            route_rows.sort(key=lambda row: hash_rank(EDDC_SALT, f"main:{route}:{episode}", row))
            if route_rows:
                selected.append(route_rows[0])
                selected_ids.add(str(route_rows[0]["record_id"]))
        fill = [row for row in audited if str(row["record_id"]) not in selected_ids]
        fill.sort(key=lambda row: hash_rank(EDDC_SALT, f"main:fill:{episode}", row))
        selected.extend(fill[: 20 - len(selected)])
        if len(selected) != 20 or sum(bool(row.get("audit_executed")) for row in selected) != 16:
            raise ValueError(f"episode {episode}: unable to produce 16 audited + 4 deterministic records")
        main.extend(dict(row, sample_role="main") for row in selected)

    main_ids = {str(row["record_id"]) for row in main}
    intensive: list[Dict[str, Any]] = []
    for episode in range(5):
        pool = [row for row in main if int(row["episode"]) == episode]
        pool.sort(key=lambda row: hash_rank(EDDC_SALT, f"intensive:{episode}", row))
        intensive.extend(dict(row, sample_role="intensive") for row in pool[:6])

    smoke: list[Dict[str, Any]] = []
    for episode in range(5):
        pool = [
            row for row in by_episode[episode]
            if str(row["record_id"]) not in main_ids
        ]
        pool.sort(key=lambda row: hash_rank(EDDC_SALT, f"smoke:{episode}", row))
        smoke.extend(dict(row, sample_role="smoke_engineering_only") for row in pool[:2])

    main.sort(key=lambda row: (int(row["episode"]), int(row["step"]), str(row["agent"])))
    intensive.sort(key=lambda row: (int(row["episode"]), int(row["step"]), str(row["agent"])))
    smoke.sort(key=lambda row: (int(row["episode"]), int(row["step"]), str(row["agent"])))
    _assert_sample_sets(main, intensive, smoke, 100, 30, 10)
    return {"main": main, "intensive": intensive, "smoke": smoke}


def select_ppo_samples(rows: Sequence[Mapping[str, Any]]) -> Dict[str, list[Dict[str, Any]]]:
    eligible = [dict(row) for row in rows if row.get("formal_eligible") is True]
    by_episode_agent: Dict[Tuple[int, str], list[Dict[str, Any]]] = defaultdict(list)
    episodes = sorted({int(row["episode"]) for row in eligible})
    agents = sorted({str(row["agent"]) for row in eligible})
    if episodes != list(range(10)) or len(agents) != 5:
        raise ValueError("PPO sampling requires episodes 0..9 and five agents")
    for row in eligible:
        by_episode_agent[(int(row["episode"]), str(row["agent"]))].append(row)

    main: list[Dict[str, Any]] = []
    for episode in episodes:
        for agent in agents:
            pool = by_episode_agent[(episode, agent)]
            pool.sort(key=lambda row: hash_rank(PPO_SALT, f"main:{episode}:{agent}", row))
            if len(pool) < 2:
                raise ValueError(f"episode={episode}, agent={agent}: PPO quota shortfall")
            main.extend(dict(row, sample_role="main") for row in pool[:2])
    main_ids = {str(row["record_id"]) for row in main}

    intensive: list[Dict[str, Any]] = []
    smoke: list[Dict[str, Any]] = []
    for episode in episodes:
        main_pool = [row for row in main if int(row["episode"]) == episode]
        main_pool.sort(key=lambda row: hash_rank(PPO_SALT, f"intensive:{episode}", row))
        intensive.extend(dict(row, sample_role="intensive") for row in main_pool[:3])
        smoke_pool = [
            row for row in eligible
            if int(row["episode"]) == episode and str(row["record_id"]) not in main_ids
        ]
        smoke_pool.sort(key=lambda row: hash_rank(PPO_SALT, f"smoke:{episode}", row))
        smoke.extend(dict(smoke_pool[0], sample_role="smoke_engineering_only") for _ in [0])

    main.sort(key=lambda row: (int(row["episode"]), int(row["step"]), str(row["agent"])))
    intensive.sort(key=lambda row: (int(row["episode"]), int(row["step"]), str(row["agent"])))
    smoke.sort(key=lambda row: (int(row["episode"]), int(row["step"]), str(row["agent"])))
    _assert_sample_sets(main, intensive, smoke, 100, 30, 10)
    return {"main": main, "intensive": intensive, "smoke": smoke}


def _assert_sample_sets(
    main: Sequence[Mapping[str, Any]],
    intensive: Sequence[Mapping[str, Any]],
    smoke: Sequence[Mapping[str, Any]],
    main_count: int,
    intensive_count: int,
    smoke_count: int,
) -> None:
    if (len(main), len(intensive), len(smoke)) != (main_count, intensive_count, smoke_count):
        raise AssertionError("sample sizes do not match the frozen design")
    main_ids = {str(row["record_id"]) for row in main}
    intensive_ids = {str(row["record_id"]) for row in intensive}
    smoke_ids = {str(row["record_id"]) for row in smoke}
    if len(main_ids) != len(main) or len(intensive_ids) != len(intensive) or len(smoke_ids) != len(smoke):
        raise AssertionError("sample contains duplicate record IDs")
    if not intensive_ids <= main_ids:
        raise AssertionError("intensive must be a subset of main")
    if main_ids & smoke_ids:
        raise AssertionError("smoke must be disjoint from main")


def finite_probability(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and 0.0 <= float(value) <= 1.0


def ppo_public_row(row: Mapping[str, Any], action_text: str) -> Dict[str, Any]:
    """Return the current-state-only record exposed to later explainers."""

    allowed = (
        "record_id", "episode", "episode_seed", "step", "agent", "mission_phase",
        "action_id", "action_type", "selected_action_prob", "selected_action_log_prob",
        "policy_entropy", "top_k_action_ids", "top_k_action_probs", "state_tensor_file",
        "state_tensor_key", "model_obs_ref", "model_obs_hash", "action_mask_ref",
        "action_probs_ref", "selected_action_prob_ref", "selected_action_log_prob_ref",
        "policy_entropy_ref",
    )
    output = {key: row.get(key) for key in allowed}
    output.update({
        "schema_version": SCHEMA_VERSION,
        "source_key": f"episode={int(row['episode'])};step={int(row['step'])};agent={row['agent']}",
        "action_text": action_text,
        "input_status": "COMPLETE",
        "result_status": "CAPTURED",
        "formal_eligible": True,
        "exclusion_reason": None,
        "reward_exposed": False,
        "future_observation_exposed": False,
        "global_context_exposed": False,
        "other_agent_information_exposed": False,
        "simulator_hidden_truth_exposed": False,
    })
    return output


def distributions(rows: Sequence[Mapping[str, Any]], field: str) -> Dict[str, int]:
    return dict(sorted(Counter(str(row.get(field)) for row in rows).items()))
