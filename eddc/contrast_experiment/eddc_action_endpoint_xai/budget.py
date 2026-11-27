"""Fail-closed cumulative accounting across every authorized v2.3 identity."""
from __future__ import annotations

import re
from pathlib import Path

from .common import PREFIX, ROOT, VERSION, digest, load, read_objects

CAPS = {
    "backend-preflight": {"api_attempts": 4, "total_tokens": None},
    "smoke": {"api_attempts": 240, "total_tokens": 10_000_000},
    "exploratory": {"api_attempts": 6000, "total_tokens": 10_000_000},
}
MAX_IMPLEMENTATION_IDENTITIES = 2
MAX_PREFLIGHT_ATTEMPTS_PER_IMPLEMENTATION = 2
RUN_NAME = re.compile(
    r"^eddc_v1_2_1_action_endpoint_xai_"
    r"(?P<stage>reference_audit|dry_run|backend_preflight|smoke|exploratory)_v2_3"
    r"(?:_rev2)?$"
)


def _validated_binding_hash(bound: dict) -> str:
    protocol = bound.get("protocol") if isinstance(bound, dict) else None
    required_maps = (
        "implementation_hashes",
        "reused_dependency_hashes",
        "live_eddc_runtime_hashes",
        "live_config_input_hashes",
    )
    if (
        not isinstance(bound, dict)
        or bound.get("version") != VERSION
        or not isinstance(protocol, dict)
        or protocol.get("max_implementation_versions") != MAX_IMPLEMENTATION_IDENTITIES
        or not isinstance(bound.get("original_backend"), dict)
        or any(not isinstance(bound.get(key), dict) or not bound.get(key) for key in required_maps)
    ):
        raise ValueError("IMPLEMENTATION_BINDING_INVALID")
    return digest(bound)


def _relative(root: Path, path: Path) -> str:
    root = Path(root).resolve()
    resolved = Path(path).resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError("BUDGET_PATH_OUTSIDE_ROOT")
    return resolved.relative_to(root).as_posix()


def _stage_and_binding(directory: Path, root: Path) -> tuple[str, dict | None]:
    match = RUN_NAME.fullmatch(directory.name)
    if not match:
        raise ValueError("UNRECOGNIZED_V2_3_RUN_DIRECTORY")
    stage = match.group("stage").replace("_", "-")
    expected_revision = "rev2" if directory.name.endswith("_rev2") else "base"
    identity_path = directory / "run_identity.json"
    receipt_path = directory / "backend_preflight_receipt.json"
    binding = None
    if stage == "backend-preflight":
        if receipt_path.is_file():
            receipt = load(receipt_path)
            if (
                receipt.get("version") != VERSION
                or receipt.get("implementation_revision") != expected_revision
                or not isinstance(receipt.get("binding"), dict)
            ):
                raise ValueError("PREFLIGHT_BUDGET_IDENTITY_INVALID")
            binding = receipt["binding"]
    elif identity_path.is_file():
        identity = load(identity_path)
        expected_selection = "smoke" if stage in {"reference-audit", "dry-run"} else stage
        if (
            identity.get("version") != VERSION
            or identity.get("mode") != stage
            or identity.get("selection_mode") != expected_selection
            or identity.get("implementation_revision") != expected_revision
            or identity.get("mock_only") is not False
            or identity.get("formal_allowed") is not False
            or not isinstance(identity.get("binding"), dict)
        ):
            raise ValueError("RUN_BUDGET_IDENTITY_INVALID")
        binding = identity["binding"]
    return stage, binding


def _audit_ledger(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError("ATTEMPT_LEDGER_REGULAR_FILE_REQUIRED")
    ledger = read_objects(path)
    started = [row for row in ledger if row.get("event") == "api_attempt_started"]
    usage = [row for row in ledger if row.get("event") == "api_usage"]

    def attempt_ids(items):
        values = [row.get("global_api_attempt") for row in items]
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
            raise ValueError("ATTEMPT_ID_INVALID")
        return values

    started_ids = attempt_ids(started)
    usage_ids = attempt_ids(usage)
    if len(set(started_ids)) != len(started_ids) or started_ids != list(range(1, len(started_ids) + 1)):
        raise ValueError("DUPLICATE_OR_NONSEQUENTIAL_API_ATTEMPT")
    if len(set(usage_ids)) != len(usage_ids) or sorted(usage_ids) != started_ids:
        raise ValueError("API_USAGE_ATTEMPT_MISMATCH")
    usage_complete = all(row.get("usage_status") == "RECORDED" for row in usage)
    prompt = completion = 0
    for row in usage:
        values = (row.get("prompt_tokens"), row.get("completion_tokens"))
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
            usage_complete = False
            continue
        prompt += values[0]
        completion += values[1]
    return {
        "api_attempts": len(started),
        "usage_rows": len(usage),
        "usage_complete": usage_complete and len(usage) == len(started),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
    }


def usage_before(
    stage: str,
    root: Path = ROOT,
    exclude: Path | None = None,
    candidate_binding: dict | None = None,
) -> dict:
    if stage not in CAPS:
        raise ValueError("UNKNOWN_BUDGET_STAGE")
    root = Path(root).resolve()
    prefix = (root / PREFIX).resolve()
    if root not in prefix.parents:
        raise ValueError("BUDGET_PREFIX_OUTSIDE_ROOT")
    exclude = Path(exclude).resolve() if exclude is not None else None
    if exclude is not None and exclude.exists():
        raise ValueError("BUDGET_EXCLUSION_MUST_NOT_EXIST")
    attempts = prompt = completion = 0
    sources = []
    usage_complete = True
    implementation_hashes = set()
    attempts_by_implementation = {}
    for directory in sorted(prefix.glob("eddc_v1_2_1_action_endpoint_xai_*")):
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("RUN_DIRECTORY_REGULAR_DIRECTORY_REQUIRED")
        directory_stage, bound = _stage_and_binding(directory, root)
        ledgers = sorted(directory.glob("*attempts.jsonl"))
        if not ledgers:
            continue
        expected_names = (
            {"eddc_pipeline_attempts.jsonl", "posthoc_attempts.jsonl"}
            if directory_stage == "backend-preflight"
            else {"attempts.jsonl"}
        )
        if {path.name for path in ledgers} - expected_names:
            raise ValueError("UNRECOGNIZED_ATTEMPT_LEDGER")
        if bound is None:
            raise ValueError("ATTEMPT_LEDGER_WITHOUT_IDENTITY")
        bound_hash = _validated_binding_hash(bound)
        directory_attempts = 0
        for path in ledgers:
            audited = _audit_ledger(path)
            directory_attempts += audited["api_attempts"]
            if directory_stage == stage:
                attempts += audited["api_attempts"]
                prompt += audited["prompt_tokens"]
                completion += audited["completion_tokens"]
                usage_complete = usage_complete and audited["usage_complete"]
                sources.append({
                    "path": _relative(root, path),
                    "binding_hash": bound_hash,
                    **audited,
                })
                attempts_by_implementation[bound_hash] = (
                    attempts_by_implementation.get(bound_hash, 0) + audited["api_attempts"]
                )
        if directory_attempts:
            implementation_hashes.add(bound_hash)
    if candidate_binding is not None:
        implementation_hashes.add(_validated_binding_hash(candidate_binding))
    if len(implementation_hashes) > MAX_IMPLEMENTATION_IDENTITIES:
        raise ValueError("IMPLEMENTATION_IDENTITY_LIMIT_EXCEEDED")
    return {
        "stage": stage,
        "api_attempts": attempts,
        "prompt_tokens": prompt if usage_complete else None,
        "completion_tokens": completion if usage_complete else None,
        "total_tokens": prompt + completion if usage_complete else None,
        "usage_complete": usage_complete,
        "sources": sources,
        "implementation_identity_hashes": sorted(implementation_hashes),
        "implementation_identity_count": len(implementation_hashes),
        "api_attempts_by_implementation": dict(sorted(attempts_by_implementation.items())),
        "max_implementation_identities": MAX_IMPLEMENTATION_IDENTITIES,
    }


def authorize(
    stage: str,
    requested_attempts: int,
    requested_tokens: int | None,
    root: Path = ROOT,
    output: Path | None = None,
    candidate_binding: dict | None = None,
) -> dict:
    if isinstance(requested_attempts, bool) or not isinstance(requested_attempts, int):
        raise ValueError("CUMULATIVE_API_BUDGET_INVALID")
    if requested_tokens is not None and (
        isinstance(requested_tokens, bool) or not isinstance(requested_tokens, int)
    ):
        raise ValueError("CUMULATIVE_TOKEN_BUDGET_INVALID")
    before = usage_before(stage, root, output, candidate_binding)
    cap = CAPS[stage]
    if not before["usage_complete"]:
        raise ValueError("CUMULATIVE_USAGE_UNVERIFIABLE")
    remaining_attempts = cap["api_attempts"] - before["api_attempts"]
    if requested_attempts <= 0 or requested_attempts > remaining_attempts:
        raise ValueError("CUMULATIVE_API_BUDGET_EXCEEDED")
    candidate_hash = digest(candidate_binding) if candidate_binding is not None else None
    if (
        stage == "backend-preflight"
        and before["api_attempts_by_implementation"].get(candidate_hash, 0) + requested_attempts
        > MAX_PREFLIGHT_ATTEMPTS_PER_IMPLEMENTATION
    ):
        raise ValueError("IMPLEMENTATION_PREFLIGHT_BUDGET_EXCEEDED")
    remaining_tokens = None
    if cap["total_tokens"] is not None:
        remaining_tokens = cap["total_tokens"] - int(before["total_tokens"])
        if requested_tokens is None or requested_tokens <= 0 or requested_tokens > remaining_tokens:
            raise ValueError("CUMULATIVE_TOKEN_BUDGET_EXCEEDED")
    return {
        "stage": stage,
        "caps": cap,
        "used_before": before,
        "authorized_this_run": {
            "api_attempts": requested_attempts,
            "total_tokens": requested_tokens,
            "binding_hash": candidate_hash,
        },
        "remaining_before_run": {
            "api_attempts": remaining_attempts,
            "total_tokens": remaining_tokens,
        },
    }
