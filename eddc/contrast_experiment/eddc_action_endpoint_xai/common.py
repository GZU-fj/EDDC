"""Identity, paths, and immutable bindings for the independent v2.3 package."""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from eddc_fixed_decision_xai import core, cli_v2_1_2 as legacy

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
VERSION = "v2.3"
TRACK = "posthoc_action_endpoint_exploratory"
REFERENCE_RULE = "accepted-explicit-reference-subset-v2.2"
ENDPOINT_RULE = "verified-final-action-endpoint-v2.3"
SCRIPT = Path("eddc/scripts/running_script/cage4_experiment/run_eddc_v1_2_1_action_endpoint_xai_v2_3.sh")
PROTOCOL_RELATIVE = Path("eddc/contrast_experiment/eddc_action_endpoint_xai/protocol_config_v2_3.json")
PROTOCOL = ROOT / PROTOCOL_RELATIVE
PREFIX = Path("runs/contrast_experiment")
OUTPUTS = {
    mode: PREFIX / (
        "eddc_v1_2_1_action_endpoint_xai_" + mode.replace("-", "_") + "_v2_3"
    )
    for mode in ("reference-audit", "dry-run", "backend-preflight", "smoke", "exploratory")
}

digest = core.canonical_hash
load = legacy.load
write = core.write_json
rows = core.read_jsonl


def _inside_root(root: Path, path: Path) -> Path:
    """Resolve a required regular file without allowing a root escape."""
    root = Path(root).resolve()
    candidate = Path(path)
    candidate = candidate if candidate.is_absolute() else root / candidate
    resolved = candidate.resolve(strict=True)
    if resolved == root or root not in resolved.parents:
        raise ValueError("BINDING_PATH_OUTSIDE_ROOT")
    if not resolved.is_file():
        raise ValueError("BINDING_REGULAR_FILE_REQUIRED")
    return resolved


def _hash_map(root: Path, paths) -> dict[str, str]:
    root = Path(root).resolve()
    resolved = sorted({_inside_root(root, path) for path in paths})
    return {
        path.relative_to(root).as_posix(): core.sha256_file(path)
        for path in resolved
    }


def _online_inputs(root: Path, protocol: dict) -> tuple[Path, list[Path]]:
    """Resolve the exact config, prompt and action-semantics inputs used by EDDC."""
    root = Path(root).resolve()
    online_path = _inside_root(root, protocol["online_config"])
    online = yaml.safe_load(online_path.read_text(encoding="utf-8"))
    if not isinstance(online, dict):
        raise ValueError("ONLINE_CONFIG_OBJECT_REQUIRED")
    referenced = []
    for raw in (online.get("prompts") or {}).values():
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("PROMPT_PATH_REQUIRED")
        referenced.append(_inside_root(root, online_path.parent / raw))
    semantics = online.get("action_semantics") or {}
    if semantics.get("enabled"):
        raw = semantics.get("path")
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("ACTION_SEMANTICS_PATH_REQUIRED")
        referenced.append(_inside_root(root, online_path.parent / raw))
    return online_path, referenced


def binding(root: Path = ROOT) -> dict:
    """Bind new code, reused logic, and all live EDDC runtime/config inputs."""
    root = Path(root).resolve()
    protocol_path = _inside_root(root, legacy.CONFIG.relative_to(legacy.ROOT))
    protocol = load(protocol_path)
    v23_protocol_path = _inside_root(root, PROTOCOL_RELATIVE)
    module = root / "eddc/contrast_experiment/eddc_action_endpoint_xai"
    new_files = [*module.glob("*.py"), *module.glob("*.json"), root / SCRIPT]
    reused_native = root / "eddc/contrast_experiment/eddc_native_reference_xai"
    reused_fixed = root / "eddc/contrast_experiment/eddc_fixed_decision_xai"
    reused_files = [
        *reused_native.glob("*.py"),
        *reused_native.glob("*.json"),
        *reused_fixed.glob("*.py"),
        *reused_fixed.glob("*.json"),
        root / "eddc/contrast_experiment/data_preparation/core.py",
        root / "eddc/contrast_experiment/data_preparation/__init__.py",
    ]
    runtime_files = list((root / "eddc/eddc").glob("*.py"))
    online_path, online_references = _online_inputs(root, protocol)
    live_inputs = [online_path, *online_references]
    return {
        "version": VERSION,
        "track": TRACK,
        "reference_rule": REFERENCE_RULE,
        "endpoint_rule": ENDPOINT_RULE,
        "post_hoc_protocol_revision": True,
        "original_backend": legacy.backend_binding(root, protocol),
        "implementation_hashes": _hash_map(root, new_files),
        "reused_dependency_hashes": _hash_map(root, reused_files),
        "live_eddc_runtime_hashes": _hash_map(root, runtime_files),
        "live_config_input_hashes": _hash_map(root, live_inputs),
        "protocol_hash": core.sha256_file(v23_protocol_path),
        "protocol": load(v23_protocol_path),
    }


def guard(
    output: Path, root: Path = ROOT, expected_stage: str | None = None
) -> Path:
    output = Path(output).resolve()
    expected_parent = (root / PREFIX).resolve()
    allowed = re.fullmatch(
        r"eddc_v1_2_1_action_endpoint_xai_"
        r"(?:reference_audit|dry_run|backend_preflight|smoke|exploratory)_v2_3"
        r"(?:_rev2)?",
        output.name,
    )
    if output.parent != expected_parent or allowed is None:
        raise ValueError("INDEPENDENT_V2_3_OUTPUT_REQUIRED")
    if expected_stage is not None:
        if expected_stage not in OUTPUTS:
            raise ValueError("UNKNOWN_V2_3_OUTPUT_STAGE")
        expected_name = OUTPUTS[expected_stage].name
        if output.name.endswith("_rev2"):
            expected_name += "_rev2"
        if output.name != expected_name:
            raise ValueError("V2_3_OUTPUT_STAGE_MISMATCH")
    return output


def read_objects(path: Path) -> list[dict]:
    if not Path(path).is_file():
        raise ValueError("MISSING_JSONL")
    result = rows(path)
    if not all(isinstance(row, dict) for row in result):
        raise ValueError("JSONL_OBJECT_REQUIRED")
    return result


def file_hashes(directory: Path) -> dict[str, str]:
    directory = Path(directory)
    return {
        path.relative_to(directory).as_posix(): core.sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def assert_fresh(output: Path) -> None:
    if Path(output).exists():
        raise FileExistsError("OVERWRITE_AND_RESUME_FORBIDDEN")


class GateError(ValueError):
    def __init__(self, code: str, details: dict | None = None):
        super().__init__(code)
        self.code = code
        self.details = details or {}


def error_report(exc: Exception, internal: bool = False) -> dict:
    code = getattr(exc, "code", str(exc))
    if not re.fullmatch(r"[A-Z][A-Z0-9_]+", str(code)):
        code = "INPUT_OR_GATE_ERROR"
    report = {
        "version": VERSION,
        "status": "FAIL",
        "exit_code": 3 if internal else 2,
        "error_type": type(exc).__name__,
        "error_code": "INTERNAL_ERROR" if internal else code,
        "formal_allowed": False,
        "API_called": False,
    }
    if isinstance(exc, GateError):
        report["gate_details"] = exc.details
    return report
