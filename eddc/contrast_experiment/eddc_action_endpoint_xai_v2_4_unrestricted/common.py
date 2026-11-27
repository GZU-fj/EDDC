"""Identity and non-overwriting paths for the v2.4 offline-main runner."""
from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from eddc_fixed_decision_xai import core
from eddc_fixed_decision_xai import cli_v2_1_2 as legacy
from eddc_action_endpoint_xai import common as parent_v23

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
VERSION = "v2.4"
TRACK = "posthoc_action_endpoint_and_main100_completion"
ANALYSIS_CONTRACT = "v2.3-frozen"
CHANGE_CLASS = "offline-main-direct-main"
ATTEMPT_GUARD_ADAPTER = "ABSOLUTE_CNY_ONLY_CONTINUING_LEDGER"
REFERENCE_RULE = "accepted-explicit-reference-subset-v2.2"
ENDPOINT_RULE = "verified-final-action-endpoint-v2.3"
WARNING = "OFFLINE_MAIN_ACTION_ENDPOINT_ONLY"
SCRIPT = Path(
    "eddc/scripts/running_script/cage4_experiment/"
    "run_eddc_v1_2_1_action_endpoint_xai_v2_4_unrestricted.sh"
)
PROTOCOL_RELATIVE = Path(
    "eddc/contrast_experiment/eddc_action_endpoint_xai_v2_4_unrestricted/"
    "protocol_config_v2_4_unrestricted.json"
)
PROTOCOL = ROOT / PROTOCOL_RELATIVE
PREFIX = Path("runs/contrast_experiment")
RUN_MODES = ("endpoint-exploratory", "panel-main100")
CLI_MODES = (*RUN_MODES, "direct-main", "validate", "audit-run")
OUTPUT_PREFIXES = {
    "endpoint-exploratory": (
        "eddc_v1_2_1_action_endpoint_xai_endpoint_exploratory_"
        "v2_4_offline_main_"
    ),
    "panel-main100": (
        "eddc_v1_2_1_action_endpoint_xai_panel_main100_"
        "v2_4_offline_main_"
    ),
}
RUN_ID_PATTERN = re.compile(r"\d{8}T\d{12}Z_[0-9a-f]{8}")

digest = core.canonical_hash
load = legacy.load
write = core.write_json
rows = core.read_jsonl


def _inside_root(root: Path, path: Path) -> Path:
    root = Path(root).resolve()
    candidate = Path(path)
    candidate = candidate if candidate.is_absolute() else root / candidate
    resolved = candidate.resolve(strict=True)
    if resolved == root or root not in resolved.parents:
        raise ValueError("BINDING_PATH_OUTSIDE_ROOT")
    if resolved.is_symlink() or not resolved.is_file():
        raise ValueError("BINDING_REGULAR_FILE_REQUIRED")
    return resolved


def _hash_map(root: Path, paths) -> dict[str, str]:
    root = Path(root).resolve()
    resolved = sorted({_inside_root(root, path) for path in paths})
    return {
        path.relative_to(root).as_posix(): core.sha256_file(path)
        for path in resolved
    }


def binding(root: Path = ROOT) -> dict:
    """Bind live code/config without consulting any run, receipt, or ledger."""
    root = Path(root).resolve()
    module = root / "eddc/contrast_experiment/eddc_action_endpoint_xai_v2_4_unrestricted"
    implementation_files = [
        *module.glob("*.py"),
        *module.glob("*.json"),
        root / SCRIPT,
    ]
    parent = parent_v23.binding(root)
    return {
        "version": VERSION,
        "execution_profile": "offline-main",
        "track": TRACK,
        "analysis_contract": ANALYSIS_CONTRACT,
        "change_class": CHANGE_CLASS,
        "attempt_guard_adapter": ATTEMPT_GUARD_ADAPTER,
        "reference_rule": REFERENCE_RULE,
        "endpoint_rule": ENDPOINT_RULE,
        "warning": WARNING,
        "implementation_hashes": _hash_map(root, implementation_files),
        "parent_v2_3_binding": parent,
        "original_backend": copy.deepcopy(parent["original_backend"]),
        "protocol_hash": core.sha256_file(_inside_root(root, PROTOCOL_RELATIVE)),
        "protocol": load(_inside_root(root, PROTOCOL_RELATIVE)),
        "preflight_receipt_consulted": False,
        "prior_run_ledger_consulted": False,
        "formal_allowed": True,
    }


def make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_") + uuid4().hex[:8]


def output_for(mode: str, root: Path = ROOT) -> Path:
    if mode not in RUN_MODES:
        raise ValueError("UNRESTRICTED_EXECUTION_MODE_REQUIRED")
    root = Path(root).resolve()
    while True:
        candidate = root / PREFIX / (OUTPUT_PREFIXES[mode] + make_run_id())
        if not candidate.exists():
            return candidate


def guard(output: Path, root: Path = ROOT, expected_stage: str | None = None) -> Path:
    root = Path(root).resolve()
    output = Path(output).resolve()
    expected_parent = (root / PREFIX).resolve()
    if output.parent != expected_parent:
        raise ValueError("UNRESTRICTED_OUTPUT_PARENT_REQUIRED")
    matches = [
        mode for mode, prefix in OUTPUT_PREFIXES.items()
        if output.name.startswith(prefix)
        and RUN_ID_PATTERN.fullmatch(output.name[len(prefix):])
    ]
    if len(matches) != 1:
        raise ValueError("UNRESTRICTED_UNIQUE_UTC_OUTPUT_REQUIRED")
    if expected_stage is not None and matches[0] != expected_stage:
        raise ValueError("UNRESTRICTED_OUTPUT_STAGE_MISMATCH")
    return output


def mode_for_output(output: Path, root: Path = ROOT) -> str:
    output = guard(output, root)
    for mode, prefix in OUTPUT_PREFIXES.items():
        if output.name.startswith(prefix):
            return mode
    raise ValueError("UNRESTRICTED_OUTPUT_MODE_UNKNOWN")


def run_id_for_output(output: Path, mode: str) -> str:
    output = guard(output, ROOT, mode)
    return output.name[len(OUTPUT_PREFIXES[mode]):]


def read_objects(path: Path) -> list[dict]:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("MISSING_REGULAR_JSONL")
    result = rows(path)
    if not all(isinstance(row, dict) for row in result):
        raise ValueError("JSONL_OBJECT_REQUIRED")
    return result


def file_hashes(directory: Path) -> dict[str, str]:
    directory = Path(directory)
    return {
        path.relative_to(directory).as_posix(): core.sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }


def assert_fresh(output: Path) -> None:
    if Path(output).exists():
        raise FileExistsError("OVERWRITE_AND_RESUME_FORBIDDEN")


class GateError(ValueError):
    def __init__(self, code: str, details: dict | None = None):
        super().__init__(code)
        self.code = code
        self.details = details or {}


def error_report(exc: BaseException, internal: bool = False) -> dict:
    code = getattr(exc, "code", str(exc))
    if not re.fullmatch(r"[A-Z][A-Z0-9_]+", str(code)):
        code = "INPUT_OR_GATE_ERROR"
    report = {
        "version": VERSION,
        "execution_profile": "offline-main",
        "warning": WARNING,
        "status": "FAIL",
        "exit_code": 3 if internal else 2,
        "error_type": type(exc).__name__,
        "error_code": "INTERNAL_ERROR" if internal else code,
        "formal_allowed": True,
        "API_called": False,
    }
    if isinstance(exc, GateError):
        report["gate_details"] = copy.deepcopy(exc.details)
    return report


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

