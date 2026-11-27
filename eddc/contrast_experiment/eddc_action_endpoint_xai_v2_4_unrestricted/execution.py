"""Execution and read-only validation orchestration."""
from __future__ import annotations

import copy
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from eddc_action_endpoint_xai import engine_v2_3 as frozen_engine
from eddc_fixed_decision_xai import cli_v2_1_2 as legacy_cli

from . import budget, endpoint_runner, endpoint_validation, panel, panel_validation
from .common import (
    HERE,
    ROOT,
    RUN_MODES,
    VERSION,
    WARNING,
    GateError,
    assert_fresh,
    binding,
    digest,
    file_hashes,
    guard,
    load,
    mode_for_output,
    output_for,
    read_objects,
    run_id_for_output,
    read_objects,
    write,
)
from .preparation import prepare_endpoint, prepare_panel


def safe_directory(path, root=ROOT):
    root = Path(root).resolve()
    candidate = Path(path)
    candidate = candidate if candidate.is_absolute() else root / candidate
    resolved = candidate.resolve(strict=True)
    if resolved == root or root not in resolved.parents:
        raise ValueError("SOURCE_DIRECTORY_OUTSIDE_ROOT")
    if resolved.is_symlink() or not resolved.is_dir():
        raise ValueError("SOURCE_REGULAR_DIRECTORY_REQUIRED")
    return resolved


def safe_file(path, root=ROOT):
    root = Path(root).resolve()
    candidate = Path(path)
    candidate = candidate if candidate.is_absolute() else root / candidate
    resolved = candidate.resolve(strict=True)
    if resolved == root or root not in resolved.parents:
        raise ValueError("SOURCE_FILE_OUTSIDE_ROOT")
    if resolved.is_symlink() or not resolved.is_file():
        raise ValueError("SOURCE_REGULAR_FILE_REQUIRED")
    return resolved


def real_factories():
    protocol_path = ROOT / legacy_cli.CONFIG.relative_to(legacy_cli.ROOT)
    protocol = load(safe_file(protocol_path))
    pipeline_factory, posthoc_factory = frozen_engine.v22.parameters.real_factories(
        ROOT, protocol
    )
    return (
        budget.adapt_pipeline_factory(pipeline_factory),
        budget.adapt_backend_factory(posthoc_factory),
        load(safe_file(ROOT / protocol["posthoc_prompt"])),
    )


def run_one(mode, output=None, factories=None, mock_only=False):
    if mode not in RUN_MODES:
        raise ValueError("UNRESTRICTED_EXECUTION_MODE_REQUIRED")
    if not mock_only and not os.environ.get("OPENAI_API_KEY"):
        raise GateError("CREDENTIAL_UNAVAILABLE", {"credential_available": False})
    output = output_for(mode, ROOT) if output is None else guard(output, ROOT, mode)
    assert_fresh(output)
    run_id = run_id_for_output(output, mode)
    pipeline_factory, posthoc_factory, prompt = factories or real_factories()
    if mode == "endpoint-exploratory":
        prepared = prepare_endpoint(run_id, ROOT, mock_only)
        manifest = endpoint_runner.execute(
            output,
            prepared["records"],
            prepared["certificates"],
            prepared["historical_retention_certificates"],
            prepared["identity"],
            pipeline_factory,
            posthoc_factory,
            prompt,
            {},
        )
        report, metrics = endpoint_validation.evaluate(
            output,
            prepared["records"],
            prepared["certificates"],
            prepared["historical_retention_certificates"],
            prepared["identity"],
            {},
        )
    else:
        prepared = prepare_panel(run_id, ROOT, mock_only)
        manifest = panel.execute(
            output,
            prepared["records"],
            prepared["historical_source_certificates"],
            prepared["identity"],
            pipeline_factory,
        )
        report, metrics = panel_validation.evaluate(
            output,
            prepared["records"],
            prepared["historical_source_certificates"],
            prepared["identity"],
        )
    report.update(
        execution_profile="offline-main",
        run_id=run_id,
        output_directory=output.relative_to(ROOT).as_posix(),
        run_manifest_status=manifest.get("run_status"),
        global_budget=budget.audit_global_budget(ROOT, force=True),
        formal_allowed=True,
        warning=WARNING,
    )
    report.pop("validation_hash", None)
    report["validation_hash"] = digest(report)
    write(output / "offline_validation.json", report)
    return report, output


def actual_api_called(output):
    if output is None or not Path(output).is_dir():
        return False
    for path in Path(output).glob("*attempts.jsonl"):
        if path.is_file() and any(
            row.get("event") == "api_attempt_started"
            for row in read_objects(path)
        ):
            return True
    return False


def validate_saved(input_dir, audit=False):
    input_dir = safe_directory(input_dir)
    mode = mode_for_output(input_dir, ROOT)
    before = file_hashes(input_dir)
    identity = load(safe_file(input_dir / "run_identity.json"))
    if identity.get("mode") != mode or identity.get("warning") != WARNING:
        raise GateError("UNRESTRICTED_RUN_IDENTITY_REQUIRED")
    if identity.get("binding") != binding(ROOT):
        raise GateError("IMPLEMENTATION_BINDING_CHANGED")
    if mode == "endpoint-exploratory":
        prepared = prepare_endpoint(
            identity["run_id"], ROOT, identity.get("mock_only", False)
        )
        function = endpoint_validation.audit_run if audit else endpoint_validation.evaluate
        report, metrics = function(
            input_dir,
            prepared["records"],
            prepared["certificates"],
            prepared["historical_retention_certificates"],
            identity,
            {},
        )
    else:
        prepared = prepare_panel(
            identity["run_id"], ROOT, identity.get("mock_only", False)
        )
        function = panel_validation.audit_run if audit else panel_validation.evaluate
        report, metrics = function(
            input_dir,
            prepared["records"],
            prepared["historical_source_certificates"],
            identity,
        )
    report.update(
        execution_profile="offline-main",
        source_files_unchanged=before == file_hashes(input_dir),
        run_budget_audit=budget.audit_run_budget(input_dir, identity, root=ROOT),
        global_budget=budget.audit_global_budget(ROOT, force=True),
        formal_allowed=True,
        warning=WARNING,
    )
    report.pop("validation_hash", None)
    report["validation_hash"] = digest(report)
    return report, metrics


def save_audit(parent, report, metrics=None):
    parent = Path(parent).resolve()
    if (
        parent == ROOT
        or ROOT not in parent.parents
        or parent == ROOT / "runs"
        or ROOT / "runs" in parent.parents
    ):
        raise ValueError("AUDIT_OUTPUT_MUST_BE_OUTSIDE_RUNS")
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_")
    destination = parent / (name + uuid4().hex[:8])
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(report, report_directory=destination.relative_to(ROOT).as_posix())
    report.pop("validation_hash", None)
    report["validation_hash"] = digest(report)
    write(destination / "validation.json", report)
    if metrics is not None:
        write(destination / "metrics.json", metrics)
    return report

