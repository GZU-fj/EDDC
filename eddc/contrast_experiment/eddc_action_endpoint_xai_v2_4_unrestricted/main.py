#!/usr/bin/env python3
"""CLI for EDDC v2.4 offline-main direct execution."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

from eddc_action_endpoint_xai import engine_v2_3 as frozen_engine
from eddc_fixed_decision_xai.network_denied import deny_network

from . import budget
from .common import (
    CLI_MODES,
    HERE,
    ROOT,
    RUN_MODES,
    VERSION,
    WARNING,
    error_report,
)
from .execution import actual_api_called, run_one, save_audit, validate_saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=CLI_MODES)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)
    outputs = []
    report = None
    real = args.mode in {*RUN_MODES, "direct-main"}
    with contextlib.nullcontext() if real else deny_network():
        try:
            if args.mode in RUN_MODES:
                report, output = run_one(args.mode)
                outputs.append(output)
            elif args.mode == "direct-main":
                endpoint_report, endpoint_output = run_one("endpoint-exploratory")
                outputs.append(endpoint_output)
                if budget.audit_global_budget(ROOT, force=True)["remaining_cny"] <= 0:
                    raise frozen_engine.old.BudgetStopped("absolute_cny_limit")
                panel_report, panel_output = run_one("panel-main100")
                outputs.append(panel_output)
                success = (
                    endpoint_report.get("status") == "PASS"
                    and panel_report.get("status") == "PASS"
                )
                report = {
                    "version": VERSION,
                    "execution_profile": "offline-main",
                    "mode": "direct-main",
                    "status": "PASS" if success else "COMPLETED_WITH_FAILURES",
                    "exit_code": 0 if success else 2,
                    "endpoint": endpoint_report,
                    "panel": panel_report,
                    "output_directories": [
                        path.relative_to(ROOT).as_posix() for path in outputs
                    ],
                    "global_budget": budget.audit_global_budget(ROOT, force=True),
                    "formal_allowed": True,
                    "warning": WARNING,
                }
            else:
                if args.input_dir is None:
                    raise ValueError("VALIDATION_INPUT_DIR_REQUIRED")
                report, metrics = validate_saved(
                    ROOT / args.input_dir, args.mode == "audit-run"
                )
                report = save_audit(
                    args.report_dir or HERE / "artifacts/audits", report, metrics
                )
            if report is None:
                raise RuntimeError("REPORT_NOT_CREATED")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            frozen_engine.old.BudgetStopped,
        ) as exc:
            report = error_report(exc)
            report["API_called"] = any(actual_api_called(path) for path in outputs)
            report["output_directories"] = [
                path.relative_to(ROOT).as_posix() for path in outputs
            ]
            report["global_budget"] = budget.audit_global_budget(ROOT, force=True)
            report["warning"] = WARNING
        except Exception as exc:
            report = error_report(exc, True)
            report["API_called"] = any(actual_api_called(path) for path in outputs)
            report["warning"] = WARNING
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return int(report.get("exit_code", 2))


if __name__ == "__main__":
    raise SystemExit(main())

