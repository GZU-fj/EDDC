"""Preparation, single-method runs and separate scoring. Models are opt-in."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifacts import file_hash, new_directory, read_jsonl, write_json, write_jsonl
from .contracts import digest, validate_input
from .splits import freeze_splits
from .api_cli import add_api_options, apply_api_options


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser("freeze-splits", help="partition already-normalized inputs")
    split.add_argument("--inputs", type=Path, required=True)
    split.add_argument("--assignment", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)
    prep = sub.add_parser("prepare-fullf", help="project saved Full-F JSON; no model loading")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--episode-namespace", required=True)
    prep.add_argument("--output", type=Path, required=True)
    auditing = sub.add_parser("audit-panel", help="freeze split and seven-method eligibility accounting")
    auditing.add_argument("--panel", type=Path, required=True)
    auditing.add_argument("--output", type=Path, required=True)
    auditing.add_argument("--max-records", type=int, default=100)
    fitting = sub.add_parser("fit-tree", help="future authorized custom DT fit; no defense training")
    fitting.add_argument("--panel", type=Path, required=True)
    fitting.add_argument("--config", type=Path, required=True)
    fitting.add_argument("--output", type=Path, required=True)
    running = sub.add_parser("run", help="one method on a fixed shared panel")
    running.add_argument("--panel", type=Path, required=True)
    running.add_argument("--config", type=Path, required=True)
    running.add_argument("--output", type=Path, required=True)
    running.add_argument("--allow-model-execution", action="store_true")
    running.add_argument("--model-path", type=Path)
    running.add_argument("--base-model-path", type=Path)
    running.add_argument("--weights-path", type=Path)
    add_api_options(running)
    preflight = sub.add_parser("api-preflight", help="direct TLS/auth/model-list check; no chat request")
    preflight.add_argument("--config", type=Path, required=True)
    preflight.add_argument("--output", type=Path, required=True)
    preflight.add_argument("--allow-model-execution", action="store_true")
    add_api_options(preflight)
    running.add_argument("--tree-model", type=Path)
    scoring = sub.add_parser("score", help="read raw outputs, write a new evaluation directory")
    scoring.add_argument("--panel", type=Path, required=True)
    scoring.add_argument("--run-root", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    comparison = sub.add_parser("compare", help="same-panel typed table without pooled ranking")
    comparison.add_argument("--evaluations", type=Path, nargs="+", required=True)
    comparison.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "api-preflight":
        from .deepseek_backend import preflight_models
        config = json.loads(args.config.read_text(encoding="utf-8"))
        apply_api_options(config, args)
        preflight_models(config, args.output, enabled=args.allow_model_execution)
        return
    if args.command == "prepare-fullf":
        from .projection import prepare_fullf
        prepare_fullf(args.source, args.output, namespace=args.episode_namespace)
        return
    if args.command == "audit-panel":
        from .panel_audit import audit_panel
        audit_panel(args.panel, args.output, max_records=args.max_records)
        return
    if args.command in {"fit-tree", "run"}:
        from .runner import fit, run
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if args.command == "fit-tree":
            fit(args.panel, args.output, config)
        else:
            apply_api_options(config, args)
            for key in ("model_path", "base_model_path", "weights_path"):
                value = getattr(args, key)
                if value is not None:
                    config[key] = str(value.resolve())
            # frozen_verifiability_v1 -> contrast_experiment -> eddc -> repo
            repo = Path(__file__).resolve().parents[3]
            run(args.panel, args.output, repo, config, allow_models=args.allow_model_execution,
                tree_path=args.tree_model)
        return
    if args.command == "score":
        from .runner import score_run
        score_run(args.panel, args.run_root, args.output)
        return
    if args.command == "compare":
        from .runner import compare
        compare(args.evaluations, args.output)
        return
    rows = read_jsonl(args.inputs)
    for row in rows:
        validate_input(row)
    assignment = json.loads(args.assignment.read_text(encoding="utf-8"))
    manifest = freeze_splits(rows, assignment)
    manifest["source_files"] = {
        "inputs_sha256": file_hash(args.inputs),
        "assignment_sha256": file_hash(args.assignment),
    }
    manifest["manifest_hash"] = digest({
        key: value for key, value in manifest.items() if key != "manifest_hash"
    })
    output = new_directory(args.output, protected_inputs=[args.inputs, args.assignment])
    write_json(output / "split_manifest.json", manifest)
    for name, spec in manifest["splits"].items():
        chosen = set(spec["sample_ids"])
        write_jsonl(output / f"{name}.inputs.jsonl",
                    (row for row in rows if row["sample_id"] in chosen))
    write_json(output / "completion.json", {
        "status": "COMPLETED_PARTITION_ONLY", "methods_run": False,
        "models_called": False, "metrics_computed": False,
    })


if __name__ == "__main__":
    main()
