# Paper release, 2026-11-26: English presentation or artifact portability update.
"""Minimum offline P0-P8 preparation/scoring CLI. This entry never calls models."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .artifacts import file_hash, new_directory, read_jsonl, write_json, write_jsonl
from .contracts import digest
from .minimum_io import bind_source, indexed, load_run, score_native, terminal_calls
from .minimum_projection import VERSION as PROJECTION_VERSION, project, qualification
from .minimum_scoring import VERSION, compare_native, report_table1
from .projection import load_panel, prepare_fullf
from .rules import teacher
from .splits import freeze_splits


def audit(batch, source, b_root, output):
    """Read-only input inventory; does not run generation or score real claims."""
    panel = batch / "panel"
    rows, contexts, sources, manifest = load_panel(panel)
    raw = bind_source(source, sources)
    splits = freeze_splits(rows, json.loads((panel / "assignment.json").read_text(encoding="utf-8")))
    eddc_manifest = json.loads((batch / "raw_eddc/run_manifest.json").read_text(encoding="utf-8"))
    ids = eddc_manifest["sample_ids"]
    if len(ids) != len(set(ids)) or set(ids)-set(sources):
        raise ValueError("source selection mismatch")
    by_id = indexed(rows)
    if not set(ids) <= set(splits["splits"]["evaluation"]["sample_ids"]):
        raise ValueError("C selection crosses split")
    inventory = []
    for sid in ids:
        src = sources[sid]
        frozen = raw[src["capture_record_id"]]["frozen_f_input"]
        obs, _, _, dropped = project(frozen["observation"], frozen["step_idx"])
        inventory.append({"sample_id": sid, "episode_id": src["episode_id"], "source_episode": src["source_episode"],
            "capture_record_id": src["capture_record_id"], "input_hash": by_id[sid]["input_hash"],
            "source_input_hash": src["capture_input_hash"], "historical_context_hash": contexts[sid]["context_hash"],
            "castro_historical": qualification(contexts[sid]), "castro_proposed_v2": qualification({"observation": obs}),
            "v2_observation_hash": digest(obs), "unmappable_action_ids": src["unmappable_action_ids"], "dropped_paths": dropped})
    methods = {}
    for path in sorted(batch.glob("raw_*")):
        if not (path / "run_manifest.json").exists():
            continue
        selected, _, _, _, m, results = load_run(panel, path)
        calls = terminal_calls(path)
        methods[path.name] = {"method": m["method"], "split": m["split"], "assigned": len(selected),
            "results": len(results), "statuses": dict(Counter(r["status"] for r in results.values())),
            "terminal_calls": None if calls is None else dict(Counter(r["status"] for r in calls)),
            "run_manifest_sha256": file_hash(path / "run_manifest.json"),
            "results_sha256": file_hash(path / "raw/results.jsonl") if (path / "raw/results.jsonl").exists() else None,
            "sample_ids_equal_C": m["sample_ids"] == ids}
    # Same deterministic selection rule as the existing runner; source-based only.
    dev_ids = sorted(splits["splits"]["dev"]["sample_ids"], key=lambda s: digest(["panel-selection-v1", s]))[:10]
    root = new_directory(output, protected_inputs=[batch, source, b_root])
    write_jsonl(root / "C_source_inventory.jsonl", inventory)
    write_json(root / "dev_selection.json", {"sample_ids": dev_ids, "split": "dev", "count": len(dev_ids),
        "source_episodes": sorted({sources[s]["source_episode"] for s in dev_ids}), "human_check_status": "NOT_PERFORMED"})
    b_records = read_jsonl(b_root / "records.jsonl")
    indexed(b_records, "record_id")
    write_json(root / "input_identity.json", {"status": "LOCAL_SOURCE_AUDIT_ONLY", "evaluation_version": VERSION,
        "C": {"panel_manifest_sha256": file_hash(panel / "panel_manifest.json"), "panel_id": digest(manifest),
              "source_sha256": file_hash(source), "source_count": len(rows), "assigned": len(ids),
              "evaluation_source_episodes": sorted({sources[s]["source_episode"] for s in ids}),
              "source_split_counts": {k: len(v["sample_ids"]) for k,v in splits["splits"].items()},
              "historical_castro_qualification": dict(Counter(r["castro_historical"]["state"] for r in inventory)),
              "v2_castro_qualification": dict(Counter(r["castro_proposed_v2"]["state"] for r in inventory))},
        "B": {"records_sha256": file_hash(b_root / "records.jsonl"), "results_sha256": file_hash(b_root / "results.jsonl"),
              "record_count": len(b_records), "episodes": dict(Counter(r["episode"] for r in b_records))},
        "methods": methods, "scoring_executed": False, "models_loaded": False, "api_calls": 0})


def diagnostics(panel, run_root, output):
    from .minimum_diagnostics import (aggregate_metrics, bentham_records, bentham_summary,
        cf_record, cf_summary, rule_record, tree_shape)
    rows, _, sources, _, manifest, results = load_run(panel, run_root)
    method = manifest["method"]
    if method == "policy_input_cf":
        p = run_root / "weights_identity.json"
        weights = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        if weights and weights.get("hash") != digest(weights.get("files")):
            raise ValueError("saved policy directory identity mismatch")
        records = [cf_record(r, results.get(r["sample_id"]), sources[r["sample_id"]], weights.get("hash")) for r in rows]
        summary = cf_summary(records)
    elif method in {"rule_constraint", "ruleshield_dt"}:
        from .runner import panel_splits, validate_model
        all_rows, _, _, _ = load_panel(panel)
        split = panel_splits(panel, all_rows)
        model = manifest.get("tree_model")
        if method == "ruleshield_dt":
            if not model:
                raise ValueError("missing tree identity")
            validate_model(model, split, all_rows)
        records = [rule_record(r, results.get(r["sample_id"]), model) for r in rows]
        summary = aggregate_metrics(records, ("PathAgreement", "TeacherAgreement", "RuleRefValidity", "RuleRefOutputCoverage"))
        summary["split_labels"] = {k: dict(Counter(t["label"] for r in all_rows if r["sample_id"] in set(v["sample_ids"])
                                                  for t in [teacher(r)] if t)) for k, v in split["splits"].items()}
        summary["tree"] = {"shape": tree_shape(model["tree"]), "structure": model["tree"],
                           "max_depth": model["max_depth"], "min_leaf": model["min_leaf"]} if model else None
    elif method == "bentham":
        records = bentham_records(rows, results)
        summary = bentham_summary(records)
    else:
        raise ValueError("diagnostics supports rules, policy_input_cf and bentham")
    root = new_directory(output, protected_inputs=[panel, run_root])
    write_jsonl(root / "records.jsonl", records)
    write_json(root / "summary.json", {"method": method, "source_manifest_sha256": file_hash(run_root / "run_manifest.json"),
        "source_results_sha256": file_hash(run_root / "raw/results.jsonl"), "evaluation_version": VERSION,
        "scope": "typed_diagnostic_not_explanation_accuracy", "metrics": summary})


def decision_diagnostic(source, output):
    from .minimum_diagnostics import aggregate_metrics, decision_record
    records = indexed(read_jsonl(source / "records.jsonl"), "record_id")
    results = indexed(read_jsonl(source / "results.jsonl"), "record_id")
    if set(results)-set(records):
        raise ValueError("orphan B result")
    values = [decision_record(r, results.get(sid)) for sid, r in records.items()]
    root = new_directory(output, protected_inputs=[source])
    write_jsonl(root / "records.jsonl", values)
    write_json(root / "summary.json", {"source_panel": "B_action_endpoint_main100_v2.4", "evaluation_version": VERSION,
        "files": {name: file_hash(source / name) for name in ("records.jsonl", "results.jsonl")},
        "scope": "decision_reconstruction_not_faithfulness", "episodes": dict(Counter(r["episode_id"] for r in values)),
        "metrics": aggregate_metrics(values, ("ActionAgreement", "ControlAgreement", "DispositionAgreement", "FullViewAgreement"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit-inputs", help="inventory identities/eligibility; no experiment or scoring")
    for name in ("batch", "source", "b-root", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p = sub.add_parser("prepare-v2", help="new input version, same source IDs and chronological splits")
    for name in ("source", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--episode-namespace", required=True)
    p = sub.add_parser("score-native")
    for name in ("panel", "run-root", "source", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p = sub.add_parser("diagnostics")
    for name in ("panel", "run-root", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p = sub.add_parser("decision-diagnostic")
    for name in ("source", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p = sub.add_parser("compare-native")
    p.add_argument("--evaluations", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("assemble-diagnostics", help="typed table 3; B and C remain separate")
    p.add_argument("--evaluations", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit-inputs":
        audit(args.batch, args.source, args.b_root, args.output)
    elif args.command == "prepare-v2":
        prepare_fullf(args.source, args.output, namespace=args.episode_namespace, projector=project, projection_version=PROJECTION_VERSION)
    elif args.command == "score-native":
        score_native(args.panel, args.run_root, args.source, args.output)
    elif args.command == "diagnostics":
        diagnostics(args.panel, args.run_root, args.output)
    elif args.command == "decision-diagnostic":
        decision_diagnostic(args.source, args.output)
    elif args.command == "assemble-diagnostics":
        blocks = []
        names = set()
        text = ["# Table 3. Diagnostics by explanation type", "", "B compares reconstructed decisions and C reports method-specific diagnostics. Each retains its own denominator.", "",
                "|Object or source|Metric|Value|Numerator/denominator|Unit|Status|", "|---|---|---|---|---|---|"]
        for directory in args.evaluations:
            s = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            name = s.get("method", s.get("source_panel"))
            if name in names or s.get("evaluation_version") != VERSION:
                raise ValueError("duplicate diagnostic block or scoring version mismatch")
            names.add(name)
            blocks.append({"source": str(directory), "sha256": file_hash(directory / "summary.json"), "summary": s})
            for key, metric in s["metrics"].items():
                if isinstance(metric, dict) and "status" in metric:
                    text.append("|"+"|".join(str(v) for v in (name, key, metric.get("value"),
                        f"{metric.get('numerator')}/{metric.get('denominator')}", metric.get("unit"), metric["status"]))+"|")
        root = new_directory(args.output, protected_inputs=args.evaluations)
        write_json(root / "table3.json", {"blocks": blocks, "evaluation_version": VERSION, "no_pooled_score": True})
        (root / "table3.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    else:
        groups, summaries = {}, {}
        for directory in args.evaluations:
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            completion = json.loads((directory / "completion.json").read_text(encoding="utf-8"))
            if (any(file_hash(directory / name) != expected for name,expected in completion["files"].items())
                    or summary["evaluation_version"] != VERSION):
                raise ValueError("scored artifact identity/version mismatch")
            method = summary["method"]
            if method in groups:
                raise ValueError("duplicate method configuration")
            groups[method] = read_jsonl(directory / "records.jsonl")
            indexed(groups[method])
            if any(summary.get(k) != v for k,v in report_table1(groups[method]).items()):
                raise ValueError("summary does not reconcile with scored rows")
            summaries[method] = summary
        comparison = compare_native(groups)
        root = new_directory(args.output, protected_inputs=args.evaluations)
        write_json(root / "table1.json", {"methods": summaries, "comparisons": comparison,
            "evaluation_version": VERSION, "retrospective": True, "no_total_score": True})
        def fmt(metric):
            return f"{metric['value']:.4f} ({metric['numerator']}/{metric['denominator']})" if metric["status"] == "VALID" else metric["status"]
        text = ["# Table 1. Evidence supporting recorded native rationales", "", "|Method|Applicable/assigned and unknown|Completed/applicable|Fact output coverage|Verification coverage|Support rate|Contradiction rate|",
                "|---|---|---|---|---|---|---|"]
        for method, s in summaries.items():
            m = s["metrics"]
            text.append("|" + "|".join([method, f"{s['applicable']}/{s['assigned']}; {s['eligibility_states'].get('UNKNOWN',0)}",
                fmt(m["Completion"]), fmt(m["FactOutputCoverage"]), fmt(m["VerificationCoverage"]), fmt(m["SupportedRate"]), fmt(m["ContradictionRate"])])+"|")
        text.extend(["", "Systems differ in model, inputs and decision target. Facts are micro-averaged over a limited grammar. Unknown and failed records are retained. Conditional differences for common completed records appear in table1.json. These descriptive comparisons do not establish causal mechanisms or generalization across episodes."])
        (root / "table1.md").write_text("\n".join(text)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
