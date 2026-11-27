# Paper release, 2026-11-26: English presentation or artifact portability update.
"""Independent, single-method frozen evaluation runner; never steps an env."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .artifacts import file_hash, new_directory, read_jsonl, write_json
from .backends import BudgetStop, build_model_backend, call_cost
from .contracts import canonical_bytes, digest, result_envelope
from .projection import load_panel, captured_final_action
from .rules import features, fit_tree, predict, teacher
from .splits import freeze_splits


METHODS = {
    "eddc": ("EDDC", "native_record_evaluation", "execution-eligibility evidence support"),
    "bentham": ("Bentham TMLR 2024", "metric_diagnostic", "visible-tuple diagnostic, not native controller faithfulness"),
    "rule_constraint": ("Tappler IJCAI 2025 (mechanism reference)", "inspired_custom", "handwritten rule trace"),
    "ruleshield_dt": ("Rieder NeurIPS 2025 (mechanism reference)", "inspired_custom", "automatic teacher distillation trace"),
    "policy_input_cf": ("Dong IJCAI 2025 (mechanism reference)", "inspired_custom", "input bit-flip sensitivity of selected frozen policy"),
    "castro": ("Castro CAI 2025", "core_mechanism_adaptation", "author formatter/prompt/parser on frozen observations"),
    "hammar": ("Hammar NDSS 2026 (weight reference)", "inspired_custom", "micro-tuned model action-only, not full planner"),
}


def code_identity(repo):
    root = Path(__file__).parent
    files = {str(p.relative_to(repo)): file_hash(p) for p in sorted(root.glob("*.py"))}
    for base in (repo / "third_party/castro_cai2025/upstream/CybORG/Agents/LLMAgents",
                 repo / "eddc/contrast_experiment/CounterfactualRL-main/4.cage4_case_study/code",
                 repo / "cage-challenge-4/CybORG/Agents/CybermonicAgents"):
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in {".py", ".yml", ".yaml"}:
                files[str(p.relative_to(repo))] = file_hash(p)
    for relative in ("third_party/castro_cai2025/adapter/upstream_bridge.py",
                     "eddc/configs/prompts/cage4_llm_action_baseline.yml"):
        files[relative] = file_hash(repo / relative)
    return {"hash": digest(files), "files": files}


def panel_splits(panel, rows):
    assignment = json.loads((panel / "assignment.json").read_text(encoding="utf-8"))
    return freeze_splits(rows, assignment)


def select_rows(rows, split, manifest, limit):
    if type(limit) is not int or limit < 1:
        raise ValueError("positive max_records required")
    expected = set(manifest["splits"][split]["sample_ids"])
    candidates = [r for r in rows if r["sample_id"] in expected]
    # Identical method-independent order, including non-applicable/failed inputs.
    return sorted(candidates, key=lambda r: digest(["panel-selection-v1", r["sample_id"]]))[:limit]


def fit(panel, output, config):
    rows, _, _, _ = load_panel(panel)
    splits = panel_splits(panel, rows)
    train = [r for r in rows if r["sample_id"] in set(splits["splits"]["train"]["sample_ids"])]
    dev = [r for r in rows if r["sample_id"] in set(splits["splits"]["dev"]["sample_ids"])]
    # Command is a real tree fit when the user later invokes it; not run here.
    model = fit_tree(train, dev, max_depth=config["max_depth"], min_leaf=config["min_leaf"])
    root = new_directory(output, protected_inputs=[panel])
    write_json(root / "model.json", model)
    write_json(root / "fit_manifest.json", {"split_hash": splits["manifest_hash"], "model_hash": model["model_hash"],
               "evaluation_used": False, "expert_labels_used": False, "defense_policy_training": False})


def validate_model(model, splits, rows):
    if model["model_hash"] != digest({k: v for k, v in model.items() if k != "model_hash"}):
        raise ValueError("tree model hash mismatch")
    for name in ("train", "dev"):
        if model[name + "_episode_ids"] != splits["splits"][name]["episode_ids"]:
            raise ValueError("tree/split episode identity mismatch")
        selected = [r for r in rows if r["sample_id"] in set(splits["splits"][name]["sample_ids"])]
        if model[name + "_input_hash"] != digest(sorted((r["sample_id"], r["input_hash"]) for r in selected)):
            raise ValueError("tree trained against another input view")


def run(panel, output, repo, config, *, allow_models=False, tree_path=None):
    if config.get("minimum_protocol") == "native-facts-v2.0":
        from .minimum_config import validate_resources
        validate_resources(config)
        import os
        if config.get("method") == "castro" and any(os.environ.get(k) for k in ("CAGE4_PROMPTS_CONFIG", "CAGE4_MODEL_CONFIG")):
            raise ValueError("minimum Castro run forbids unbound author prompt/model environment overrides")
    method = config["method"]
    if method not in METHODS:
        raise ValueError("unapproved method")
    if config.get("max_retries", 0) != 0:
        raise ValueError("this version fixes retries to zero")
    if method == "bentham" and config.get("conditions") != ["cot", "no_cot", "shuffle", "no_content"]:
        raise ValueError("paired diagnostic conditions are frozen")
    if method == "policy_input_cf":
        if config.get("main_success") != "argmax_flip":
            raise ValueError("E5 primary success is predeclared argmax_flip")
        if (type(config.get("max_policy_forwards")) is not int or config["max_policy_forwards"] < 1
                or type(config.get("max_changes")) is not int or config["max_changes"] < 1
                or type(config.get("candidate_pool")) is not int or config["candidate_pool"] < 1
                or not 0 < config.get("target_drop", 0) <= 1
                or not config.get("mutable_bits") or set(config["mutable_bits"]) - {"compromised", "scanned"}):
            raise ValueError("invalid frozen CF search budget")
    if method in {"castro", "hammar", "bentham", "policy_input_cf"} and not allow_models:
        raise ValueError("model/policy calls disabled; supply --allow-model-execution only in an authorized run")
    rows, contexts, sources, panel_manifest = load_panel(panel)
    if panel_manifest.get("projection_version") == "native-visible-projection-v2" and method == "castro":
        from .minimum_projection import qualification
        qualify = lambda context: None if qualification(context)["state"] == "APPLICABLE" else "required_visible_input_not_established"
    else:
        from .native_adapters import castro_qualification
        qualify = castro_qualification
    splits = panel_splits(panel, rows)
    split = config["split"]
    if split not in {"dev", "evaluation"}:
        raise ValueError("method runners only accept dev/evaluation")
    selected = select_rows(rows, split, splits, config["max_records"])
    code = code_identity(repo)
    identity = {"source_paper": METHODS[method][0], "implementation_version": "frozen-verifiability-v1.1",
                "code_hash": code["hash"], "adaptation_level": METHODS[method][1], "evaluation_target": METHODS[method][2]}
    model = None
    if method == "ruleshield_dt":
        if tree_path is None:
            raise ValueError("--tree-model is required")
        model = json.loads(tree_path.read_text(encoding="utf-8"))
        validate_model(model, splits, rows)
        if split != "evaluation":
            raise ValueError("frozen tree inference is restricted to evaluation; dev diagnostics are stored at fit")
    root = new_directory(output, protected_inputs=[panel] + ([tree_path] if tree_path else []))
    raw = root / "raw"
    raw.mkdir()
    write_json(root / "config.json", config)
    write_json(root / "code_identity.json", code)
    import importlib.metadata
    import platform
    packages = {}
    for name in ("torch", "torch-geometric", "transformers", "peft", "numpy", "ray", "PyYAML"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    write_json(root / "runtime_identity.json", {"python": platform.python_version(), "packages": packages})
    manifest = {"method": method, "identity": identity, "panel_manifest_hash": digest(panel_manifest),
                "split_hash": splits["manifest_hash"], "split": split, "retrospective": splits["assignment"]["retrospective"],
                "sample_ids": [r["sample_id"] for r in selected], "assigned_count": len(selected),
                "selection": "method-independent-hash-order-v1", "max_records": config["max_records"],
                "input_set_hash": digest(sorted((r["sample_id"], r["input_hash"]) for r in selected)),
                "config_hash": digest(config), "tree_model": model, "status": "ASSIGNED",
                "backend_type": (config.get("backend") or {}).get("type", "local_files"),
                "condition_semantics": ({"cot": "visible-reason", "no_cot": "answer-only",
                    "shuffle": "answer-only-option-order-shuffle", "no_content": "answer-only-empty-facts-control",
                    "provider_thinking": "disabled"} if method == "bentham" else None)}
    write_json(root / "run_manifest.json", manifest)
    backend, adapter, setup_failure = None, None, None
    native_eddc = {r["sample_id"]: r["captured_result"] for r in read_jsonl(panel / "native/eddc.jsonl")}
    try:
        if method in {"castro", "hammar", "bentham"}:
            if method == "castro":
                if not any(r["projection_status"] == "VALID" and qualify(contexts[r["sample_id"]]) is None for r in selected):
                    raise ValueError("no_assigned_record_has_required_Castro_visible_communication_and_file_fields")
            backend = build_model_backend(config, raw / "calls.jsonl", enabled=allow_models)
            write_json(root / "model_identity.json", backend.identity)
            if method == "castro":
                from .native_adapters import CastroFrozen
                adapter = CastroFrozen(repo, backend)
            elif method == "hammar":
                from .native_adapters import HammarActionOnly
                adapter = HammarActionOnly(repo, backend)
        elif method == "policy_input_cf":
            from .counterfactual import PolicyInputCF
            adapter = PolicyInputCF(repo, config, enabled=allow_models)
            write_json(root / "weights_identity.json", adapter.weights)
    except Exception as exc:
        setup_failure = f"{type(exc).__name__}: {exc}"
    stopped, counts = False, {}
    try:
        with (raw / "results.jsonl").open("x", encoding="utf-8") as handle:
            for row in selected:
                sid = row["sample_id"]
                before = len(backend.records) if backend else 0
                before_forward = adapter.forwards if method == "policy_input_cf" and adapter else 0
                status, reason, native, action = "NOT_MEASURED", "not_started", None, None
                began = time.monotonic()
                try:
                    if method == "castro" and qualify(contexts[sid]) is not None:
                        status, reason = "NOT_MEASURED", qualify(contexts[sid])
                    elif setup_failure:
                        status, reason = "NOT_MEASURED", "setup_dependency_or_model_missing: " + setup_failure
                    elif stopped:
                        status, reason = "NOT_MEASURED", "run_budget_exhausted"
                    elif row["projection_status"] != "VALID":
                        status, reason = "NOT_MEASURED", row["projection_reason"]
                    elif method == "eddc":
                        native = native_eddc[sid]
                        if native and native.get("status") == "CAPTURED":
                            action = captured_final_action(native)
                            status, reason = "VALID", None
                        else:
                            status, reason = "METHOD_FAILURE", "historical_pipeline_output_missing_or_failed"
                    elif method in {"rule_constraint", "ruleshield_dt"}:
                        if features(row) is None:
                            status, reason = "N/A", "source_action_outside_Remove_Restore"
                        else:
                            native = teacher(row) if method == "rule_constraint" else predict(model, row)
                            status, reason, action = "VALID", None, native["final_action"]
                    elif method == "bentham":
                        from .bentham import run_probe
                        status, reason, native, action = run_probe(row, backend)
                    elif method == "policy_input_cf":
                        status, reason, native, action = adapter.run(row, sources[sid])
                    else:
                        status, reason, native, action = adapter.run(row, contexts[sid])
                except BudgetStop as exc:
                    status, reason = "NOT_MEASURED", str(exc)
                    stopped = True
                except Exception as exc:
                    status, reason = "METHOD_FAILURE", f"{type(exc).__name__}: {exc}"
                cost = call_cost(backend.records[before:]) if backend else {
                    "logical_requests": 0, "transport_attempts": 0, "successful_responses": 0,
                    "policy_forwards": adapter.forwards - before_forward if method == "policy_input_cf" and adapter else 0,
                    "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
                }
                cost["latency_seconds"] = time.monotonic() - began
                # Preserve partial native text of failed/budget-interrupted calls.
                if native is None and backend and len(backend.records) > before:
                    native = {"partial_calls": backend.records[before:]}
                result = result_envelope(row, method_id=method, method_identity=identity, status=status, reason=reason,
                         native_output=native, final_action=action, cost=cost,
                         source={"source_sha256": sources[sid]["source_sha256"], "capture_record_id": sources[sid]["capture_record_id"],
                                 "context_hash": contexts[sid]["context_hash"], "cost_scope": "this_offline_run_only",
                                 "information_boundary": sources[sid]["information_boundary"]})
                handle.write(canonical_bytes(result).decode("utf-8") + "\n")
                handle.flush()
                counts[status] = counts.get(status, 0) + 1
    finally:
        if backend:
            backend.close()
    write_json(root / "completion.json", {"status": "OUTPUT_ACCOUNTING_COMPLETE", "counts": counts,
               "results_sha256": file_hash(raw / "results.jsonl"), "model_setup_failure": setup_failure,
               "environment_steps": 0, "scientific_result_validated": False})


def score_run(panel, run_root, output):
    from .scoring import aggregate, score_one
    rows, _, _, pmanifest = load_panel(panel)
    manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["panel_manifest_hash"] != digest(pmanifest):
        raise ValueError("run belongs to a different panel")
    by_id = {r["sample_id"]: r for r in rows}
    selected = [by_id[sid] for sid in manifest["sample_ids"]]
    if len(set(manifest["sample_ids"])) != len(selected):
        raise ValueError("duplicate assigned ID")
    if manifest["input_set_hash"] != digest(sorted((r["sample_id"], r["input_hash"]) for r in selected)):
        raise ValueError("assigned inputs changed")
    method = manifest["method"]
    model = manifest.get("tree_model")
    if model:
        validate_model(model, panel_splits(panel, rows), rows)
    raw_path = run_root / "raw/results.jsonl"
    results = read_jsonl(raw_path)
    index = {}
    for r in results:
        sid = r["sample_id"]
        if sid in index or sid not in manifest["sample_ids"] or r["input_hash"] != by_id[sid]["input_hash"]:
            raise ValueError("result duplicate/orphan/binding mismatch")
        if (r["method_id"] != method or r["method_identity"] != manifest["identity"]
                or r["result_hash"] != digest({k: v for k, v in r.items() if k != "result_hash"})):
            raise ValueError("result identity/hash mismatch")
        index[sid] = r
    complete = []
    for row in selected:
        r = index.get(row["sample_id"])
        if r is None:
            r = {"sample_id": row["sample_id"], "status": "NOT_MEASURED", "reason": "missing_result_in_interrupted_run",
                 "native_output": None, "final_action": None}
        complete.append(r)
    scored = [score_one(row, r, method, model) for row, r in zip(selected, complete)]
    summary = aggregate(scored, complete, method)
    summary.update(method_identity=manifest["identity"], source_result_hash=file_hash(raw_path), source_manifest_hash=digest(manifest),
                   input_set_hash=manifest["input_set_hash"], retrospective=manifest["retrospective"])
    for name in ("model_identity.json", "weights_identity.json", "runtime_identity.json"):
        if (run_root / name).is_file():
            summary[name.removesuffix(".json")] = json.loads((run_root / name).read_text(encoding="utf-8"))
    root = new_directory(output, protected_inputs=[panel, run_root])
    from .artifacts import write_jsonl
    write_jsonl(root / "scores.jsonl", scored)
    write_json(root / "summary.json", summary)


def compare(evaluations, output):
    summaries = [json.loads((p / "summary.json").read_text(encoding="utf-8")) for p in evaluations]
    if not summaries or len({s["input_set_hash"] for s in summaries}) != 1:
        raise ValueError("only identical assigned input sets can share this comparison table")
    if len({s["method"] for s in summaries}) != len(summaries):
        raise ValueError("one method/config per table; separate model-controlled groups")
    root = new_directory(output, protected_inputs=evaluations)
    write_json(root / "comparison.json", {"summaries": summaries,
        "source_hashes": [file_hash(p / "summary.json") for p in evaluations],
        "scope": "native-output-type-specific; no pooled ranking or defense reward", "total_score": None})
    lines = ["# Frozen records by explanation type", "", "Each summary gives the model and applicability coverage for its output type.", "",
             "|Method|Completion|Fact support|Verification coverage|Rule path|Input CF flip|Bentham ratio|",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    def show(m):
        if m.get("status") != "VALID":
            return m.get("status", "N/A")
        return f"{m['value']:.4g} ({m['numerator']}/{m['denominator']})"
    for s in summaries:
        m = s["metrics"]
        lines.append("| " + " | ".join([s["method"], show(s["E0_completion"]),
              show(m["E2_supported"]), show(m["E2_coverage"]), show(m["E3_path"]), show(m["E5_flip"]),
              show(s.get("bentham", {}).get("B1_U_norm", {"status": "N/A"}))]) + " |")
    with (root / "comparison.md").open("x", encoding="utf-8") as h:
        h.write("\n".join(lines) + "\n")
