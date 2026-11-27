#!/usr/bin/env python3
"""Build, run, resume, or validate the fixed-decision EDDC XAI package."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional


HERE = Path(__file__).resolve().parent
EDDC_ROOT = HERE.parents[1]
PROJECT_ROOT = EDDC_ROOT.parent
if str(EDDC_ROOT) not in sys.path:
    sys.path.insert(0, str(EDDC_ROOT))
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from eddc_fixed_decision_xai.core import (  # noqa: E402
    EXPERIMENT_TRACKS,
    METHOD_LIME,
    RUNNER_VERSION,
    TRACK_COMBINED,
    TRACK_LIME_SUPPLEMENT,
    TRACK_PRIMARY,
    build_plan,
    build_records,
    canonical_hash,
    compute_metrics,
    read_jsonl,
    sha256_file,
    select_lime_supplement_records,
    stage1_gate,
    summarize_plan,
    write_json,
    write_jsonl,
)
from eddc_fixed_decision_xai.runner import (  # noqa: E402
    PromptBoundBackend,
    recompute_summary,
    run_plan,
)


DEFAULT_MANIFEST_DIR = Path("runs/contrast_experiment/data_manifests_v1/eddc")
DEFAULT_SOURCE_DIR = Path("runs/baseline/eddc_v1_2_1_offline_xai_fullf_5ep_200steps_seed223")
DEFAULT_FORMAL_OUTPUT = Path("runs/contrast_experiment/eddc_v1_2_1_fixed_decision_xai_main_v1")
DEFAULT_SMOKE_OUTPUT = Path("runs/contrast_experiment/eddc_v1_2_1_fixed_decision_xai_smoke_v1")
DEFAULT_DRY_OUTPUT = Path("runs/contrast_experiment/eddc_v1_2_1_fixed_decision_xai_dry_run_v1")
TRACK_OUTPUTS = {
    TRACK_PRIMARY: {
        "formal": Path("runs/contrast_experiment/eddc_v1_2_1_fixed_decision_xai_primary_v1"),
        "smoke": Path("runs/contrast_experiment/eddc_v1_2_1_fixed_decision_xai_primary_smoke_v1"),
        "dry-run": Path("runs/contrast_experiment/eddc_v1_2_1_fixed_decision_xai_primary_dry_run_v1"),
    },
    TRACK_LIME_SUPPLEMENT: {
        "formal": Path("runs/contrast_experiment/eddc_v1_2_1_lime_supplement_pilot_v1"),
        "smoke": Path("runs/contrast_experiment/eddc_v1_2_1_lime_supplement_pilot_smoke_v1"),
        "dry-run": Path("runs/contrast_experiment/eddc_v1_2_1_lime_supplement_pilot_dry_run_v1"),
    },
}
CONFIG_PATH = Path("eddc/contrast_experiment/eddc_fixed_decision_xai/protocol_config_v1.json")
PROMPT_PATH = Path("eddc/contrast_experiment/eddc_fixed_decision_xai/posthoc_prompt_v1.json")
ONLINE_CONFIG = Path("eddc/configs/deepseek_api_v1_2_1.yml")
FORMAL_CONFIRMATIONS = {
    TRACK_COMBINED: "RUN_EDDC_FIXED_DECISION_XAI_FORMAL_V1",
    TRACK_PRIMARY: "RUN_EDDC_FIXED_DECISION_XAI_PRIMARY_V1",
    TRACK_LIME_SUPPLEMENT: "RUN_EDDC_LIME_SUPPLEMENT_PILOT_V1",
}


def _absolute(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def _implementation_hashes(root: Path) -> Dict[str, Dict[str, Any]]:
    paths = [
        Path("eddc/contrast_experiment/eddc_fixed_decision_xai/__init__.py"),
        Path("eddc/contrast_experiment/eddc_fixed_decision_xai/core.py"),
        Path("eddc/contrast_experiment/eddc_fixed_decision_xai/runner.py"),
        Path("eddc/contrast_experiment/eddc_fixed_decision_xai/cli.py"),
        CONFIG_PATH,
        PROMPT_PATH,
        Path("eddc/scripts/running_script/cage4_experiment/run_eddc_v1_2_1_offline_xai_main.sh"),
        Path("eddc/scripts/running_script/cage4_experiment/run_eddc_v1_2_1_offline_xai_track.sh"),
        Path("eddc/scripts/running_script/cage4_experiment/run_eddc_v1_2_1_offline_xai_primary.sh"),
        Path("eddc/scripts/running_script/cage4_experiment/run_eddc_v1_2_1_offline_xai_lime_supplement.sh"),
    ]
    output = {}
    for relative in paths:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"implementation file missing: {relative.as_posix()}")
        output[relative.as_posix()] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return output


def build_run_identity(
    root: Path,
    gate: Mapping[str, Any],
    plan: list[Dict[str, Any]],
    mode: str,
    experiment_track: str,
    cost_estimate: Mapping[str, Any],
    max_api_attempts: int,
    max_total_tokens: int,
) -> Dict[str, Any]:
    return {
        "schema_version": "eddc-fixed-decision-xai-run-identity-v1",
        "runner_version": RUNNER_VERSION,
        "mode": mode,
        "experiment_track": experiment_track,
        "source_path": DEFAULT_SOURCE_DIR.as_posix(),
        "stage1_manifest_path": DEFAULT_MANIFEST_DIR.as_posix(),
        "stage1_sample_manifest_hash": gate["stage1_sample_manifest_hash"],
        "stage1_run_identity_hash": gate["stage1_run_identity_hash"],
        "capture_identity_hash": gate["capture_identity_hash"],
        "stage1_artifact_hashes": copy.deepcopy(gate["stage1_artifact_hashes"]),
        "protected_online_files": copy.deepcopy(gate["protected_files"]),
        "implementation_files": _implementation_hashes(root),
        "plan_hash": canonical_hash(plan),
        "plan_summary": summarize_plan(plan),
        "cost_estimate": copy.deepcopy(dict(cost_estimate)),
        "budget_limits": {"max_api_attempts": max_api_attempts, "max_total_tokens": max_total_tokens},
        "sdk_internal_max_retries": 0,
        "historical_y_role": "behavior_to_explain_not_action_gold_standard",
        "network_allowed_only_in_explicit_modes": ["smoke", "formal"],
    }


def _prepare_output(path: Path, resume: bool, script_managed: bool) -> None:
    if path.name.endswith("_v1") and "fixed_decision_xai" in path.name:
        raise ValueError("v1 output permanently read-only; use cli_v2.py")
    if path.exists():
        if resume:
            if not (path / "run_identity.json").is_file():
                raise ValueError("resume requested but run_identity.json is missing")
            return
        allowed = {"stdout.log", "stderr.log"} if script_managed else set()
        existing = {child.name for child in path.iterdir()}
        if not script_managed or not existing <= allowed:
            raise FileExistsError(f"output exists and overwrite is forbidden: {path}")
    else:
        path.mkdir(parents=True)


def _load_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def estimate_deepseek_cost(
    plan: list[Dict[str, Any]],
    records: list[Dict[str, Any]],
    source_dir: Path,
    protocol: Mapping[str, Any],
) -> Dict[str, Any]:
    """Forecast cost from the frozen source run's observed per-record token use."""
    llm_io = source_dir / "llm_io.jsonl"
    if not llm_io.is_file():
        raise FileNotFoundError(f"historical token log missing: {llm_io}")
    selected_keys = {(int(row["episode"]), int(row["step"]), str(row["agent"])) for row in records}
    per_record: Dict[tuple[int, int, str], Dict[str, float]] = {
        key: {"api_attempts": 0.0, "prompt_tokens": 0.0, "completion_tokens": 0.0}
        for key in selected_keys
    }
    global_attempts = 0
    global_prompt = 0
    global_completion = 0
    with llm_io.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            usage = ((row.get("response_metadata") or {}).get("usage") or {})
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            global_attempts += 1
            global_prompt += prompt_tokens
            global_completion += completion_tokens
            key = (int(row.get("episode")), int(row.get("step")), str(row.get("agent")))
            if key in per_record:
                values = per_record[key]
                values["api_attempts"] += 1
                values["prompt_tokens"] += prompt_tokens
                values["completion_tokens"] += completion_tokens
    by_record_id = {
        str(row["record_id"]): per_record[(int(row["episode"]), int(row["step"]), str(row["agent"]))]
        for row in records
    }
    estimated_attempts = 0.0
    estimated_prompt = 0.0
    estimated_completion = 0.0
    posthoc_calls = 0
    for trial in plan:
        f_queries = int(trial.get("planned_f_queries") or 0)
        historical = by_record_id[str(trial["record_id"])]
        estimated_attempts += f_queries * historical["api_attempts"]
        estimated_prompt += f_queries * historical["prompt_tokens"]
        estimated_completion += f_queries * historical["completion_tokens"]
        posthoc_calls += int(trial.get("planned_posthoc_calls") or 0)
    if global_attempts:
        estimated_attempts += posthoc_calls
        estimated_prompt += posthoc_calls * global_prompt / global_attempts
        estimated_completion += posthoc_calls * global_completion / global_attempts

    pricing = protocol["cost_estimate"]
    fx = float(pricing["usd_to_cny"])
    offpeak = pricing["deepseek_v4_flash"]["offpeak_usd_per_million"]
    peak = pricing["deepseek_v4_flash"]["peak_usd_per_million"]
    offpeak_hours = float(pricing["daily_hours"]["offpeak"])
    peak_hours = float(pricing["daily_hours"]["peak"])

    def scenario(rates: Mapping[str, Any], cache_hit_fraction: float) -> Dict[str, float]:
        input_rate = float(rates["input_cache_miss"]) * (1.0 - cache_hit_fraction) + float(rates["input_cache_hit"]) * cache_hit_fraction
        usd = estimated_prompt / 1_000_000 * input_rate + estimated_completion / 1_000_000 * float(rates["output"])
        return {"usd": round(usd, 2), "cny": round(usd * fx, 2)}

    offpeak_miss = scenario(offpeak, 0.0)
    peak_miss = scenario(peak, 0.0)
    blended_miss_usd = (offpeak_miss["usd"] * offpeak_hours + peak_miss["usd"] * peak_hours) / (offpeak_hours + peak_hours)
    offpeak_half_cache = scenario(offpeak, 0.5)
    peak_half_cache = scenario(peak, 0.5)
    blended_half_cache_usd = (offpeak_half_cache["usd"] * offpeak_hours + peak_half_cache["usd"] * peak_hours) / (offpeak_hours + peak_hours)
    return {
        "schema_version": "eddc-fixed-decision-xai-cost-estimate-v1",
        "status": "HISTORICAL_EXTRAPOLATION_NOT_BILLING_GUARANTEE",
        "experiment_track": None,
        "model": "deepseek-v4-flash",
        "pricing_snapshot_date": pricing["pricing_snapshot_date"],
        "pricing_source": pricing["pricing_source"],
        "exchange_rate": {"usd_to_cny": fx, "snapshot_date": pricing["exchange_rate_snapshot_date"]},
        "estimated_api_attempts": round(estimated_attempts),
        "estimated_prompt_tokens": round(estimated_prompt),
        "estimated_completion_tokens": round(estimated_completion),
        "estimated_total_tokens": round(estimated_prompt + estimated_completion),
        "posthoc_attempts_assumed_per_logical_call": 1,
        "cost_scenarios": {
            "offpeak_all_input_cache_miss": offpeak_miss,
            "daily_time_blend_all_input_cache_miss": {"usd": round(blended_miss_usd, 2), "cny": round(blended_miss_usd * fx, 2)},
            "peak_all_input_cache_miss": peak_miss,
            "offpeak_50_percent_input_cache_hit": offpeak_half_cache,
            "daily_time_blend_50_percent_input_cache_hit": {"usd": round(blended_half_cache_usd, 2), "cny": round(blended_half_cache_usd * fx, 2)},
        },
        "basis": "Exact selected-record historical llm_io token paths multiplied by planned F queries; posthoc uses the historical mean tokens per logged API attempt.",
    }


def _real_factories(root: Path, protocol: Mapping[str, Any]) -> tuple[Callable, Callable]:
    """Return factories; calling this function is the real-backend boundary."""
    import yaml
    from openai import OpenAI
    from eddc import EDDCPipeline
    from eddc.backends import OpenAICompatibleBackend

    online = yaml.safe_load((root / ONLINE_CONFIG).read_text(encoding="utf-8")) or {}
    backend_config = online.get("backend") or {}
    api_key_env = str(protocol["posthoc_backend"]["api_key_env"])
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"required credential variable is absent: {api_key_env}")

    def make_backend(max_tokens: int, response_format: Any = None) -> PromptBoundBackend:
        client = OpenAI(
            api_key=api_key,
            base_url=str(backend_config.get("base_url") or protocol["posthoc_backend"]["base_url"]),
            max_retries=0,
            timeout=30.0,
        )
        backend = OpenAICompatibleBackend(
            model_name=str(backend_config.get("model") or protocol["posthoc_backend"]["model"]),
            client=client,
            temperature=float(backend_config.get("temperature", 0.0)),
            max_tokens=max_tokens,
            response_format=response_format,
            flatten_messages_for_api=bool(backend_config.get("flatten_messages_for_api", False)),
            **copy.deepcopy(backend_config.get("extra_generate_kwargs") or {}),
        )
        return PromptBoundBackend(backend, int(protocol["prompt_utf8_byte_limit"]))

    def pipeline_factory(trace_callback: Callable[[Dict[str, Any]], None]) -> Any:
        base = make_backend(int(backend_config.get("max_tokens") or 3072), backend_config.get("response_format"))
        audit = make_backend(int((backend_config.get("stage_max_tokens") or {}).get("audit") or 4096), backend_config.get("response_format"))
        pipeline = EDDCPipeline.from_config(
            root / ONLINE_CONFIG,
            llm_backend=base,
            step_backends={"audit": audit},
            requested_backend_mode="config",
        )
        pipeline.set_trace_callback(trace_callback)
        return pipeline

    posthoc_config = protocol["posthoc_backend"]

    def posthoc_factory() -> Any:
        client = OpenAI(
            api_key=api_key,
            base_url=str(posthoc_config["base_url"]),
            max_retries=0,
            timeout=30.0,
        )
        backend = OpenAICompatibleBackend(
            model_name=str(posthoc_config["model"]),
            client=client,
            temperature=float(posthoc_config["temperature"]),
            max_tokens=int(posthoc_config["max_tokens"]),
            response_format=copy.deepcopy(posthoc_config.get("response_format")),
        )
        return PromptBoundBackend(backend, int(protocol["prompt_utf8_byte_limit"]))

    return pipeline_factory, posthoc_factory


def _write_package_inputs(output: Path, records: list[Dict[str, Any]], plan: list[Dict[str, Any]], identity: Mapping[str, Any], resume: bool) -> None:
    if resume:
        existing = _load_json(output / "run_identity.json")
        if canonical_hash(existing) != canonical_hash(identity):
            raise ValueError("resume run identity mismatch")
        if sha256_file(output / "trial_plan.jsonl") != sha256_file(output / "trial_plan.lock.jsonl"):
            raise ValueError("resume trial plan lock mismatch")
        return
    write_json(output / "run_identity.json", identity)
    write_jsonl(output / "records.jsonl", records)
    write_jsonl(output / "trial_plan.jsonl", plan)
    write_jsonl(output / "trial_plan.lock.jsonl", plan)


def _validate_output(
    output: Path,
    records: list[Dict[str, Any]],
    plan: list[Dict[str, Any]],
    identity: Mapping[str, Any],
    experiment_track: str,
) -> Dict[str, Any]:
    if output.name.endswith("_v1"):
        raise ValueError("v1 output permanently read-only; validation must not rewrite history")
    if not (output / "run_identity.json").is_file() or not (output / "results.jsonl").is_file():
        raise FileNotFoundError("validate requires run_identity.json and results.jsonl")
    existing_identity = _load_json(output / "run_identity.json")
    if canonical_hash(existing_identity) != canonical_hash(identity):
        raise ValueError("validation identity mismatch")
    results = read_jsonl(output / "results.jsonl")
    recomputed = recompute_summary(results, plan)
    stored_summary = _load_json(output / "summary.json") if (output / "summary.json").is_file() else None
    summary_match = stored_summary == recomputed
    write_json(output / "summary.json", recomputed)
    metrics = compute_metrics(results, records, experiment_track)
    record_metrics = metrics.pop("record_metrics")
    write_jsonl(output / "record_metrics.jsonl", record_metrics)
    write_json(output / "metrics_summary.json", metrics)
    payload = {
        "schema_version": "eddc-fixed-decision-xai-validation-v1",
        "status": "PASS" if not recomputed["foreign_trial_ids"] else "FAIL",
        "summary_recomputed": True,
        "prior_summary_exact_match": summary_match,
        "run_status": _load_json(output / "run_manifest.json").get("run_status") if (output / "run_manifest.json").is_file() else "manifest_missing",
        "result_rows": len(results),
        "missing_trials": len(recomputed["missing_trial_ids"]),
        "foreign_trials": len(recomputed["foreign_trial_ids"]),
        "weighted_total_score": "NOT_MEASURED",
    }
    write_json(output / "validation.json", payload)
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("estimate", "dry-run", "smoke", "formal", "validate"))
    parser.add_argument("--experiment-track", choices=EXPERIMENT_TRACKS, default=TRACK_COMBINED)
    parser.add_argument("--repo-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--confirm-formal")
    parser.add_argument("--max-api-attempts", type=int)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--script-managed-output", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.mode != "estimate":
        raise ValueError("v1 execution entry retired; use cli_v2.py and v2 receipt/readiness gates")

    root = args.repo_root.resolve()
    manifest_dir = _absolute(root, args.manifest_dir)
    source_dir = _absolute(root, args.source_dir)
    gate = stage1_gate(manifest_dir, source_dir, root)
    protocol = _load_json(root / CONFIG_PATH)
    prompt = _load_json(root / PROMPT_PATH)

    panel_mode = "smoke" if args.mode == "smoke" else "formal"
    records = build_records(gate, source_dir, panel_mode)
    if panel_mode == "formal" and args.experiment_track == TRACK_LIME_SUPPLEMENT:
        records = select_lime_supplement_records(records)
    plan = build_plan(records, panel_mode, args.experiment_track)
    bounds = summarize_plan(plan)
    cost_estimate = estimate_deepseek_cost(plan, records, source_dir, protocol)
    cost_estimate["experiment_track"] = args.experiment_track
    if args.mode == "estimate":
        print(json.dumps({"experiment_track": args.experiment_track, "plan_summary": bounds, "cost_estimate": cost_estimate}, ensure_ascii=False, indent=2))
        return 0
    if args.experiment_track in TRACK_OUTPUTS:
        default_output = TRACK_OUTPUTS[args.experiment_track][args.mode if args.mode in {"dry-run", "smoke"} else "formal"]
    else:
        default_output = DEFAULT_DRY_OUTPUT if args.mode == "dry-run" else (DEFAULT_SMOKE_OUTPUT if args.mode == "smoke" else DEFAULT_FORMAL_OUTPUT)
    output = _absolute(root, args.output_dir or default_output)
    prior_limits: Mapping[str, Any] = {}
    if args.mode == "validate" and (output / "run_identity.json").is_file():
        prior_limits = _load_json(output / "run_identity.json").get("budget_limits") or {}
    max_api_attempts = args.max_api_attempts if args.max_api_attempts is not None else int(prior_limits.get("max_api_attempts") or bounds["api_attempt_upper_bound"])
    max_total_tokens = args.max_total_tokens if args.max_total_tokens is not None else int(prior_limits.get("max_total_tokens") or bounds["token_upper_bound"])
    if max_api_attempts <= 0 or max_api_attempts > int(bounds["api_attempt_upper_bound"]):
        raise ValueError("max-api-attempts must be positive and no greater than the frozen upper bound")
    if max_total_tokens <= 0 or max_total_tokens > int(bounds["token_upper_bound"]):
        raise ValueError("max-total-tokens must be positive and no greater than the frozen upper bound")

    identity = build_run_identity(root, gate, plan, panel_mode, args.experiment_track, cost_estimate, max_api_attempts, max_total_tokens)

    if args.mode == "validate":
        payload = _validate_output(output, records, plan, identity, args.experiment_track)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["status"] == "PASS" else 2

    confirmation = FORMAL_CONFIRMATIONS[args.experiment_track]
    if args.mode == "formal" and args.confirm_formal != confirmation:
        raise ValueError(f"formal mode requires --confirm-formal {confirmation}")
    _prepare_output(output, args.resume, args.script_managed_output)
    _write_package_inputs(output, records, plan, identity, args.resume)
    dry_manifest = {
        "schema_version": "eddc-fixed-decision-xai-dry-run-v1",
        "material_passport": {
            "origin_skill": "experiment-agent",
            "origin_mode": "plan",
            "origin_date": "2026-09-06",
            "verification_status": "VERIFIED_LOCAL_STATIC",
            "version_label": "code_plan_v1",
        },
        "stage1_gate": {key: value for key, value in gate.items() if key != "panels"},
        "mode_plan": panel_mode,
        "experiment_track": args.experiment_track,
        "plan_summary": bounds,
        "cost_estimate": cost_estimate,
        "network_backend_instantiated": False,
        "credentials_read": False,
        "real_execution_started": False,
        "output_dir": output.as_posix(),
    }
    write_json(output / "dry_run_manifest.json", dry_manifest)
    if args.mode == "dry-run":
        print(json.dumps(dry_manifest, ensure_ascii=False, indent=2))
        return 0

    pipeline_factory, posthoc_factory = _real_factories(root, protocol)
    manifest = run_plan(
        plan,
        records,
        output,
        identity,
        pipeline_factory,
        posthoc_factory,
        prompt,
        max_api_attempts,
        max_total_tokens,
        panel_mode,
    )
    protected_after = stage1_gate(manifest_dir, source_dir, root)
    if protected_after["protected_files"] != gate["protected_files"] or protected_after["stage1_run_identity_hash"] != gate["stage1_run_identity_hash"]:
        raise RuntimeError("source or protected online identity changed during execution")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if manifest["run_status"] == "completed":
        return 0
    if manifest["run_status"] == "interrupted":
        return 130
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
