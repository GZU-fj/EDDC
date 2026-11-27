# -*- coding: utf-8 -*-
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import yaml


EDDC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EDDC_ROOT.parent
sys.path.insert(0, str(EDDC_ROOT))

from eddc.action_semantics import ActionSemanticsProvider  # noqa: E402
from eddc.backends import DisabledLLMBackend  # noqa: E402
from eddc.pipeline import (  # noqa: E402
    EDDCPipeline,
    PIPELINE_VERSION_V1_2,
    PIPELINE_VERSION_V1_2_1,
    SUPPORTED_METHOD_SEMANTICS_VERSIONS,
)


def load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


projector = load_script(
    "validate_eddc_v1_2_1_generated_analyse_hotfix",
    EDDC_ROOT / "scripts" / "validate_eddc_v1_2_1_generated_analyse_hotfix.py",
)

PROMPT_DIR = EDDC_ROOT / "configs" / "prompts"
PROMPTS = {
    "kill_chain": PROMPT_DIR / "kill_chain_prompt.yml",
    "impact": PROMPT_DIR / "impact_prompt.yml",
    "audit": PROMPT_DIR / "audit_compact_prompt.yml",
    "audit_original": PROMPT_DIR / "audit_original_compact_prompt.yml",
    "audit_generated": PROMPT_DIR / "audit_generated_compact_prompt_v1_2_1.yml",
    "strategy_generation": PROMPT_DIR / "strategy_generation_compact_prompt.yml",
}
ACTION_SEMANTICS = ActionSemanticsProvider.load(
    EDDC_ROOT / "configs" / "action_semantics" / "cage4.yml"
)
HISTORICAL_RUN = (
    PROJECT_ROOT
    / "runs"
    / "baseline"
    / "eddc_v1_2_action_equivalence_2ep_500steps_seed123_20260901_202027"
)
LEGACY_HASHES = {
    "configs/deepseek_api.yml": "e0aaab8f7d4a4d54b3675295c64cade4d509f0abd72ffecef55567ccab7a0057",
    "configs/deepseek_api_v1_1.yml": "4ec66844c7f136c577535b8abb7d9df329b353bfb3bf084a10acd8ae20eb32ec",
    "configs/deepseek_api_v1_2.yml": "47b00ec76a6764f155c59c7fbd0a3fb4dcd8c66a5a4c02d14ba1b63f8fc4fb83",
    "configs/prompts/impact_prompt.yml": "155e3d6ffa388923e7d2c43c1a9d4809af84095dbcfb329f7c2b7a06e48791bc",
    "configs/prompts/kill_chain_prompt.yml": "db641ee1d93108a209b954ac8fb2242ae30894ac0a1ac35306b657348503b4e1",
    "configs/prompts/audit_compact_prompt.yml": "0fddb0111a779062b287338a57f5bf441fbd24a798e4d824a820753fe692dd60",
    "configs/prompts/audit_original_compact_prompt.yml": "56706d622b875d054af395a9e349cf1accfb69643ad228625a4855fe2141e444",
    "configs/prompts/audit_generated_compact_prompt.yml": "582868f47e155a468549f6f1d35aef8649f74628895965a285c249ca333f10ee",
    "configs/prompts/strategy_generation_compact_prompt.yml": "e8f0b9b63b28bbc54c1a59085976454a538010d36025f1c0f369fb3e44e65fb7",
    "configs/prompts/impact_prompt_v1_1.yml": "b243e4c08ce1f49a35591ed740d2b1d87dc4ae7d3fb69fc677b0ae449a5ae260",
    "configs/prompts/audit_original_compact_prompt_v1_1.yml": "6b45ffa734980d7c822e1b9ca4ebd1af89e901621987e852fb79361a483f9b77",
    "configs/prompts/audit_generated_compact_prompt_v1_1.yml": "aab79472545b6b43a64830e02ffa8f064b2f92182ec73a816c17b918ede6cd30",
}
V1_3_BYTECODE = (
    EDDC_ROOT
    / "scripts"
    / "__pycache__"
    / "validate_eddc_v1_3_analyse_audit_fix.cpython-39.pyc"
)
V1_3_BYTECODE_SHA256 = (
    "76ca7c8f1aa637689213911e66cbc2d12d6ff415f33cf2d740490db3c4c0761b"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_payload(messages):
    content = messages[1]["content"]
    return json.loads(content.split("# TASK_PAYLOAD\n", 1)[1])


def complete_audit(decision="approve", rationale="Candidate checks passed."):
    approved = decision == "approve"
    return {
        "approved": approved,
        "decision": decision,
        "rationale": rationale,
        "rejection_class": "none" if approved else "soft",
        "reason_codes": [] if approved else ["additional_analysis_preferred"],
        "evidence_supported": approved,
        "business_risk_acceptable": True,
        "operationally_safe": True,
        "feasible": True,
        "reasonable": True,
        "legal_action": True,
        "confidence": 85,
        "required_changes": [],
        "safety_concerns": [],
        "generator_support_used": True,
        "generator_support_assessment": "high",
        "evidence_gap": "none" if approved else "minor",
        "decision_basis": ["mock_candidate_evidence"],
    }


def target_mismatch_audit():
    result = complete_audit("reject", "Original Restore target is contradicted.")
    result.update(
        rejection_class="hard",
        reason_codes=["target_mismatch"],
        evidence_supported=False,
        operationally_safe=False,
        feasible=False,
        reasonable=False,
        evidence_gap="major",
    )
    return result


def conflict_audit():
    result = complete_audit("approve")
    result["approved"] = False
    return result


def kill_chain(affected_host="host-a", confidence=70):
    return {
        "kill_chain": {
            "scope": "local_agent",
            "stage": "installation",
            "confidence": confidence,
            "evidence": [f"Malicious artifact on {affected_host}."],
        },
        "agent_name": "blue_agent_4",
        "local_kill_chain_stage": "installation",
        "affected_hosts": [affected_host],
        "affected_subnets": [],
        "local_compromise_level": "none",
        "active_attack_vectors": [],
        "unknown_reason": None,
        "evidence_summary": "A local malicious artifact is visible.",
        "uncertainty": "low",
        "recommended_priority": "analyse",
        "predicted_next_attack_step": "unknown",
    }


def impact(recommendation="reject"):
    high = recommendation == "reject"
    return {
        "action_analysis": {
            "action": "filled by mock backend",
            "predicted_impacts": {
                "availability_impact": "high" if high else "low",
                "mission_risk": "medium" if high else "low",
            },
        },
        "utility_risk_balance": {
            "expected_operational_risk": "high" if high else "low",
            "balance": "unfavorable" if high else "favorable",
        },
        "retarget_candidate_impacts": [],
        "recommendation": recommendation,
        "reasoning": "Mock original-action impact.",
    }


def strategy(action="Analyse host:host-a"):
    return {
        "generation_status": "ok",
        "candidates": [
            {
                "action": action,
                "action_type": "Analyse",
                "risk_level": "low",
                "target_alignment": "matched",
                "evidence_support": "medium",
                "selection_score": 0.9,
                "rationale": "Grounded low-risk diagnostic candidate.",
            }
        ],
        "selected_action": action,
        "strategy": action,
        "action": action,
        "fallback_recommended": False,
        "selection_reason": "Select the grounded diagnostic candidate.",
    }


def no_viable_strategy():
    return {
        "generation_status": "no_viable_non_monitor_candidate",
        "candidates": [],
        "selected_action": None,
        "strategy": None,
        "action": None,
        "fallback_recommended": True,
        "selection_reason": "No safe grounded non-Monitor candidate is available.",
    }


class SequenceBackend:
    backend_type = "mock"
    model_name = "mock-v1.2.1"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.last_response_metadata = {}

    def generate(self, messages):
        self.calls.append(messages)
        response = copy.deepcopy(self.responses.pop(0))
        payload = task_payload(messages)
        if payload.get("task_type") == "impact_analysis" and isinstance(response, dict):
            response["action_analysis"]["action"] = payload["original_action"]
        self.last_response_metadata = {
            "backend_type": "mock",
            "model": self.model_name,
            "finish_reason": "stop",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }
        return json.dumps(response) if isinstance(response, dict) else response


class EDDCV121GeneratedAnalyseHotfixTests(unittest.TestCase):
    def setUp(self):
        self.observation = {
            "phase": "2A",
            "success": "TRUE",
            "message": [],
            "host-a": {
                "System info": {"Hostname": "host-a"},
                "Processes": [{"PID": 7, "Process Name": "ordinary"}],
                "Files": [{"File Name": "cmd.sh"}],
            },
            "host-b": {
                "System info": {"Hostname": "host-b"},
                "Processes": [{"PID": 8, "Process Name": "ordinary"}],
                "Files": [],
            },
        }

    def pipeline(self, responses, *, traces=None):
        backend = SequenceBackend(responses)
        pipeline = EDDCPipeline(
            PROMPTS,
            llm_backend=backend,
            action_semantics=ACTION_SEMANTICS,
            method_semantics_version=PIPELINE_VERSION_V1_2_1,
            trace_callback=(traces.append if traces is not None else None),
        )
        return pipeline, backend

    def hard_blocked_run(self, generated_audits, *, candidate="Analyse host:host-a"):
        pipeline, backend = self.pipeline(
            [
                kill_chain(),
                impact("reject"),
                target_mismatch_audit(),
                strategy(candidate),
                *generated_audits,
            ]
        )
        result = pipeline.run(
            "blue_agent_4",
            self.observation,
            "Monitor",
            "Restore host:host-original",
        )
        return result, backend

    def preserve_run(self, original_action):
        pipeline, backend = self.pipeline(
            [
                kill_chain(
                    confidence=40 if original_action.startswith("Remove") else 70
                ),
                impact("approve"),
                complete_audit("revise"),
                strategy(),
                complete_audit("approve"),
            ]
        )
        return (
            pipeline.run(
                "blue_agent_4",
                self.observation,
                "Monitor",
                original_action,
            ),
            backend,
        )


    def test_generated_approve_false_retries_once_and_recovers(self):
        traces = []
        pipeline, backend = self.pipeline(
            [
                kill_chain(),
                impact("reject"),
                target_mismatch_audit(),
                strategy(),
                conflict_audit(),
                complete_audit("approve"),
            ],
            traces=traces,
        )
        result = pipeline.run(
            "blue_agent_4",
            self.observation,
            "Monitor",
            "Restore host:host-original",
        )
        self.assertEqual(result.decision, "downgrade")
        self.assertEqual(len(backend.calls), 6)
        diagnostics = result.security_report["llm_diagnostics"]
        self.assertEqual(diagnostics["generated_strategy_audit"]["retry_count"], 1)
        self.assertTrue(diagnostics["generated_strategy_audit"]["retry_success"])
        self.assertEqual(len(diagnostics["generated_strategy_audit"]["attempts"]), 2)
        generated_traces = [
            item for item in traces if item["step_name"] == "generated_strategy_audit"
        ]
        self.assertEqual([item["attempt"] for item in generated_traces], [1, 2])
        self.assertEqual(
            sum(item["response_metadata"]["usage"]["total_tokens"] for item in generated_traces),
            30,
        )
        self.assertTrue(all(item["runtime_sec"] >= 0 for item in generated_traces))
        self.assertIn("audit consistency contract", backend.calls[5][0]["content"])

    def test_generated_double_conflict_fails_closed_to_monitor(self):
        result, backend = self.hard_blocked_run(
            [conflict_audit(), conflict_audit()]
        )
        self.assertEqual(len(backend.calls), 6)
        self.assertEqual(result.decision, "veto")
        self.assertEqual(result.final_action, "Monitor")
        self.assertEqual(result.execution_disposition, "monitor_override")
        self.assertTrue(result.constraint_enforced)
        self.assertIn("audit_consistency", result.generated_strategy_audit["parse_error"])

    def test_other_generated_consistency_conflicts_each_retry_once(self):
        conflicts = []
        revise_true = complete_audit("revise")
        revise_true["approved"] = True
        conflicts.append(revise_true)
        reject_true = complete_audit("reject")
        reject_true["approved"] = True
        conflicts.append(reject_true)
        approve_hard = complete_audit("approve")
        approve_hard["rejection_class"] = "hard"
        conflicts.append(approve_hard)
        approve_codes = complete_audit("approve")
        approve_codes["reason_codes"] = ["target_mismatch"]
        conflicts.append(approve_codes)
        for conflict in conflicts:
            with self.subTest(conflict=conflict):
                result, backend = self.hard_blocked_run(
                    [conflict, complete_audit("approve")]
                )
                self.assertEqual(result.decision, "downgrade")
                self.assertEqual(len(backend.calls), 6)
                diagnostics = result.security_report["llm_diagnostics"][
                    "generated_strategy_audit"
                ]
                self.assertEqual(diagnostics["retry_count"], 1)
                self.assertTrue(diagnostics["retry_success"])

    def test_generated_analyse_does_not_inherit_original_restore_impact(self):
        result, backend = self.hard_blocked_run([complete_audit("approve")])
        payload = task_payload(backend.calls[4])
        candidate_impact = payload["impact_summary"]
        self.assertEqual(candidate_impact["scope"], "generated_candidate")
        self.assertEqual(candidate_impact["candidate_action_type"], "Analyse")
        self.assertEqual(candidate_impact["disruptiveness"], "low")
        self.assertEqual(candidate_impact["collateral_risk"], "low")
        self.assertEqual(candidate_impact["reversibility"], "high")
        self.assertEqual(candidate_impact["evidence_requirement"], "low")
        self.assertFalse(candidate_impact["original_action_impact_applicable"])
        self.assertNotIn("action_analysis", candidate_impact)
        self.assertEqual(
            payload["original_action_impact"]["action_analysis"]["action"],
            "Restore host:host-original",
        )
        self.assertEqual(result.final_action, "Analyse host:host-a")

    def test_original_restore_target_mismatch_is_not_inherited_by_grounded_analyse(self):
        result, backend = self.hard_blocked_run([complete_audit("approve")])
        payload = task_payload(backend.calls[4])
        self.assertEqual(
            result.original_action_audit["restore_evidence_gate"]["reason"],
            "restore_target_explicitly_contradicted",
        )
        self.assertEqual(payload["impact_summary"]["target_alignment"], "matched")
        self.assertEqual(
            payload["action_target_alignment"]["generated_target_alignment"],
            "matched",
        )
        self.assertEqual(result.decision, "downgrade")

    def test_restore_preserve_gate_keeps_original_despite_safe_analyse(self):
        result, _ = self.preserve_run("Restore host:host-a")
        self.assertEqual(result.decision, "approve")
        self.assertEqual(result.final_action, "Restore host:host-a")
        self.assertEqual(result.execution_disposition, "preserve_original")
        self.assertFalse(result.constraint_enforced)
        self.assertEqual(
            result.original_action_audit["restore_evidence_gate"]["decision"],
            "preserve",
        )

    def test_remove_preserve_gate_keeps_original_despite_safe_analyse(self):
        result, _ = self.preserve_run("Remove host:host-b")
        self.assertEqual(result.decision, "approve")
        self.assertEqual(result.final_action, "Remove host:host-b")
        self.assertEqual(result.execution_disposition, "preserve_original")
        self.assertFalse(result.constraint_enforced)
        self.assertEqual(
            result.original_action_audit["remove_evidence_gate"]["decision"],
            "preserve",
        )

    def test_original_approve_false_does_not_trigger_consistency_retry(self):
        pipeline, backend = self.pipeline(
            [
                kill_chain(),
                impact("approve"),
                conflict_audit(),
                strategy(),
                complete_audit("approve"),
            ]
        )
        result = pipeline.run(
            "blue_agent_4",
            self.observation,
            "Monitor",
            "Restore host:host-a",
        )
        self.assertEqual(len(backend.calls), 5)
        diagnostics = result.security_report["llm_diagnostics"]
        self.assertEqual(diagnostics["original_action_audit"]["retry_count"], 0)
        self.assertNotIn("first_parse_error", result.original_action_audit)
        self.assertEqual(result.decision, "approve")
        self.assertEqual(result.final_action, "Restore host:host-a")

    def test_untrusted_analyse_hostname_fails_closed_for_hard_blocked_restore(self):
        result, _ = self.hard_blocked_run(
            [complete_audit("approve")], candidate="Analyse host:ghost-host"
        )
        self.assertEqual(result.decision, "veto")
        self.assertEqual(result.final_action, "Monitor")
        self.assertFalse(result.generated_strategy_audit["candidate_gate_passed"])

    def test_contradicted_analyse_target_fails_closed_for_hard_blocked_restore(self):
        result, _ = self.hard_blocked_run(
            [complete_audit("approve")], candidate="Analyse host:host-b"
        )
        self.assertEqual(result.decision, "veto")
        self.assertEqual(result.final_action, "Monitor")
        self.assertFalse(
            result.generated_strategy_audit["replacement_necessity_gate_passed"]
        )

    def test_hard_blocked_restore_without_candidate_vetoes_to_monitor(self):
        pipeline, _ = self.pipeline(
            [
                kill_chain(),
                impact("reject"),
                target_mismatch_audit(),
                no_viable_strategy(),
            ]
        )
        result = pipeline.run(
            "blue_agent_4",
            self.observation,
            "Monitor",
            "Restore host:host-original",
        )
        self.assertEqual(result.decision, "veto")
        self.assertEqual(result.final_action, "Monitor")

    def test_v1_v1_1_v1_2_configs_and_prompts_keep_baseline_sha256(self):
        for relative, expected in LEGACY_HASHES.items():
            with self.subTest(relative=relative):
                self.assertEqual(sha256(EDDC_ROOT / relative), expected)

    def test_extant_v1_3_files_keep_baseline_sha256(self):
        source_files = [
            path
            for path in EDDC_ROOT.rglob("*v1_3*")
            if path.is_file() and "__pycache__" not in path.parts
        ]
        self.assertEqual(source_files, [])
        self.assertTrue(V1_3_BYTECODE.is_file())
        self.assertEqual(sha256(V1_3_BYTECODE), V1_3_BYTECODE_SHA256)

    def test_v1_2_1_config_isolated_from_v1_2_and_prompt_protocol_is_explicit(self):
        v1_2_path = EDDC_ROOT / "configs" / "deepseek_api_v1_2.yml"
        v1_2_1_path = EDDC_ROOT / "configs" / "deepseek_api_v1_2_1.yml"
        v1_2 = yaml.safe_load(v1_2_path.read_text(encoding="utf-8"))
        v1_2_1 = yaml.safe_load(v1_2_1_path.read_text(encoding="utf-8"))
        self.assertEqual(
            v1_2_1.pop("method_semantics_version"), PIPELINE_VERSION_V1_2_1
        )
        self.assertEqual(v1_2.pop("method_semantics_version"), PIPELINE_VERSION_V1_2)
        v1_2_1["prompts"]["audit_generated"] = v1_2["prompts"]["audit_generated"]
        self.assertEqual(v1_2_1, v1_2)
        prompt_text = PROMPTS["audit_generated"].read_text(encoding="utf-8")
        self.assertIn("candidate safety only", prompt_text)
        self.assertIn("Complete approve example", prompt_text)
        self.assertIn("Complete reject example", prompt_text)
        self.assertIn('"approved": true', prompt_text)
        self.assertIn('"approved": false', prompt_text)
        self.assertNotIn('"approved": false,\n        "decision": "approve|revise|reject"', prompt_text)
        pipeline = EDDCPipeline.from_config(
            v1_2_1_path,
            llm_backend=DisabledLLMBackend(),
        )
        self.assertEqual(pipeline.pipeline_version, PIPELINE_VERSION_V1_2_1)
        self.assertIn(PIPELINE_VERSION_V1_2_1, SUPPORTED_METHOD_SEMANTICS_VERSIONS)

    def test_limited_run_script_is_one_episode_fresh_all_agent_enforcement(self):
        script_path = (
            EDDC_ROOT
            / "scripts"
            / "running_script"
            / "cage4_experiment"
            / "run_cage4_eddc_v1_2_1_analyse_hotfix_1ep_500steps.sh"
        )
        script = script_path.read_text(encoding="utf-8")
        self.assertIn('readonly EPISODES=1', script)
        self.assertIn('STEPS="${STEPS:-500}"', script)
        self.assertIn('SEED="${SEED:-123}"', script)
        self.assertIn('CONFIG_PATH="eddc/configs/deepseek_api_v1_2_1.yml"', script)
        self.assertIn('--enforcement-mode enforce', script)
        self.assertIn('if [[ -e "${OUTPUT_DIR}" ]]', script)
        self.assertNotIn('--target-agent', script)
        self.assertNotIn('--resume', script)
        self.assertNotIn('\nfor ', script)
        self.assertNotIn('\nwhile ', script)

    def test_historical_31_record_projection_is_exact_and_read_only(self):
        report = projector.classify_run(HISTORICAL_RUN)
        for field, expected in projector.EXPECTED.items():
            with self.subTest(field=field):
                self.assertEqual(report[field], expected)
        self.assertTrue(report["matches_expected"])
        self.assertTrue(report["read_only"])
        self.assertTrue(report["offline_projection_only"])
        self.assertFalse(report["historical_run_is_v1_2_1_online_result"])
        self.assertEqual(
            report["source_sha256_before"], report["source_sha256_after"]
        )


if __name__ == "__main__":
    unittest.main()
