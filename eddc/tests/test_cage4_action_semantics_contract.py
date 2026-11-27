from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EDDC_ROOT = ROOT / "eddc"
if str(EDDC_ROOT) not in sys.path:
    sys.path.insert(0, str(EDDC_ROOT))

from eddc.action_semantics import ActionSemanticsProvider  # noqa: E402
from eddc.schema import normalize_generated_strategy  # noqa: E402


PUBLIC_PROMPT_DIR = EDDC_ROOT / "configs" / "prompts"
PACKAGE_PROMPT_DIR = EDDC_ROOT / "eddc" / "configs" / "prompts"
SEMANTICS_PATH = EDDC_ROOT / "configs" / "action_semantics" / "cage4.yml"


class Cage4SaferAlternativesContractTests(unittest.TestCase):
    def prompt_text(self, name: str) -> str:
        return (PUBLIC_PROMPT_DIR / name).read_text(encoding="utf-8")

    def test_environment_effect_is_optional_and_cage4_semantics_are_exact(self):
        legacy = {
            "category": "diagnostic",
            "target_scope": "host",
            "disruptiveness": "low",
            "reversibility": "high",
            "collateral_risk": "low",
            "evidence_requirement": "low",
            "default_risk_tier": "low",
            "safer_alternatives": [],
            "explanation_policy": "Legacy semantics without an environment effect.",
        }
        legacy_provider = ActionSemanticsProvider(
            enabled=True, actions={"Legacy": legacy}
        )
        self.assertNotIn("environment_effect", legacy_provider.lookup("Legacy"))

        provider = ActionSemanticsProvider.load(SEMANTICS_PATH)
        remove = provider.lookup("Remove host:host-a")
        restore = provider.lookup("Restore host:host-a")
        self.assertEqual(
            {
                key: remove[key]
                for key in (
                    "disruptiveness",
                    "reversibility",
                    "collateral_risk",
                    "evidence_requirement",
                )
            },
            {
                "disruptiveness": "medium_high",
                "reversibility": "medium",
                "collateral_risk": "medium",
                "evidence_requirement": "moderate_to_high",
            },
        )
        self.assertEqual(
            {
                key: restore[key]
                for key in (
                    "disruptiveness",
                    "reversibility",
                    "collateral_risk",
                    "evidence_requirement",
                )
            },
            {
                "disruptiveness": "high",
                "reversibility": "limited",
                "collateral_risk": "high",
                "evidence_requirement": "strong",
            },
        )
        self.assertEqual(
            remove["environment_effect"],
            {
                "mechanism": "suspicious_process_remediation",
                "host_isolation": False,
                "host_reimage": False,
                "host_shutdown": False,
                "duration_ticks": 3,
                "direct_cost": 0,
            },
        )
        self.assertEqual(restore["environment_effect"]["mechanism"], "full_host_reimage")
        self.assertTrue(restore["environment_effect"]["host_reimage"])
        self.assertTrue(restore["environment_effect"]["downtime_expected"])
        self.assertEqual(restore["environment_effect"]["duration_ticks"], 5)
        self.assertEqual(restore["environment_effect"]["direct_cost"], -1)

    def test_effective_prompts_constrain_remove_and_restore_meanings(self):
        for name in (
            "impact_prompt.yml",
            "audit_compact_prompt.yml",
            "strategy_generation_compact_prompt.yml",
        ):
            prompt = self.prompt_text(name)
            with self.subTest(name=name):
                self.assertIn("suspicious user-level processes", prompt)
                self.assertIn("remove host from network", prompt)
                self.assertIn("full host reimage", prompt)
                self.assertIn("downtime", prompt)
                self.assertIn("duration=5", prompt)
                self.assertIn("cost=-1", prompt)
                self.assertIn("not attack evidence", prompt)

    def test_allow_traffic_zone_exposes_groundable_host_alternatives(self):
        provider = ActionSemanticsProvider.load(SEMANTICS_PATH)

        allow = provider.lookup("AllowTrafficZone subnet:admin_network_subnet")
        block = provider.lookup("BlockTrafficZone subnet:admin_network_subnet")

        self.assertEqual(
            allow["safer_alternatives"],
            ["Analyse", "DeployDecoy"],
        )
        self.assertNotIn("BlockTrafficZone", allow["safer_alternatives"])
        self.assertEqual(
            block["safer_alternatives"],
            ["Analyse", "DeployDecoy"],
        )
        self.assertNotIn("AllowTrafficZone", block["safer_alternatives"])

        for action_type in (
            "Analyse",
            "DeployDecoy",
            "Remove",
            "Restore",
            "BlockTrafficZone",
            "AllowTrafficZone",
        ):
            self.assertNotIn(
                "Monitor",
                provider.lookup(action_type)["safer_alternatives"],
            )

    def test_network_controls_are_permissive_but_still_require_audit(self):
        provider = ActionSemanticsProvider.load(SEMANTICS_PATH)

        for action_type in ("BlockTrafficZone", "AllowTrafficZone"):
            semantics = provider.lookup(
                f"{action_type} subnet:admin_network_subnet"
            )
            self.assertEqual(semantics["default_risk_tier"], "medium")
            self.assertEqual(semantics["evidence_requirement"], "low")
            self.assertEqual(semantics["disruptiveness"], "low_to_medium")
            self.assertEqual(semantics["reversibility"], "high")
            self.assertEqual(semantics["collateral_risk"], "medium")
            self.assertFalse(
                provider.is_low_risk_auto_approve(
                    f"{action_type} subnet:admin_network_subnet"
                )
            )

    def test_grounded_affected_host_accepts_low_risk_candidates(self):
        host = "public_access_zone_subnet_server_host_3"
        kill_chain_context = {
            "affected_hosts": [host],
            "affected_subnets": ["public_access_zone_subnet"],
        }

        for action_type in ("Analyse", "DeployDecoy"):
            with self.subTest(action_type=action_type):
                action = f"{action_type} host:{host}"
                normalized = normalize_generated_strategy(
                    {
                        "generation_status": "ok",
                        "candidates": [
                            {
                                "action": action,
                                "action_type": action_type,
                                "risk_level": "low",
                                "target_alignment": "matched",
                                "evidence_support": "low",
                                "selection_score": 0.8,
                                "rationale": "Current-agent evidence grounds the host.",
                            }
                        ],
                        "selected_action": action,
                        "strategy": action,
                        "action": action,
                        "fallback_recommended": False,
                        "selection_reason": "Grounded low-risk alternative.",
                    },
                    kill_chain_context=kill_chain_context,
                )

                self.assertEqual(normalized["generation_status"], "ok")
                self.assertEqual(normalized["action"], action)
                self.assertTrue(normalized["grammar_legal"])
                self.assertFalse(normalized["fallback_recommended"])

    def test_subnet_only_context_requires_no_viable_instead_of_invented_host(self):
        strategy_prompt = self.prompt_text("strategy_generation_compact_prompt.yml")

        self.assertIn("Never convert host and subnet scopes", strategy_prompt)
        self.assertIn("cannot invent", strategy_prompt)
        self.assertIn("no safe grounded non-Monitor candidate", strategy_prompt)

        normalized = normalize_generated_strategy(
            {
                "generation_status": "no_viable_non_monitor_candidate",
                "candidates": [],
                "selected_action": None,
                "strategy": None,
                "action": None,
                "fallback_recommended": True,
                "selection_reason": (
                    "No safe, grounded, non-Monitor candidate action is available."
                ),
            },
            kill_chain_context={
                "affected_hosts": [],
                "affected_subnets": ["restricted_zone_a_subnet"],
            },
            original_action=(
                "BlockTrafficZone from:internet_subnet "
                "to:restricted_zone_a_subnet"
            ),
        )

        self.assertEqual(
            normalized["generation_status"],
            "no_viable_non_monitor_candidate",
        )
        self.assertIsNone(normalized["action"])
        self.assertTrue(normalized["fallback_recommended"])

    def test_remote_only_cannot_support_remove_or_restore(self):
        strategy_prompt = self.prompt_text("strategy_generation_compact_prompt.yml")
        audit_prompt = self.prompt_text("audit_compact_prompt.yml")

        self.assertIn("Remote reporters", strategy_prompt)
        self.assertIn("satisfy Remove/Restore evidence", strategy_prompt)
        self.assertIn("Remote-only evidence cannot support", audit_prompt)
        self.assertIn("local Remove or Restore", audit_prompt)

    def test_monitor_missing_target_and_illegal_actions_remain_rejected(self):
        cases = (
            ("Monitor", "Monitor"),
            ("Restore host:", "Restore"),
            (
                "Quarantine host:public_access_zone_subnet_server_host_3",
                "Quarantine",
            ),
        )

        for action, invalid_type in cases:
            with self.subTest(action=action):
                normalized = normalize_generated_strategy({"action": action})
                self.assertEqual(
                    normalized["generation_status"],
                    "no_viable_non_monitor_candidate",
                )
                self.assertIsNone(normalized["selected_action"])
                self.assertIsNone(normalized["action"])
                self.assertTrue(normalized["fallback_recommended"])
                self.assertTrue(normalized["invalid_generated_action"])
                self.assertEqual(
                    normalized["invalid_generated_action_type"],
                    invalid_type,
                )
                self.assertFalse(normalized["grammar_legal"])

    def test_prompts_enforce_scope_grounding_and_opposite_network_intent(self):
        strategy_prompt = self.prompt_text("strategy_generation_compact_prompt.yml")
        audit_prompt = self.prompt_text("audit_compact_prompt.yml")
        impact_prompt = self.prompt_text("impact_prompt.yml")

        self.assertIn("Host actions use only", strategy_prompt)
        self.assertIn("affected_hosts", strategy_prompt)
        self.assertIn("affected_subnets", strategy_prompt)
        self.assertIn("BlockTrafficZone and AllowTrafficZone", strategy_prompt)
        self.assertIn("Monitor is controller-only", strategy_prompt)
        self.assertIn("Monitor is controller-only", audit_prompt)
        for prompt in (impact_prompt, audit_prompt):
            self.assertIn("BlockTrafficZone", prompt)
            self.assertIn("AllowTrafficZone", prompt)
            self.assertIn("missing positive", prompt)
            self.assertIn("intrusion", prompt)
            self.assertIn("high/critical", prompt)

    def test_public_and_package_prompt_copies_match(self):
        for name in (
            "strategy_generation_compact_prompt.yml",
            "audit_compact_prompt.yml",
        ):
            public = (PUBLIC_PROMPT_DIR / name).read_text(encoding="utf-8")
            package = (PACKAGE_PROMPT_DIR / name).read_text(encoding="utf-8")
            self.assertEqual(public, package)


if __name__ == "__main__":
    unittest.main()
