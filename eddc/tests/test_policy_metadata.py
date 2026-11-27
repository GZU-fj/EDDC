from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EDDC_ROOT = ROOT / "eddc"
if str(EDDC_ROOT) not in sys.path:
    sys.path.insert(0, str(EDDC_ROOT))

from eddc.policy_metadata import (  # noqa: E402
    POLICY_METADATA_INSTRUMENTATION,
    POLICY_METADATA_SOURCE,
)
from eddc.schema import build_rl_generator_context  # noqa: E402

class PolicyMetadataSchemaTests(unittest.TestCase):
    def test_rl_support_uses_available_policy_metadata(self):
        context = build_rl_generator_context(
            candidate_action="Remove host:user0",
            record_metadata={
                "action_id": 2,
                "selected_action_prob": 0.72,
                "selected_action_log_prob": -0.33,
                "policy_entropy": 0.8,
                "top_k_action_ids": [2, 4, 1],
                "top_k_action_probs": [0.72, 0.15, 0.08],
                "policy_metadata_available": True,
                "policy_metadata_source": POLICY_METADATA_SOURCE,
                "policy_metadata_instrumentation": (
                    POLICY_METADATA_INSTRUMENTATION
                ),
                "policy_name": "InductiveGraphPPOAgent",
                "generator_name": "Cybermonic GNN-PPO",
            },
        )

        evidence = context["support_evidence"]
        self.assertIsNotNone(evidence["selected_action_prob"])
        self.assertIsNotNone(evidence["policy_entropy"])
        self.assertEqual(evidence["top_k_rank"], 1)
        self.assertNotEqual(context["support_level"], "unknown")

    def test_rl_support_reports_unavailable_policy_metadata(self):
        context = build_rl_generator_context(
            candidate_action="Monitor",
            record_metadata={
                "policy_metadata_available": False,
                "policy_metadata_source": "unavailable",
                "policy_metadata_unavailable_reason": (
                    "agent_not_supported_for_same_forward_instrumentation"
                ),
            },
        )

        self.assertEqual(context["support_level"], "unknown")
        self.assertFalse(context["diagnostics"]["policy_metadata_available"])
        self.assertEqual(
            context["diagnostics"]["policy_metadata_unavailable_reason"],
            "agent_not_supported_for_same_forward_instrumentation",
        )

    def test_small_absolute_rank_one_probability_has_high_relative_support(self):
        context = build_rl_generator_context(
            candidate_action="Remove host:user0",
            record_metadata={
                "action_id": 2,
                "selected_action_prob": 0.02,
                "policy_entropy": 0.8,
                "top_k_action_ids": [2, 4, 1],
                "top_k_action_probs": [0.02, 0.015, 0.01],
                "policy_metadata_available": True,
                "policy_metadata_source": POLICY_METADATA_SOURCE,
                "policy_metadata_instrumentation": (
                    POLICY_METADATA_INSTRUMENTATION
                ),
            },
        )

        evidence = context["support_evidence"]
        self.assertEqual(evidence["selected_action_prob"], 0.02)
        self.assertEqual(evidence["top1_action_prob"], 0.02)
        self.assertEqual(evidence["relative_action_prob"], 1.0)
        self.assertEqual(context["diagnostics"]["prob_score_basis"], "selected_over_top1")
        self.assertEqual(context["support_level"], "high")

    def test_non_top_k_action_uses_relative_probability_and_low_rank(self):
        context = build_rl_generator_context(
            candidate_action="Remove host:user0",
            record_metadata={
                "action_id": 99,
                "selected_action_prob": 0.005,
                "policy_entropy": 5.0,
                "top_k_action_ids": [2, 4, 1],
                "top_k_action_probs": [0.02, 0.015, 0.01],
                "policy_metadata_available": True,
                "policy_metadata_source": POLICY_METADATA_SOURCE,
                "policy_metadata_instrumentation": (
                    POLICY_METADATA_INSTRUMENTATION
                ),
            },
        )

        self.assertEqual(context["support_evidence"]["selected_action_prob"], 0.005)
        self.assertEqual(context["support_evidence"]["relative_action_prob"], 0.25)
        self.assertIsNone(context["support_evidence"]["top_k_rank"])
        self.assertEqual(context["diagnostics"]["rank_score"], 0.2)
        self.assertEqual(context["support_level"], "low")

    def test_missing_top1_probability_makes_relative_support_unknown(self):
        context = build_rl_generator_context(
            candidate_action="Remove host:user0",
            record_metadata={
                "action_id": 2,
                "selected_action_prob": 0.72,
                "policy_entropy": 0.8,
                "top_k_action_ids": [],
                "top_k_action_probs": [],
                "policy_metadata_available": True,
                "policy_metadata_source": POLICY_METADATA_SOURCE,
                "policy_metadata_instrumentation": (
                    POLICY_METADATA_INSTRUMENTATION
                ),
            },
        )

        self.assertEqual(context["support_level"], "unknown")
        self.assertIsNone(context["support_evidence"]["top1_action_prob"])
        self.assertIsNone(context["support_evidence"]["relative_action_prob"])
        self.assertEqual(
            context["diagnostics"]["relative_probability_unavailable_reason"],
            "top1_action_prob_missing",
        )


if __name__ == "__main__":
    unittest.main()
