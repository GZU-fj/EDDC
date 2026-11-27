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
from eddc.restore_shadow import (  # noqa: E402
    build_restore_retarget_candidate_pool,
    build_restore_retarget_context,
)


def metadata() -> dict:
    return {
        "policy_metadata_available": True,
        "policy_metadata_source": POLICY_METADATA_SOURCE,
        "policy_metadata_instrumentation": POLICY_METADATA_INSTRUMENTATION,
        "restore_probability_status": "available",
        "restore_target": "host-b",
        "restore_type_prob": 0.30,
        "top1_host_action_type_prob": 0.35,
        "restore_type_relative_prob": 0.30 / 0.35,
        "restore_type_rank": 2,
        "restore_type_support_available": True,
        "restore_type_support_passed": True,
        "restore_target_support": [
            {
                "hostname": "host-a",
                "target_given_restore_prob": 0.60,
                "relative_restore_target_prob": 1.0,
                "restore_target_rank": 1,
            },
            {
                "hostname": "host-b",
                "target_given_restore_prob": 0.40,
                "relative_restore_target_prob": 0.80,
                "restore_target_rank": 2,
            },
        ],
    }


class RestoreShadowTests(unittest.TestCase):
    def test_restore_impact_pool_contains_only_top_three_strong_candidates(self):
        policy = metadata()
        policy["restore_target_support"] = [
            {
                "hostname": hostname,
                "target_given_restore_prob": probability,
                "relative_restore_target_prob": probability / 0.4,
                "restore_target_rank": rank,
            }
            for rank, (hostname, probability) in enumerate(
                (("host-a", 0.4), ("host-c", 0.38), ("host-d", 0.36), ("host-e", 0.34)),
                start=1,
            )
        ]
        events = [
            {
                "host": hostname,
                "confidence_cap": 80,
                "local_compromise_level": "admin",
                "age_steps": age,
            }
            for age, hostname in enumerate(("host-a", "host-c", "host-d", "host-e"))
        ]

        pool = build_restore_retarget_candidate_pool(
            action="Restore host:host-b",
            policy_metadata=policy,
            structured_local_events=events,
        )

        self.assertEqual(len(pool), 3)
        self.assertEqual(
            [candidate["hostname"] for candidate in pool],
            ["host-a", "host-c", "host-d"],
        )

    def test_strong_candidate_enables_strict_retarget(self):
        context = build_restore_retarget_context(
            action="Restore host:host-b",
            restore_evidence_gate={"decision": "revise", "reason": "no_evidence"},
            policy_metadata=metadata(),
            structured_local_events=[
                {
                    "host": "host-a",
                    "confidence_cap": 80,
                    "local_compromise_level": "admin",
                    "suggested_stage": "installation",
                    "age_steps": 1,
                }
            ],
            graph_trace=None,
        )

        self.assertTrue(context["restore_retarget_eligible"])
        self.assertEqual(context["mode"], "restore_retarget")
        self.assertEqual(
            [item["hostname"] for item in context["restore_retarget_candidates"]],
            ["host-a"],
        )
        self.assertFalse(context["restore_retarget_applied"])

    def test_medium_and_graph_evidence_remain_shadow_only(self):
        context = build_restore_retarget_context(
            action="Restore host:host-b",
            restore_evidence_gate={"decision": "revise"},
            policy_metadata=metadata(),
            structured_local_events=[
                {
                    "host": "host-a",
                    "confidence_cap": 80,
                    "local_compromise_level": "unknown",
                    "suggested_stage": "installation",
                    "age_steps": 0,
                }
            ],
            graph_trace={
                "available": True,
                "signals": [
                    {
                        "target": "host-a",
                        "provenance": "trusted_local",
                        "signal_type": "compromised",
                        "age": 10,
                        "local_signal_count": 1,
                        "remote_signal_count": 0,
                        "topology_only": False,
                    }
                ],
            },
        )

        self.assertFalse(context["restore_retarget_eligible"])
        self.assertEqual(context["restore_retarget_candidates"], [])
        self.assertEqual(
            [item["hostname"] for item in context["restore_shadow_candidates"]],
            ["host-a"],
        )

    def test_untrusted_metadata_and_remote_graph_never_enable_retarget(self):
        untrusted = metadata()
        untrusted["policy_metadata_source"] = "reason_text"
        context = build_restore_retarget_context(
            action="Restore host:host-b",
            restore_evidence_gate={"decision": "revise"},
            policy_metadata=untrusted,
            structured_local_events=[],
            graph_trace={
                "available": True,
                "signals": [
                    {
                        "target": "host-a",
                        "provenance": "trusted_local",
                        "signal_type": "compromised",
                        "age": 0,
                        "local_signal_count": 1,
                        "remote_signal_count": 1,
                        "topology_only": False,
                    }
                ],
            },
        )

        self.assertFalse(context["restore_type_support_available"])
        self.assertFalse(context["restore_retarget_eligible"])
        self.assertEqual(context["restore_shadow_candidates"], [])

    def test_low_type_support_records_candidate_without_enabling_retarget(self):
        low_support = metadata()
        low_support.update(
            restore_type_relative_prob=0.60,
            restore_type_rank=3,
            restore_type_support_passed=False,
        )
        context = build_restore_retarget_context(
            action="Restore host:host-b",
            restore_evidence_gate={"decision": "revise"},
            policy_metadata=low_support,
            structured_local_events=[
                {
                    "host": "host-a",
                    "confidence_cap": 80,
                    "local_compromise_level": "user",
                }
            ],
            graph_trace=None,
        )

        self.assertFalse(context["restore_retarget_eligible"])
        self.assertEqual(len(context["restore_retarget_candidates"]), 1)
        self.assertEqual(
            context["restore_retarget_reason"],
            "restore_type_support_below_threshold",
        )


if __name__ == "__main__":
    unittest.main()
