from __future__ import annotations

import unittest

from eddc.metrics import EDDCMetrics


EXTENDED_COUNT_FIELDS = (
    "semantic_veto_count",
    "fail_closed_veto_count",
    "strategy_generation_attempted_count",
    "viable_strategy_generated_count",
    "no_viable_strategy_count",
    "generated_strategy_audit_attempted_count",
    "generated_strategy_audit_approved_count",
    "fail_closed_count",
    "fail_closed_due_to_no_viable_strategy_count",
    "fail_closed_due_to_parse_error_count",
    "fail_closed_due_to_generated_audit_rejection_count",
    "pre_audit_fail_closed_count",
    "fail_closed_due_to_kill_chain_error_count",
    "fail_closed_due_to_impact_error_count",
    "fail_closed_due_to_original_audit_error_count",
    "initial_parse_error_count",
    "retry_recovered_count",
    "terminal_parse_error_count",
)


def total_alias(field: str) -> str:
    return f"total_{field[:-6]}"


class EDDCMetricsStrategyGenerationTests(unittest.TestCase):
    @staticmethod
    def episode_for(result):
        metrics = EDDCMetrics()
        metrics.record_step(result)
        return metrics.compute_episode_metrics()

    def test_no_viable_strategy_is_not_counted_as_viable(self):
        metrics = EDDCMetrics()
        metrics.record_step(
            {
                "decision": "veto",
                "enforcement_reason": "preserve_original_after_generation_failure",
                "fallback_reason": "no_viable_non_monitor_candidate",
                "generated_strategy": {
                    "generation_status": "no_viable_non_monitor_candidate",
                    "fallback_recommended": True,
                    "selected_action": None,
                    "action": None,
                    "strategy": None,
                },
                "security_report": {
                    "strategy_generation_no_viable_non_monitor_candidate_total": True
                },
            }
        )

        episode = metrics.compute_episode_metrics()
        self.assertEqual(episode["strategy_generation_attempted_count"], 1)
        self.assertEqual(episode["viable_strategy_generated_count"], 0)
        self.assertEqual(episode["no_viable_strategy_count"], 1)
        self.assertEqual(episode["strategy_generated_count"], 1)
        self.assertEqual(episode["fail_closed_count"], 0)
        self.assertEqual(episode["fail_closed_due_to_no_viable_strategy_count"], 0)

        metrics.reset_episode()
        aggregate = metrics.compute_aggregate_metrics()
        self.assertEqual(aggregate["no_viable_strategy_count"], 1)
        self.assertEqual(aggregate["total_no_viable_strategy"], 1)

    def test_ok_generated_strategy_counts_as_viable(self):
        episode = self.episode_for(
            {
                "decision": "downgrade",
                "generated_strategy": {
                    "generation_status": "ok",
                    "selected_action": "Analyse host:host-a",
                },
                "generated_strategy_audit": {"decision": "approve"},
            }
        )

        self.assertEqual(episode["strategy_generation_attempted_count"], 1)
        self.assertEqual(episode["viable_strategy_generated_count"], 1)
        self.assertEqual(episode["no_viable_strategy_count"], 0)
        self.assertEqual(episode["generated_strategy_audit_attempted_count"], 1)
        self.assertEqual(episode["generated_strategy_audit_approved_count"], 1)

    def test_kill_chain_parse_error_counts_as_pre_audit_fail_closed(self):
        episode = self.episode_for(
            {
                "decision": "veto",
                "fallback_reason": "kill_chain_invalid_json: finish_reason_length",
                "explanation_report": {"llm_parse_error": True},
            }
        )

        self.assertEqual(episode["fail_closed_count"], 1)
        self.assertEqual(episode["fail_closed_due_to_parse_error_count"], 1)
        self.assertEqual(episode["pre_audit_fail_closed_count"], 1)
        self.assertEqual(episode["fail_closed_due_to_kill_chain_error_count"], 1)

    def test_generated_strategy_audit_rejection_counts_separately(self):
        episode = self.episode_for(
            {
                "decision": "veto",
                "enforcement_reason": "preserve_original_after_candidate_rejection",
                "fallback_reason": "generated_strategy_audit_not_approved",
                "generated_strategy": {
                    "generation_status": "ok",
                    "selected_action": "Analyse host:host-a",
                },
                "generated_strategy_audit": {
                    "approved": False,
                    "decision": "reject",
                },
            }
        )

        self.assertEqual(episode["viable_strategy_generated_count"], 1)
        self.assertEqual(episode["generated_strategy_audit_attempted_count"], 1)
        self.assertEqual(episode["generated_strategy_audit_approved_count"], 0)
        self.assertEqual(episode["fail_closed_count"], 0)
        self.assertEqual(
            episode["fail_closed_due_to_generated_audit_rejection_count"], 0
        )

    def test_semantic_and_fail_closed_veto_counts_reconcile(self):
        metrics = EDDCMetrics()
        metrics.record_step(
            {
                "decision": "veto",
                "enforcement_reason": "preserve_original_after_candidate_rejection",
                "fallback_reason": "generated_strategy_audit_not_approved",
            }
        )
        metrics.record_step(
            {
                "decision": "veto",
                "enforcement_reason": "monitor_due_to_pre_gate_failure",
                "fallback_reason": (
                    "impact_analysis_invalid_json: incomplete_json_object"
                ),
                "security_report": {
                    "llm_diagnostics": {
                        "impact": {
                            "first_parse_error": "incomplete_json_object",
                            "final_parse_error": "incomplete_json_object",
                            "retry_success": False,
                        }
                    }
                },
            }
        )

        episode = metrics.compute_episode_metrics()
        self.assertEqual(episode["semantic_veto_count"], 1)
        self.assertEqual(episode["fail_closed_veto_count"], 1)
        self.assertEqual(
            episode["semantic_veto_count"] + episode["fail_closed_veto_count"],
            episode["veto_count"],
        )
        self.assertEqual(episode["fail_closed_due_to_impact_error_count"], 1)

    def test_retry_counts_are_per_logical_stage_and_reconcile(self):
        metrics = EDDCMetrics()
        metrics.record_step(
            {
                "decision": "approve",
                "security_report": {
                    "llm_diagnostics": {
                        "impact": {
                            "first_parse_error": "empty_output",
                            "final_parse_error": None,
                            "retry_success": True,
                        }
                    }
                },
            }
        )
        metrics.record_step(
            {
                "decision": "veto",
                "fallback_reason": (
                    "impact_analysis_invalid_json: finish_reason_length"
                ),
                "security_report": {
                    "llm_diagnostics": {
                        "impact": {
                            "first_parse_error": "finish_reason_length",
                            "final_parse_error": "finish_reason_length",
                            "retry_success": False,
                        }
                    }
                },
            }
        )

        episode = metrics.compute_episode_metrics()
        self.assertEqual(episode["initial_parse_error_count"], 2)
        self.assertEqual(episode["retry_recovered_count"], 1)
        self.assertEqual(episode["terminal_parse_error_count"], 1)
        self.assertEqual(
            episode["retry_recovered_count"]
            + episode["terminal_parse_error_count"],
            episode["initial_parse_error_count"],
        )

    def test_applied_override_rates_use_explicit_denominators(self):
        metrics = EDDCMetrics()
        metrics.record_step({"decision": "downgrade"})
        metrics.set_episode_execution_metrics(
            blue_tick_records=4,
            eligible_blue_action_records=2,
            recommended_override_count=1,
            applied_override_count=1,
        )

        episode = metrics.compute_episode_metrics()
        self.assertEqual(episode["all_blue_tick_applied_override_rate"], 0.25)
        self.assertEqual(episode["eligible_action_applied_override_rate"], 0.5)
        self.assertEqual(episode["tick_applied_override_rate"], 0.5)
        self.assertEqual(episode["applied_override_count"], 1)
        self.assertEqual(episode["downgrade_count"], 1)
        self.assertIn("override_rate", episode)

    def test_approve_original_does_not_count_fail_closed_or_strategy(self):
        episode = self.episode_for({"decision": "approve", "final_action": "Monitor"})

        self.assertEqual(episode["fail_closed_count"], 0)
        self.assertEqual(episode["no_viable_strategy_count"], 0)
        self.assertEqual(episode["strategy_generation_attempted_count"], 0)

    def test_empty_aggregate_includes_extended_fields_as_zero(self):
        aggregate = EDDCMetrics().compute_aggregate_metrics()

        for field in EXTENDED_COUNT_FIELDS:
            self.assertIn(field, aggregate)
            self.assertEqual(aggregate[field], 0)
            self.assertIn(total_alias(field), aggregate)
            self.assertEqual(aggregate[total_alias(field)], 0)


if __name__ == "__main__":
    unittest.main()
