"""Metrics for the canonical EDDC decision and audit workflow."""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any, Dict, List, Optional


EDDC_EXTENDED_COUNT_FIELDS = (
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


class EDDCMetrics:
    """Collect decision, audit, strategy-generation, and reward statistics."""

    def __init__(self) -> None:
        self._episode_results: List[Dict[str, Any]] = []
        self._episode_rewards: List[float] = []
        self._episode_reward: Optional[float] = None
        self._episode_blue_tick_records: Optional[int] = None
        self._episode_eligible_blue_action_records: Optional[int] = None
        self._episode_recommended_override_count: Optional[int] = None
        self._episode_applied_override_count: Optional[int] = None
        self._completed_episodes: List[Dict[str, Any]] = []

    def record_step(
        self,
        result: Dict[str, Any],
        reward: Optional[float] = None,
        agent_name: str = "unknown",
        step_idx: int = 0,
    ) -> None:
        kill_chain = result.get("kill_chain_context")
        kill_chain = kill_chain if isinstance(kill_chain, dict) else {}
        remote_risk = kill_chain.get("remote_risk_context")
        remote_risk = remote_risk if isinstance(remote_risk, dict) else {}
        generated_strategy = result.get("generated_strategy")
        generated_strategy_dict = _as_dict(generated_strategy)
        generated_strategy_audit = result.get("generated_strategy_audit")
        fallback_reason = _fallback_reason(result)
        generated_strategy_audit_present = generated_strategy_audit is not None
        generated_strategy_audit_approved = _generated_strategy_audit_approved(
            generated_strategy_audit
        )
        strategy_generation_attempted = _strategy_generation_attempted(result)
        viable_strategy_generated = _viable_strategy_generated(result)
        no_viable_strategy = _no_viable_strategy(result)
        fail_closed = _fail_closed(result)
        fail_closed_due_to_no_viable_strategy = (
            fail_closed and _fail_closed_due_to_no_viable_strategy(result)
        )
        fail_closed_due_to_parse_error = (
            fail_closed and _fail_closed_due_to_parse_error(result)
        )
        fail_closed_due_to_generated_audit_rejection = (
            fail_closed and _fail_closed_due_to_generated_audit_rejection(result)
        )
        fail_closed_due_to_kill_chain_error = (
            fail_closed and fallback_reason.startswith("kill_chain_")
        )
        fail_closed_due_to_impact_error = (
            fail_closed and fallback_reason.startswith("impact_analysis_")
        )
        fail_closed_due_to_original_audit_error = (
            fail_closed and fallback_reason.startswith("original_action_audit_")
        )
        veto = str(result.get("decision") or "").strip().lower() == "veto"
        retry_counts = _llm_retry_counts(result)
        self._episode_results.append(
            {
                "step": step_idx,
                "agent": agent_name,
                "decision": result.get("decision", "approve"),
                "audit_required": bool(result.get("audit_required", False)),
                "audit_attempted": bool(result.get("audit_attempted", False)),
                "audit_executed": bool(result.get("audit_executed", False)),
                # Legacy compatibility: this counts any truthy generated_strategy
                # object, including no-viable payloads.
                "strategy_generated": bool(generated_strategy),
                "strategy_audited": bool(generated_strategy_audit),
                "fallback_reason": fallback_reason,
                "has_generated_strategy": generated_strategy is not None,
                "generated_strategy_status": str(
                    generated_strategy_dict.get("generation_status") or ""
                ),
                "generated_strategy_action_present": _strategy_action_present(
                    generated_strategy_dict
                ),
                "generated_strategy_audit_present": generated_strategy_audit_present,
                "generated_strategy_audit_approved": generated_strategy_audit_approved,
                "strategy_generation_attempted": strategy_generation_attempted,
                "viable_strategy_generated": viable_strategy_generated,
                "no_viable_strategy": no_viable_strategy,
                "generated_strategy_audit_attempted": generated_strategy_audit_present,
                "semantic_veto": veto and not fail_closed,
                "fail_closed_veto": veto and fail_closed,
                "fail_closed": fail_closed,
                "fail_closed_due_to_no_viable_strategy": (
                    fail_closed_due_to_no_viable_strategy
                ),
                "fail_closed_due_to_parse_error": fail_closed_due_to_parse_error,
                "fail_closed_due_to_generated_audit_rejection": (
                    fail_closed_due_to_generated_audit_rejection
                ),
                "pre_audit_fail_closed": (
                    fail_closed_due_to_kill_chain_error
                    or fail_closed_due_to_impact_error
                ),
                "fail_closed_due_to_kill_chain_error": (
                    fail_closed_due_to_kill_chain_error
                ),
                "fail_closed_due_to_impact_error": fail_closed_due_to_impact_error,
                "fail_closed_due_to_original_audit_error": (
                    fail_closed_due_to_original_audit_error
                ),
                **retry_counts,
                "local_kill_chain_stage": str(
                    kill_chain.get("local_kill_chain_stage") or "not_recorded"
                ),
                "unknown_reason": kill_chain.get("unknown_reason"),
                "remote_signal_present": bool(remote_risk.get("signal_present")),
                "remote_risk_level": str(remote_risk.get("risk_level") or "none"),
                "local_event_count": int(kill_chain.get("local_event_count") or 0),
            }
        )
        if reward is not None:
            self._episode_rewards.append(float(reward))

    def set_episode_reward(self, reward: float) -> None:
        self._episode_reward = float(reward)

    def set_episode_blue_tick_records(self, count: Optional[int]) -> None:
        self._episode_blue_tick_records = None if count is None else int(count)

    def set_episode_execution_metrics(
        self,
        *,
        blue_tick_records: Optional[int],
        eligible_blue_action_records: Optional[int],
        recommended_override_count: int,
        applied_override_count: int,
    ) -> None:
        """Record explicit action-path metrics for the current episode."""
        self._episode_blue_tick_records = (
            None if blue_tick_records is None else int(blue_tick_records)
        )
        self._episode_eligible_blue_action_records = (
            None
            if eligible_blue_action_records is None
            else int(eligible_blue_action_records)
        )
        self._episode_recommended_override_count = int(
            recommended_override_count
        )
        self._episode_applied_override_count = int(applied_override_count)

    @staticmethod
    def _rate(numerator: int, denominator: Optional[int]) -> Optional[float]:
        if denominator is None:
            return None
        return round(numerator / denominator, 4) if denominator else 0.0

    def compute_episode_metrics(
        self,
        blue_tick_records: Optional[int] = None,
    ) -> Dict[str, Any]:
        results = self._episode_results
        eddc_decision_records = len(results)
        total_steps = eddc_decision_records
        if blue_tick_records is None:
            blue_tick_records = self._episode_blue_tick_records
        else:
            blue_tick_records = int(blue_tick_records)
        episode_reward = (
            self._episode_reward
            if self._episode_reward is not None
            else sum(self._episode_rewards)
        )
        approve_count = sum(item["decision"] == "approve" for item in results)
        downgrade_count = sum(item["decision"] == "downgrade" for item in results)
        veto_count = sum(item["decision"] == "veto" for item in results)
        recommended_override_count = (
            self._episode_recommended_override_count
            if self._episode_recommended_override_count is not None
            else downgrade_count + veto_count
        )
        applied_override_count = self._episode_applied_override_count or 0
        eligible_blue_action_records = self._episode_eligible_blue_action_records
        decision_override_rate = self._rate(
            recommended_override_count, eddc_decision_records
        )
        tick_override_rate = self._rate(
            recommended_override_count, blue_tick_records
        )
        applied_override_rate = self._rate(
            applied_override_count, eddc_decision_records
        )
        all_blue_tick_applied_override_rate = self._rate(
            applied_override_count, blue_tick_records
        )
        eligible_action_applied_override_rate = self._rate(
            applied_override_count, eligible_blue_action_records
        )
        # Compatibility: despite its name, this legacy field has always used
        # eligible_blue_action_records rather than all blue ticks.
        tick_applied_override_rate = eligible_action_applied_override_rate
        local_stage_distribution = dict(
            Counter(item["local_kill_chain_stage"] for item in results)
        )
        unknown_reason_distribution = dict(
            Counter(
                str(item["unknown_reason"])
                for item in results
                if item["local_kill_chain_stage"] == "unknown"
                and item["unknown_reason"] not in (None, "")
            )
        )
        remote_risk_distribution = dict(
            Counter(item["remote_risk_level"] for item in results)
        )
        local_stage_known_count = sum(
            item["local_kill_chain_stage"]
            not in {"unknown", "not_recorded"}
            for item in results
        )
        remote_risk_coverage_count = sum(
            item["remote_signal_present"] for item in results
        )
        evidence_extraction_count = sum(
            item["local_event_count"] > 0 for item in results
        )
        extended_counts = _sum_step_counts(results, EDDC_EXTENDED_COUNT_FIELDS)
        return {
            "approve_count": approve_count,
            "downgrade_count": downgrade_count,
            "veto_count": veto_count,
            "total_steps": total_steps,
            "eddc_decision_records": eddc_decision_records,
            "eligible_blue_action_records": eligible_blue_action_records,
            "blue_tick_records": blue_tick_records,
            "recommended_override_count": recommended_override_count,
            "recommended_override_rate": decision_override_rate,
            "applied_override_count": applied_override_count,
            "applied_override_rate": applied_override_rate,
            "all_blue_tick_applied_override_rate": (
                all_blue_tick_applied_override_rate
            ),
            "eligible_action_applied_override_rate": (
                eligible_action_applied_override_rate
            ),
            "tick_applied_override_rate": tick_applied_override_rate,
            # Compatibility: override still means a downgrade/veto recommendation.
            "override_count": recommended_override_count,
            "audit_required_count": sum(item["audit_required"] for item in results),
            "audit_attempted_count": sum(item["audit_attempted"] for item in results),
            "audit_executed_count": sum(item["audit_executed"] for item in results),
            "strategy_generated_count": sum(item["strategy_generated"] for item in results),
            "strategy_audited_count": sum(item["strategy_audited"] for item in results),
            **extended_counts,
            "local_stage_distribution": local_stage_distribution,
            "unknown_reason_distribution": unknown_reason_distribution,
            "remote_risk_distribution": remote_risk_distribution,
            "local_stage_known_count": local_stage_known_count,
            "local_stage_known_rate": self._rate(
                local_stage_known_count, eddc_decision_records
            ),
            "remote_risk_coverage_count": remote_risk_coverage_count,
            "remote_risk_coverage_rate": self._rate(
                remote_risk_coverage_count, eddc_decision_records
            ),
            "evidence_extraction_count": evidence_extraction_count,
            "evidence_extraction_rate": self._rate(
                evidence_extraction_count, eddc_decision_records
            ),
            "decision_override_rate": decision_override_rate,
            "tick_override_rate": tick_override_rate,
            "override_rate": decision_override_rate,
            "episode_reward": round(episode_reward, 4),
            "mean_reward": round(episode_reward, 4),
        }

    def clear_episode(self) -> None:
        self._episode_results = []
        self._episode_rewards = []
        self._episode_reward = None
        self._episode_blue_tick_records = None
        self._episode_eligible_blue_action_records = None
        self._episode_recommended_override_count = None
        self._episode_applied_override_count = None

    def reset_episode(self) -> None:
        if self._episode_results or self._episode_rewards or self._episode_reward is not None:
            self._completed_episodes.append(self.compute_episode_metrics())
        self.clear_episode()

    def compute_aggregate_metrics(self) -> Dict[str, Any]:
        episodes = self._completed_episodes
        if not episodes:
            empty_metrics = {
                "num_episodes": 0,
                "mean_reward": 0.0,
                "mean_override_rate": 0.0,
                "mean_decision_override_rate": 0.0,
                "mean_tick_override_rate": 0.0,
                "mean_recommended_override_rate": 0.0,
                "mean_applied_override_rate": 0.0,
                "mean_all_blue_tick_applied_override_rate": 0.0,
                "mean_eligible_action_applied_override_rate": 0.0,
                "mean_tick_applied_override_rate": 0.0,
                "eddc_decision_records": 0,
                "eligible_blue_action_records": 0,
                "blue_tick_records": 0,
                "recommended_override_count": 0,
                "recommended_override_rate": 0.0,
                "applied_override_count": 0,
                "applied_override_rate": 0.0,
                "all_blue_tick_applied_override_rate": 0.0,
                "eligible_action_applied_override_rate": 0.0,
                "tick_applied_override_rate": 0.0,
                "override_count": 0,
                "decision_override_rate": 0.0,
                "tick_override_rate": 0.0,
                "override_rate": 0.0,
                "approve_count": 0,
                "downgrade_count": 0,
                "veto_count": 0,
                "audit_required_count": 0,
                "audit_attempted_count": 0,
                "audit_executed_count": 0,
                "strategy_generated_count": 0,
                "strategy_audited_count": 0,
                "total_approve": 0,
                "total_downgrade": 0,
                "total_veto": 0,
                "total_audit_required": 0,
                "total_audit_attempted": 0,
                "total_audit_executed": 0,
                "total_strategy_generated": 0,
                "total_strategy_audited": 0,
                "local_stage_distribution": {},
                "unknown_reason_distribution": {},
                "remote_risk_distribution": {},
                "local_stage_known_count": 0,
                "local_stage_known_rate": 0.0,
                "remote_risk_coverage_count": 0,
                "remote_risk_coverage_rate": 0.0,
                "evidence_extraction_count": 0,
                "evidence_extraction_rate": 0.0,
            }
            empty_metrics.update({field: 0 for field in EDDC_EXTENDED_COUNT_FIELDS})
            empty_metrics.update(
                {
                    _total_alias_for_count(field): 0
                    for field in EDDC_EXTENDED_COUNT_FIELDS
                }
            )
            empty_metrics["per_episode"] = []
            return empty_metrics
        count = len(episodes)
        total_eddc_decisions = sum(item.get("eddc_decision_records", item.get("total_steps", 0)) for item in episodes)
        blue_tick_values = [
            item.get("blue_tick_records")
            for item in episodes
            if item.get("blue_tick_records") is not None
        ]
        total_blue_ticks = sum(blue_tick_values) if blue_tick_values else None
        eligible_action_values = [
            item.get("eligible_blue_action_records")
            for item in episodes
            if item.get("eligible_blue_action_records") is not None
        ]
        total_eligible_actions = (
            sum(eligible_action_values) if eligible_action_values else None
        )
        total_recommended_overrides = sum(
            item.get(
                "recommended_override_count",
                item.get(
                    "override_count",
                    item.get("downgrade_count", 0) + item.get("veto_count", 0),
                ),
            )
            for item in episodes
        )
        total_applied_overrides = sum(
            item.get(
                "applied_override_count",
                0,
            )
            for item in episodes
        )
        decision_override_rate = self._rate(
            total_recommended_overrides, total_eddc_decisions
        )
        tick_override_rate = self._rate(
            total_recommended_overrides, total_blue_ticks
        )
        applied_override_rate = self._rate(
            total_applied_overrides, total_eddc_decisions
        )
        all_blue_tick_applied_override_rate = self._rate(
            total_applied_overrides, total_blue_ticks
        )
        eligible_action_applied_override_rate = self._rate(
            total_applied_overrides, total_eligible_actions
        )
        # Compatibility alias: denominator is eligible actions, not blue ticks.
        tick_applied_override_rate = eligible_action_applied_override_rate
        numeric_tick_rates = [
            item.get("tick_override_rate")
            for item in episodes
            if isinstance(item.get("tick_override_rate"), (int, float))
        ]
        numeric_applied_rates = [
            item.get("applied_override_rate")
            for item in episodes
            if isinstance(item.get("applied_override_rate"), (int, float))
        ]
        numeric_tick_applied_rates = [
            item.get("tick_applied_override_rate")
            for item in episodes
            if isinstance(item.get("tick_applied_override_rate"), (int, float))
        ]
        numeric_all_blue_tick_applied_rates = [
            item.get("all_blue_tick_applied_override_rate")
            for item in episodes
            if isinstance(
                item.get("all_blue_tick_applied_override_rate"), (int, float)
            )
        ]
        numeric_eligible_action_applied_rates = [
            item.get("eligible_action_applied_override_rate")
            for item in episodes
            if isinstance(
                item.get("eligible_action_applied_override_rate"), (int, float)
            )
        ]
        approve_count = sum(item["approve_count"] for item in episodes)
        downgrade_count = sum(item["downgrade_count"] for item in episodes)
        veto_count = sum(item["veto_count"] for item in episodes)
        audit_required_count = sum(
            item["audit_required_count"] for item in episodes
        )
        audit_attempted_count = sum(
            item["audit_attempted_count"] for item in episodes
        )
        audit_executed_count = sum(
            item["audit_executed_count"] for item in episodes
        )
        strategy_generated_count = sum(
            item["strategy_generated_count"] for item in episodes
        )
        strategy_audited_count = sum(
            item["strategy_audited_count"] for item in episodes
        )
        extended_counts = _sum_episode_counts(episodes, EDDC_EXTENDED_COUNT_FIELDS)
        extended_total_counts = {
            _total_alias_for_count(field): value
            for field, value in extended_counts.items()
        }
        local_stage_distribution = _sum_distributions(
            item.get("local_stage_distribution", {}) for item in episodes
        )
        unknown_reason_distribution = _sum_distributions(
            item.get("unknown_reason_distribution", {}) for item in episodes
        )
        remote_risk_distribution = _sum_distributions(
            item.get("remote_risk_distribution", {}) for item in episodes
        )
        local_stage_known_count = sum(
            item.get("local_stage_known_count", 0) for item in episodes
        )
        remote_risk_coverage_count = sum(
            item.get("remote_risk_coverage_count", 0) for item in episodes
        )
        evidence_extraction_count = sum(
            item.get("evidence_extraction_count", 0) for item in episodes
        )
        return {
            "num_episodes": count,
            "mean_reward": round(sum(item["mean_reward"] for item in episodes) / count, 4),
            "mean_override_rate": round(
                sum(item["override_rate"] for item in episodes) / count, 4
            ),
            "mean_decision_override_rate": round(
                sum(item.get("decision_override_rate", item.get("override_rate", 0.0)) for item in episodes) / count,
                4,
            ),
            "mean_tick_override_rate": (
                round(sum(numeric_tick_rates) / len(numeric_tick_rates), 4)
                if numeric_tick_rates
                else None
            ),
            "mean_recommended_override_rate": round(
                sum(item.get("recommended_override_rate", item.get("override_rate", 0.0)) for item in episodes) / count,
                4,
            ),
            "mean_applied_override_rate": (
                round(sum(numeric_applied_rates) / len(numeric_applied_rates), 4)
                if numeric_applied_rates
                else None
            ),
            "mean_all_blue_tick_applied_override_rate": (
                round(
                    sum(numeric_all_blue_tick_applied_rates)
                    / len(numeric_all_blue_tick_applied_rates),
                    4,
                )
                if numeric_all_blue_tick_applied_rates
                else None
            ),
            "mean_eligible_action_applied_override_rate": (
                round(
                    sum(numeric_eligible_action_applied_rates)
                    / len(numeric_eligible_action_applied_rates),
                    4,
                )
                if numeric_eligible_action_applied_rates
                else None
            ),
            "mean_tick_applied_override_rate": (
                round(
                    sum(numeric_tick_applied_rates)
                    / len(numeric_tick_applied_rates),
                    4,
                )
                if numeric_tick_applied_rates
                else None
            ),
            "eddc_decision_records": total_eddc_decisions,
            "eligible_blue_action_records": total_eligible_actions,
            "blue_tick_records": total_blue_ticks,
            "recommended_override_count": total_recommended_overrides,
            "recommended_override_rate": decision_override_rate,
            "applied_override_count": total_applied_overrides,
            "applied_override_rate": applied_override_rate,
            "all_blue_tick_applied_override_rate": (
                all_blue_tick_applied_override_rate
            ),
            "eligible_action_applied_override_rate": (
                eligible_action_applied_override_rate
            ),
            "tick_applied_override_rate": tick_applied_override_rate,
            # Compatibility fields preserve recommendation-based semantics.
            "override_count": total_recommended_overrides,
            "decision_override_rate": decision_override_rate,
            "tick_override_rate": tick_override_rate,
            "override_rate": decision_override_rate,
            "approve_count": approve_count,
            "downgrade_count": downgrade_count,
            "veto_count": veto_count,
            "audit_required_count": audit_required_count,
            "audit_attempted_count": audit_attempted_count,
            "audit_executed_count": audit_executed_count,
            "strategy_generated_count": strategy_generated_count,
            "strategy_audited_count": strategy_audited_count,
            **extended_counts,
            "total_approve": approve_count,
            "total_downgrade": downgrade_count,
            "total_veto": veto_count,
            "total_audit_required": audit_required_count,
            "total_audit_attempted": audit_attempted_count,
            "total_audit_executed": audit_executed_count,
            "total_strategy_generated": strategy_generated_count,
            "total_strategy_audited": strategy_audited_count,
            **extended_total_counts,
            "local_stage_distribution": local_stage_distribution,
            "unknown_reason_distribution": unknown_reason_distribution,
            "remote_risk_distribution": remote_risk_distribution,
            "local_stage_known_count": local_stage_known_count,
            "local_stage_known_rate": self._rate(
                local_stage_known_count, total_eddc_decisions
            ),
            "remote_risk_coverage_count": remote_risk_coverage_count,
            "remote_risk_coverage_rate": self._rate(
                remote_risk_coverage_count, total_eddc_decisions
            ),
            "evidence_extraction_count": evidence_extraction_count,
            "evidence_extraction_rate": self._rate(
                evidence_extraction_count, total_eddc_decisions
            ),
            "per_episode": episodes,
        }

    def export_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.compute_aggregate_metrics(), handle, indent=2, ensure_ascii=False)


def _sum_distributions(distributions: Any) -> Dict[str, int]:
    total: Counter[str] = Counter()
    for distribution in distributions:
        if not isinstance(distribution, dict):
            continue
        for key, value in distribution.items():
            try:
                total[str(key)] += int(value)
            except (TypeError, ValueError):
                continue
    return dict(total)


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _fallback_reason(result: Dict[str, Any]) -> str:
    reason = result.get("fallback_reason")
    if reason not in (None, ""):
        return str(reason)
    for report in _report_dicts(result):
        report_reason = report.get("fallback_reason")
        if report_reason not in (None, ""):
            return str(report_reason)
    return ""


def _report_dicts(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        report
        for report in (
            _as_dict(result.get("explanation_report")),
            _as_dict(result.get("security_report")),
        )
        if report
    ]


def _report_flag(result: Dict[str, Any], key: str) -> bool:
    return any(report.get(key) is True for report in _report_dicts(result))


def _llm_retry_counts(result: Dict[str, Any]) -> Dict[str, int]:
    diagnostics: Dict[str, Any] = {}
    for report in _report_dicts(result):
        candidate = report.get("llm_diagnostics")
        if isinstance(candidate, dict):
            diagnostics = candidate
            break
    initial = 0
    recovered = 0
    terminal = 0
    for values in diagnostics.values():
        if not isinstance(values, dict) or not values.get("first_parse_error"):
            continue
        initial += 1
        if values.get("retry_success") is True:
            recovered += 1
        else:
            terminal += 1
    return {
        "initial_parse_error": initial,
        "retry_recovered": recovered,
        "terminal_parse_error": terminal,
    }


def _strategy_action_value(strategy: Dict[str, Any]) -> Optional[str]:
    for key in (
        "selected_action",
        "action",
        "strategy",
        "final_action",
        "recommended_action",
        "executable_action",
        "proposed_action",
        "command",
    ):
        value = strategy.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def _is_monitor_action(value: Optional[str]) -> bool:
    text = str(value or "").strip().lower()
    return text == "monitor" or text.startswith("monitor ")


def _strategy_action_present(strategy: Dict[str, Any]) -> bool:
    return _strategy_action_value(strategy) is not None


def _non_monitor_strategy_action_present(strategy: Dict[str, Any]) -> bool:
    value = _strategy_action_value(strategy)
    return value is not None and not _is_monitor_action(value)


def _strategy_generation_diagnostics_present(result: Dict[str, Any]) -> bool:
    for report in _report_dicts(result):
        diagnostics = _as_dict(report.get("llm_diagnostics"))
        if _as_dict(diagnostics.get("strategy_generation")):
            return True
    return False


def _strategy_generation_attempted(result: Dict[str, Any]) -> bool:
    if result.get("generated_strategy") is not None:
        return True
    if _fallback_reason(result).startswith("strategy_generation_"):
        return True
    return _strategy_generation_diagnostics_present(result)


def _viable_strategy_generated(result: Dict[str, Any]) -> bool:
    strategy = _as_dict(result.get("generated_strategy"))
    if not strategy:
        return False
    if str(strategy.get("generation_status") or "").strip() != "ok":
        return False
    if strategy.get("parse_error") or strategy.get("final_parse_error"):
        return False
    if _no_viable_strategy(result):
        return False
    return _non_monitor_strategy_action_present(strategy)


def _no_viable_strategy(result: Dict[str, Any]) -> bool:
    strategy = _as_dict(result.get("generated_strategy"))
    if str(strategy.get("generation_status") or "").strip() == (
        "no_viable_non_monitor_candidate"
    ):
        return True
    if strategy.get("fallback_recommended") is True and not _strategy_action_present(
        strategy
    ):
        return True
    if _report_flag(result, "strategy_generation_no_viable_non_monitor_candidate_total"):
        return True
    return _fallback_reason(result) == "no_viable_non_monitor_candidate"


def _generated_strategy_audit_approved(audit: Any) -> bool:
    audit_dict = _as_dict(audit)
    if audit_dict.get("approved") is True:
        return True
    return str(audit_dict.get("decision") or "").strip().lower() == "approve"


def _fail_closed(result: Dict[str, Any]) -> bool:
    enforcement_reason = str(result.get("enforcement_reason") or "").strip()
    if enforcement_reason == "eddc_fail_closed":
        return True
    if enforcement_reason in {
        "eddc_original_restore_preserved_candidate_not_dominant",
        "eddc_rejection_original_preserved",
        "preserve_original_after_candidate_rejection",
        "preserve_original_after_generation_failure",
    }:
        return False
    return (
        str(result.get("decision") or "").strip().lower() == "veto"
        and _fallback_reason(result) != ""
    )


def _fail_closed_due_to_no_viable_strategy(result: Dict[str, Any]) -> bool:
    return (
        _fallback_reason(result) == "no_viable_non_monitor_candidate"
        or _report_flag(
            result, "strategy_generation_no_viable_non_monitor_candidate_total"
        )
    )


def _fail_closed_due_to_parse_error(result: Dict[str, Any]) -> bool:
    reason = _fallback_reason(result)
    if _report_flag(result, "llm_parse_error"):
        return True
    return any(
        marker in reason
        for marker in (
            "invalid_json",
            "parse_error",
            "finish_reason_length",
        )
    )


def _fail_closed_due_to_generated_audit_rejection(result: Dict[str, Any]) -> bool:
    reason = _fallback_reason(result)
    return reason == "generated_strategy_audit_not_approved" or reason.startswith(
        "generated_strategy_audit_invalid_json"
    )


def _sum_step_counts(
    results: List[Dict[str, Any]], count_fields: tuple[str, ...]
) -> Dict[str, int]:
    return {
        field: sum(item[field[:-6]] for item in results)
        for field in count_fields
    }


def _sum_episode_counts(
    episodes: List[Dict[str, Any]], count_fields: tuple[str, ...]
) -> Dict[str, int]:
    return {
        field: sum(int(item.get(field, 0) or 0) for item in episodes)
        for field in count_fields
    }


def _total_alias_for_count(field: str) -> str:
    return f"total_{field[:-6]}" if field.endswith("_count") else f"total_{field}"
