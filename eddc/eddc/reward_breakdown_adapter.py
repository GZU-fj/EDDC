"""EDDC-owned sidecar breakdown for CybORG's BlueRewardMachine."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Dict, List


RECONCILIATION_ABS_TOL = 1e-9
SUCCESS_STATES = {
    "TRUE",
    "FALSE",
    "UNKNOWN",
    "IN_PROGRESS",
    "NONE",
    "OTHER",
}


def normalize_success_state(success: Any) -> str:
    """Return the semantic success state without relying on truthiness."""
    if success is None:
        return "NONE"
    if isinstance(success, bool):
        return "TRUE" if success else "FALSE"

    for candidate in (
        getattr(success, "name", None),
        getattr(success, "value", None),
    ):
        if isinstance(candidate, bool):
            return "TRUE" if candidate else "FALSE"
        if isinstance(candidate, str):
            state = candidate.rsplit(".", 1)[-1].upper()
            if state in SUCCESS_STATES:
                return state
    return "OTHER"


class RewardBreakdownReconciliationError(RuntimeError):
    """Raised when the explanatory sidecar disagrees with delegate reward."""


class BlueRewardBreakdownProxy:
    """Record an explanatory breakdown without changing delegate reward."""

    def __init__(self, delegate: Any):
        self.delegate = delegate
        self.last_breakdown: List[Dict[str, Any]] = []
        self.last_reward_total: Real = 0
        self.breakdown_sum: Real = 0
        self.reconciliation_error: Real = 0
        self.reconciliation_ok = True

    @property
    def agent_name(self) -> str:
        return self.delegate.agent_name

    def reset(self):
        result = self.delegate.reset()
        self._clear_sidecar()
        return result

    def tick(self):
        return self.delegate.tick()

    def calculate_simulation_reward(self, environment_controller: Any):
        total = self.delegate.calculate_simulation_reward(environment_controller)
        if isinstance(total, bool) or not isinstance(total, Real):
            raise RewardBreakdownReconciliationError(
                "EDDC reward adapter received a non-numeric delegate total; "
                f"adapter={type(self).__name__}; "
                f"delegate={type(self.delegate).__name__}; total={total!r}"
            )

        breakdown = self._build_breakdown(environment_controller)
        breakdown_sum = sum(item["contribution"] for item in breakdown)
        reconciliation_error = breakdown_sum - total
        reconciliation_ok = math.isclose(
            float(breakdown_sum),
            float(total),
            rel_tol=0.0,
            abs_tol=RECONCILIATION_ABS_TOL,
        )

        self.last_breakdown = breakdown
        self.last_reward_total = total
        self.breakdown_sum = breakdown_sum
        self.reconciliation_error = reconciliation_error
        self.reconciliation_ok = reconciliation_ok

        if not reconciliation_ok:
            raise RewardBreakdownReconciliationError(
                "EDDC reward adapter reconciliation failed; "
                f"adapter={type(self).__name__}; "
                f"delegate={type(self.delegate).__name__}; "
                f"delegate_total={total!r}; breakdown_sum={breakdown_sum!r}; "
                f"reconciliation_error={reconciliation_error!r}"
            )
        return total

    def _clear_sidecar(self) -> None:
        self.last_breakdown = []
        self.last_reward_total = 0
        self.breakdown_sum = 0
        self.reconciliation_error = 0
        self.reconciliation_ok = True

    def _build_breakdown(
        self,
        environment_controller: Any,
    ) -> List[Dict[str, Any]]:
        from CybORG.Simulator.Actions.AbstractActions.Impact import Impact
        from CybORG.Simulator.Actions.GreenActions import (
            GreenAccessService,
            GreenLocalWork,
        )

        state = environment_controller.state
        phase = state.mission_phase
        phase_rewards = self.delegate.get_phase_rewards(phase)
        action_dict = environment_controller.action
        observations = environment_controller.observation
        breakdown: List[Dict[str, Any]] = []

        for agent_name, actions in action_dict.items():
            if not actions:
                continue
            action = actions[0]
            if isinstance(action, Impact):
                hostname = action.hostname
            elif isinstance(action, (GreenAccessService, GreenLocalWork)):
                hostname = state.ip_addresses[action.ip_address]
            else:
                continue

            active_sessions = [
                session
                for session in state.sessions[agent_name].values()
                if session.active
            ]
            if not active_sessions:
                continue

            success = observations[agent_name].observations[0].data["success"]
            if "green" in agent_name and success == False:  # noqa: E712
                if isinstance(action, GreenLocalWork):
                    reward_key = "LWF"
                    component_type = "green_local_work_failure"
                elif isinstance(action, GreenAccessService):
                    reward_key = "ASF"
                    component_type = "green_access_service_failure"
                else:
                    continue
            elif "red" in agent_name and success and isinstance(action, Impact):
                reward_key = "RIA"
                component_type = "red_impact_success"
            else:
                continue

            subnet = state.hostname_subnet_map[hostname].value
            contribution = phase_rewards[subnet][reward_key]
            if contribution == 0:
                continue
            recorded_success = (
                True
                if success == True  # noqa: E712
                else False
                if success == False  # noqa: E712
                else str(success)
            )
            component = {
                "agent": agent_name,
                "action_type": type(action).__name__,
                "hostname": hostname,
                "subnet": subnet,
                "mission_phase": phase,
                "success": recorded_success,
                "reward_key": reward_key,
                "component_type": component_type,
                "contribution": contribution,
            }
            if component_type == "red_impact_success":
                success_state = normalize_success_state(success)
                success_python_truthiness = bool(success)
                delegate_truthiness_triggered = bool(
                    "red" in agent_name
                    and isinstance(action, Impact)
                    and success_python_truthiness
                )
                semantic_anomaly = None
                if delegate_truthiness_triggered:
                    if success_state == "FALSE":
                        semantic_anomaly = "ternary_false_truthy"
                    elif success_state in {"UNKNOWN", "IN_PROGRESS"}:
                        semantic_anomaly = "ternary_non_true_truthy"
                component.update({
                    "success_state": success_state,
                    "success_python_truthiness": success_python_truthiness,
                    "delegate_truthiness_triggered": (
                        delegate_truthiness_triggered
                    ),
                    "semantic_anomaly": semantic_anomaly,
                    "official_contribution": contribution,
                    "strict_success_counterfactual_contribution": (
                        contribution if success_state == "TRUE" else 0
                    ),
                })
            breakdown.append(component)

        return breakdown


def install_blue_reward_breakdown_adapter(
    environment_controller: Any,
) -> BlueRewardBreakdownProxy:
    """Install one EDDC proxy around the controller's BlueRewardMachine."""
    if environment_controller is None:
        raise RuntimeError(
            "Cannot install EDDC reward adapter: environment_controller_missing"
        )
    calculators = getattr(
        environment_controller,
        "team_reward_calculators",
        None,
    )
    if not isinstance(calculators, dict):
        raise RuntimeError(
            "Cannot install EDDC reward adapter: "
            "team_reward_calculators_not_mapping"
        )
    blue_calculators = calculators.get("Blue")
    if not isinstance(blue_calculators, dict):
        raise RuntimeError(
            "Cannot install EDDC reward adapter: "
            "blue_reward_calculators_not_mapping"
        )
    calculator = blue_calculators.get("BlueRewardMachine")
    if calculator is None:
        raise RuntimeError(
            "Cannot install EDDC reward adapter: "
            "blue_reward_machine_calculator_missing; "
            f"calculator_keys={sorted(str(key) for key in blue_calculators)}"
        )
    if isinstance(calculator, BlueRewardBreakdownProxy):
        return calculator

    from CybORG.Shared.BlueRewardMachine import BlueRewardMachine

    if not isinstance(calculator, BlueRewardMachine):
        raise RuntimeError(
            "Cannot install EDDC reward adapter: unexpected_delegate_type; "
            f"delegate_type={type(calculator).__name__!r}; "
            f"delegate_module={type(calculator).__module__!r}"
        )
    proxy = BlueRewardBreakdownProxy(calculator)
    blue_calculators["BlueRewardMachine"] = proxy
    return proxy
