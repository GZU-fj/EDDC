from __future__ import annotations

import sys
import unittest
from ipaddress import IPv4Address
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "eddc", ROOT / "cage-challenge-4"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from CybORG.Shared.BlueRewardMachine import BlueRewardMachine
from CybORG.Shared.Enums import TernaryEnum
from CybORG.Simulator.Actions.AbstractActions.Impact import Impact
from CybORG.Simulator.Actions.GreenActions import (
    GreenAccessService,
    GreenLocalWork,
)
from eddc.reward_breakdown_adapter import (
    BlueRewardBreakdownProxy,
    RewardBreakdownReconciliationError,
    install_blue_reward_breakdown_adapter,
    normalize_success_state,
)


class FakeDelegate:
    def __init__(self, total, phase_rewards):
        self.agent_name = "Blue"
        self.total = total
        self.phase_rewards = phase_rewards
        self.reset_calls = 0
        self.tick_calls = 0

    def calculate_simulation_reward(self, _environment_controller):
        return self.total

    def get_phase_rewards(self, mission_phase):
        return self.phase_rewards[mission_phase]

    def reset(self):
        self.reset_calls += 1
        return "reset-result"

    def tick(self):
        self.tick_calls += 1
        return "tick-result"


def controller_for(events, *, mission_phase=1):
    ip_addresses = {}
    hostname_subnet_map = {}
    sessions = {}
    actions = {}
    observations = {}
    for event in events:
        agent = event["agent"]
        hostname = event["hostname"]
        action = event["action"]
        if hasattr(action, "ip_address"):
            ip_addresses[action.ip_address] = hostname
        hostname_subnet_map[hostname] = SimpleNamespace(
            value=event["subnet"]
        )
        sessions[agent] = {
            0: SimpleNamespace(ident=0, active=True, hostname=hostname)
        }
        actions[agent] = [action]
        observations[agent] = SimpleNamespace(
            observations=[
                SimpleNamespace(data={"success": event["success"]})
            ]
        )
    return SimpleNamespace(
        state=SimpleNamespace(
            mission_phase=mission_phase,
            ip_addresses=ip_addresses,
            hostname_subnet_map=hostname_subnet_map,
            sessions=sessions,
        ),
        action=actions,
        observation=observations,
    )


class RewardBreakdownProxyTests(unittest.TestCase):
    def test_normalize_success_state_handles_bool_none_and_ternary_enum(self):
        self.assertEqual(normalize_success_state(True), "TRUE")
        self.assertEqual(normalize_success_state(False), "FALSE")
        self.assertEqual(normalize_success_state(None), "NONE")
        self.assertEqual(
            normalize_success_state(TernaryEnum.UNKNOWN),
            "UNKNOWN",
        )
        self.assertEqual(
            normalize_success_state(TernaryEnum.IN_PROGRESS),
            "IN_PROGRESS",
        )

    def test_green_local_work_failure_returns_delegate_total_and_context(self):
        ip_address = IPv4Address("10.0.0.1")
        action = GreenLocalWork("green_agent_0", 0, ip_address)
        controller = controller_for([{
            "agent": "green_agent_0",
            "hostname": "operational_zone_a_subnet_user_host_0",
            "subnet": "operational_zone_a_subnet",
            "action": action,
            "success": False,
        }])
        delegate = FakeDelegate(-10, {
            1: {
                "operational_zone_a_subnet": {
                    "LWF": -10,
                    "ASF": 0,
                    "RIA": -10,
                }
            }
        })
        proxy = BlueRewardBreakdownProxy(delegate)

        returned = proxy.calculate_simulation_reward(controller)

        self.assertIs(returned, delegate.total)
        self.assertEqual(proxy.last_reward_total, -10)
        self.assertEqual(proxy.breakdown_sum, -10)
        self.assertTrue(proxy.reconciliation_ok)
        self.assertEqual(proxy.last_breakdown, [{
            "agent": "green_agent_0",
            "action_type": "GreenLocalWork",
            "hostname": "operational_zone_a_subnet_user_host_0",
            "subnet": "operational_zone_a_subnet",
            "mission_phase": 1,
            "success": False,
            "reward_key": "LWF",
            "component_type": "green_local_work_failure",
            "contribution": -10,
        }])
        self.assertIs(controller.action["green_agent_0"][0], action)

    def test_green_access_service_failure_uses_asf(self):
        action = GreenAccessService(
            "green_agent_0",
            0,
            IPv4Address("10.0.0.2"),
            [],
            0.0,
        )
        controller = controller_for([{
            "agent": "green_agent_0",
            "hostname": "contractor_network_subnet_user_host_0",
            "subnet": "contractor_network_subnet",
            "action": action,
            "success": False,
        }], mission_phase=0)
        proxy = BlueRewardBreakdownProxy(FakeDelegate(-5, {
            0: {
                "contractor_network_subnet": {
                    "LWF": 0,
                    "ASF": -5,
                    "RIA": -5,
                }
            }
        }))

        self.assertEqual(proxy.calculate_simulation_reward(controller), -5)
        self.assertEqual(proxy.last_breakdown[0]["reward_key"], "ASF")
        self.assertEqual(
            proxy.last_breakdown[0]["component_type"],
            "green_access_service_failure",
        )

    def test_ternary_true_red_impact_has_strict_success_diagnostics(self):
        action = Impact(
            hostname="restricted_zone_a_subnet_server_host_0",
            session=0,
            agent="red_agent_0",
        )
        controller = controller_for([{
            "agent": "red_agent_0",
            "hostname": action.hostname,
            "subnet": "restricted_zone_a_subnet",
            "action": action,
            "success": TernaryEnum.TRUE,
        }], mission_phase=2)
        proxy = BlueRewardBreakdownProxy(FakeDelegate(-3, {
            2: {
                "restricted_zone_a_subnet": {
                    "LWF": -1,
                    "ASF": -3,
                    "RIA": -3,
                }
            }
        }))

        self.assertEqual(proxy.calculate_simulation_reward(controller), -3)
        self.assertEqual(proxy.last_breakdown[0]["reward_key"], "RIA")
        self.assertEqual(
            proxy.last_breakdown[0]["component_type"],
            "red_impact_success",
        )
        component = proxy.last_breakdown[0]
        self.assertEqual(component["success_state"], "TRUE")
        self.assertTrue(component["success_python_truthiness"])
        self.assertTrue(component["delegate_truthiness_triggered"])
        self.assertIsNone(component["semantic_anomaly"])
        self.assertEqual(component["official_contribution"], -3)
        self.assertEqual(
            component["strict_success_counterfactual_contribution"],
            component["official_contribution"],
        )

    def test_ternary_false_truthiness_is_logged_without_changing_reward(self):
        action = Impact(
            hostname="restricted_zone_a_subnet_server_host_0",
            session=0,
            agent="red_agent_0",
        )
        controller = controller_for([{
            "agent": "red_agent_0",
            "hostname": action.hostname,
            "subnet": "restricted_zone_a_subnet",
            "action": action,
            "success": TernaryEnum.FALSE,
        }], mission_phase=2)
        proxy = BlueRewardBreakdownProxy(FakeDelegate(-5, {
            2: {
                "restricted_zone_a_subnet": {
                    "LWF": -1,
                    "ASF": -3,
                    "RIA": -5,
                }
            }
        }))

        returned = proxy.calculate_simulation_reward(controller)

        self.assertEqual(returned, -5)
        self.assertEqual(proxy.last_reward_total, -5)
        self.assertEqual(proxy.breakdown_sum, -5)
        self.assertEqual(proxy.reconciliation_error, 0)
        self.assertTrue(proxy.reconciliation_ok)
        component = proxy.last_breakdown[0]
        self.assertEqual(component["success_state"], "FALSE")
        self.assertTrue(component["success_python_truthiness"])
        self.assertTrue(component["delegate_truthiness_triggered"])
        self.assertEqual(
            component["semantic_anomaly"],
            "ternary_false_truthy",
        )
        self.assertEqual(component["contribution"], -5)
        self.assertEqual(component["official_contribution"], -5)
        self.assertEqual(
            component["strict_success_counterfactual_contribution"],
            0,
        )
        for field in (
            "component_type",
            "success",
            "contribution",
            "reward_key",
            "agent",
            "hostname",
            "subnet",
            "mission_phase",
        ):
            self.assertIn(field, component)

    def test_zero_reward_has_empty_breakdown_and_reconciles(self):
        action = GreenLocalWork(
            "green_agent_0",
            0,
            IPv4Address("10.0.0.3"),
        )
        controller = controller_for([{
            "agent": "green_agent_0",
            "hostname": "contractor_network_subnet_user_host_0",
            "subnet": "contractor_network_subnet",
            "action": action,
            "success": False,
        }], mission_phase=0)
        proxy = BlueRewardBreakdownProxy(FakeDelegate(0, {
            0: {
                "contractor_network_subnet": {
                    "LWF": 0,
                    "ASF": -5,
                    "RIA": -5,
                }
            }
        }))

        self.assertEqual(proxy.calculate_simulation_reward(controller), 0)
        self.assertEqual(proxy.last_breakdown, [])
        self.assertEqual(proxy.breakdown_sum, 0)
        self.assertEqual(proxy.reconciliation_error, 0)
        self.assertTrue(proxy.reconciliation_ok)

    def test_multiple_components_sum_to_delegate_total(self):
        local_work = GreenLocalWork(
            "green_agent_0",
            0,
            IPv4Address("10.0.0.4"),
        )
        impact = Impact(
            hostname="restricted_zone_a_subnet_server_host_0",
            session=0,
            agent="red_agent_0",
        )
        controller = controller_for([
            {
                "agent": "green_agent_0",
                "hostname": "operational_zone_a_subnet_user_host_0",
                "subnet": "operational_zone_a_subnet",
                "action": local_work,
                "success": False,
            },
            {
                "agent": "red_agent_0",
                "hostname": impact.hostname,
                "subnet": "restricted_zone_a_subnet",
                "action": impact,
                "success": True,
            },
        ])
        proxy = BlueRewardBreakdownProxy(FakeDelegate(-13, {
            1: {
                "operational_zone_a_subnet": {
                    "LWF": -10,
                    "ASF": 0,
                    "RIA": -10,
                },
                "restricted_zone_a_subnet": {
                    "LWF": -2,
                    "ASF": -1,
                    "RIA": -3,
                },
            }
        }))

        self.assertEqual(proxy.calculate_simulation_reward(controller), -13)
        self.assertEqual(
            [item["contribution"] for item in proxy.last_breakdown],
            [-10, -3],
        )
        self.assertEqual(proxy.breakdown_sum, -13)

    def test_reconciliation_mismatch_fails_fast(self):
        action = GreenLocalWork(
            "green_agent_0",
            0,
            IPv4Address("10.0.0.5"),
        )
        controller = controller_for([{
            "agent": "green_agent_0",
            "hostname": "operational_zone_a_subnet_user_host_0",
            "subnet": "operational_zone_a_subnet",
            "action": action,
            "success": False,
        }])
        proxy = BlueRewardBreakdownProxy(FakeDelegate(-9, {
            1: {
                "operational_zone_a_subnet": {
                    "LWF": -10,
                    "ASF": 0,
                    "RIA": -10,
                }
            }
        }))

        with self.assertRaisesRegex(
            RewardBreakdownReconciliationError,
            "delegate_total=-9.*breakdown_sum=-10",
        ):
            proxy.calculate_simulation_reward(controller)
        self.assertFalse(proxy.reconciliation_ok)
        self.assertEqual(proxy.reconciliation_error, -1)

    def test_reset_and_tick_forward_to_delegate(self):
        delegate = FakeDelegate(0, {0: {}})
        proxy = BlueRewardBreakdownProxy(delegate)
        proxy.last_breakdown = [{"contribution": -1}]
        proxy.last_reward_total = -1

        self.assertEqual(proxy.tick(), "tick-result")
        self.assertEqual(proxy.reset(), "reset-result")

        self.assertEqual(delegate.tick_calls, 1)
        self.assertEqual(delegate.reset_calls, 1)
        self.assertEqual(proxy.last_breakdown, [])
        self.assertEqual(proxy.last_reward_total, 0)
        self.assertTrue(proxy.reconciliation_ok)


class RewardBreakdownInstallationTests(unittest.TestCase):
    def test_install_is_idempotent_and_wraps_unmodified_delegate(self):
        delegate = BlueRewardMachine("Blue")
        self.assertFalse(hasattr(delegate, "last_breakdown"))
        controller = SimpleNamespace(
            team_reward_calculators={
                "Blue": {"BlueRewardMachine": delegate}
            }
        )

        first = install_blue_reward_breakdown_adapter(controller)
        second = install_blue_reward_breakdown_adapter(controller)

        self.assertIs(first, second)
        self.assertIs(first.delegate, delegate)
        self.assertIs(
            controller.team_reward_calculators["Blue"][
                "BlueRewardMachine"
            ],
            first,
        )
        self.assertIsInstance(first.last_breakdown, list)
        self.assertTrue(first.reconciliation_ok)


if __name__ == "__main__":
    unittest.main()
