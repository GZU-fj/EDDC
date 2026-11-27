# Modified by the EDDC project. Defender agent integration.
# Source: r4wd3r/llms-are-acd, revision 4f5be259847dfcb512b904efd0e054cc4783324e.
# See docs/THIRD_PARTY.md for the upstream Apache-2.0 license and component notices.
# Paper release, 2026-11-26: English presentation or artifact portability update.
import numpy as np
from gym import Space
from CybORG.Agents import BaseAgent
from ray.rllib.policy.policy import Policy
from CybORG.Agents.LLMAgents.obs_wrapper import EMPTY_MESSAGE, EnterpriseObsWrapper

def RLLib_shim(env, msg_agents: dict):
    return EnterpriseObsWrapper(env, msg_agents=msg_agents)

class DefenderAgent(BaseAgent):
    def __init__(self, name: str, policy: Policy, obs_space: np.ndarray):
        super().__init__(name)
        self.policy = policy(obs_space, None, {"agent_name": name}) # FIXME: This might be a little weird
        self.obs_space = obs_space
        self.end_episode()

    def get_action(self, observation: np.ndarray, action_space: Space):
        # self.last_action, _, _ = self.policy.compute_single_action(obs=observation, prev_action=self.last_action)
        # self.step += 1
        # return self.last_action
        self.last_action, _, info = self.policy.compute_single_action(
            obs=observation,
            prev_action=self.last_action
        )
        self.last_reason = (info or {}).get("reason", "NA")  # NEW
        self.step += 1
        return self.last_action

    def end_episode(self):
        self.step = 0
        self.last_action = None
        """Agent extension."""
        self.last_reason = "NA"

    def get_message(self, message_data: tuple[set], message_space: Space) -> np.ndarray:
        return np.ones(EMPTY_MESSAGE.shape, dtype=bool)


    # Evaluation interface.
    def get_audit_decision(self, observation, action_obj=None, reason: str = None) -> dict:
        """
        Shared entry point used by evaluation.py.
        observation is the current value of observations[agent_name].
        action_obj defaults to self.last_action.
        reason is optional and may be NA for a DRL action.
        """
        # Resolve the action before auditing.
        if action_obj is None:
            action_obj = self.last_action

        if reason is None:
            reason = getattr(self, "last_reason", "NA")

        # Delegate to the policy.
        if hasattr(self.policy, "get_audit_decision"):
            return self.policy.get_audit_decision(obs=observation, action_obj=action_obj, reason=reason)

        return {"reasonable": False, "audit_reason": "insufficient evidence"}

