# -*- coding: utf-8 -*-
# Paper release, 2026-11-26: English presentation or artifact portability update.
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional

from CybORG.Agents.LLMAgents.analysis_utils import load_prompts_compatible, obs_to_dict
from CybORG.Agents.LLMAgents.llm_adapter.config_loader import ConfigLoader
from CybORG.Agents.LLMAgents.llm_adapter.model_manager import ModelManager


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Extract JSON from a response, allowing fenced blocks and surrounding text."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"```(?:json)?\s*", "", t, flags=re.IGNORECASE).replace("```", "").strip()
    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


class GlobalAttackStatusInterpreter:
    """
    Send the combined environment input as one user message.
    The system prompt specifies the global situation report in JSON.
    """

    def __init__(self, model_config_path: str, prompt_path: str):
        model_config_path = os.path.abspath(model_config_path)
        prompt_path = os.path.abspath(prompt_path)

        self.mm = ModelManager(ConfigLoader.load_model_configuration(model_config_path))
        self.prompts = load_prompts_compatible(prompt_path)
        if not self.prompts:
            raise ValueError(f"prompt is empty/invalid: {prompt_path}")

    def run(self, global_input: Dict[str, Any]) -> Dict[str, Any]:
        user_msg = (
            "# GLOBAL_INPUT_JSON\n"
            f"{json.dumps(global_input, ensure_ascii=False)}\n\n"
            "Return ONLY valid JSON."
        )
        messages = list(self.prompts) + [{"role": "user", "content": user_msg}]
        raw = self.mm.generate_response(messages)

        parsed = _extract_json(raw)
        return {
            "parsed": parsed,   # Parsed object, or None if parsing failed.
            "raw": raw,         # Keep the original response for debugging.
        }


def _compact_obs(obs_dict: Dict[str, Any], max_hosts: int = 5) -> Dict[str, Any]:
    """
    Retain observations for hosts with anomalous signals.
    This bounds the input length for local models.
    """
    if not isinstance(obs_dict, dict):
        return obs_dict

    compact = {}
    host_count = 0
    for key, val in obs_dict.items():
        if not isinstance(val, dict):
            compact[key] = val
            continue
        # Check for suspicious processes and unauthorized sessions.
        val_str = str(val)
        has_anomaly = any(kw in val_str.lower() for kw in [
            "exploit", "malicious", "unknown", "red", "escalat",
            "root", "system", "privileged", "suspicious",
        ])
        if has_anomaly or host_count < max_hosts:
            compact[key] = val
            host_count += 1
        # Skip hosts without anomalous signals.
    return compact


def collect_global_input(
    wrapped_cyborg: Any,
    actions: Optional[Dict[str, Any]] = None,
    target_agent: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Collect detailed observations for the selected agent, when specified.
    For other agents retain only the last and proposed actions.
    """
    ec = wrapped_cyborg.unwrapped.environment_controller

    out: Dict[str, Any] = {
        "observations": {},
        "last_actions": {},
        "proposed_actions": {},
    }

    for agent_name in wrapped_cyborg.agents:
        # Always collect the previous action.
        out["last_actions"][agent_name] = str(ec.get_last_action(agent_name))

        # Always collect the proposed action.
        if actions and agent_name in actions:
            a = actions[agent_name]
            if isinstance(a, int) and hasattr(wrapped_cyborg, "graph_wrapper"):
                a = wrapped_cyborg.graph_wrapper.action_translator(agent_name, a)
            out["proposed_actions"][agent_name] = str(a)

        # Compress the selected agent's observations.
        if target_agent is None or agent_name == target_agent:
            obs_obj = ec.get_last_observation(agent_name)
            obs_dict = obs_to_dict(obs_obj)
            out["observations"][agent_name] = _compact_obs(obs_dict)
        # Omit observations from other agents.

    return out
