# Paper release, 2026-11-26: English presentation or artifact portability update.
# CybORG/Agents/LLMAgents/analysis_utils.py
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

import yaml  # Load the prompt YAML directly.

from CybORG.Agents.LLMAgents.llm_adapter.config_loader import ConfigLoader
from CybORG.Agents.LLMAgents.llm_adapter.model_manager import ModelManager
from CybORG.Agents.LLMAgents.llm_adapter import obs_formatter


# -----------------------------
# Helpers: prompt loading
# -----------------------------

def load_prompts_compatible(prompt_path: str) -> List[Dict[str, str]]:
    """
    Compatible loader for prompt yaml.

    Supports:
    1) list at top-level:
       - role: system
         content: ...
       - role: user
         content: ...
    2) dict with "prompts" key:
       prompts:
         - role: ...
           content: ...
    """
    with open(prompt_path, "r", encoding="utf-8") as f:
        parsed = yaml.safe_load(f)

    if isinstance(parsed, list):
        prompts = parsed
    elif isinstance(parsed, dict):
        prompts = parsed.get("prompts", [])
    else:
        prompts = []

    # normalize items
    out: List[Dict[str, str]] = []
    for item in prompts:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if role and content:
            out.append({"role": role, "content": content})
    return out


# -----------------------------
# Helpers: parse & formatting
# -----------------------------

def parse_action_analysis_json(text: str) -> Dict[str, Any]:
    """
    Parse analyzer output (expects a JSON object with keys:
      - action_analysis
      - reasoning
    Returns safe defaults; never raises.
    """
    fallback = {
        "action_analysis": {
            "action": "NA",
            "intended_effect": "NA",
            "predicted_impacts": {
                "security_improvement": "low",
                "availability_impact": "none",
                "red_team_disruption": "none",
                "green_agent_disruption": "none",
                "mission_risk": "none",
            },
            "phase_appropriateness": "neutral",
            "timing_considerations": "NA",
            "alternative_actions": [],
            "recommended_follow_up": "NA",
            "confidence_score": 0,
        },
        "reasoning": "insufficient evidence",
    }
    if not text:
        return fallback

    t = text.strip()
    t = re.sub(r"```(?:json)?\s*", "", t, flags=re.IGNORECASE).replace("```", "").strip()
    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if not m:
        return fallback

    try:
        obj = json.loads(m.group(0))
        if not isinstance(obj, dict):
            return fallback
        if "action_analysis" not in obj or "reasoning" not in obj:
            return fallback

        aa = obj.get("action_analysis") or {}
        if not isinstance(aa, dict):
            aa = {}

        predicted = aa.get("predicted_impacts") or {}
        if not isinstance(predicted, dict):
            predicted = {}

        def _norm(v: Any, allowed: set[str], default: str) -> str:
            s = str(v).strip().lower()
            return s if s in allowed else default

        action = str(aa.get("action", "NA")).strip() or "NA"
        intended = str(aa.get("intended_effect", "NA")).strip() or "NA"

        predicted_norm = {
            "security_improvement": _norm(predicted.get("security_improvement"), {"low", "medium", "high"}, "low"),
            "availability_impact": _norm(predicted.get("availability_impact"), {"none", "low", "medium", "high", "critical"}, "none"),
            "red_team_disruption": _norm(predicted.get("red_team_disruption"), {"none", "low", "medium", "high"}, "none"),
            "green_agent_disruption": _norm(predicted.get("green_agent_disruption"), {"none", "low", "medium", "high"}, "none"),
            "mission_risk": _norm(predicted.get("mission_risk"), {"none", "low", "medium", "high", "critical"}, "none"),
        }

        phase = _norm(aa.get("phase_appropriateness"), {"very_poor", "poor", "neutral", "good", "excellent"}, "neutral")
        timing = str(aa.get("timing_considerations", "NA")).strip() or "NA"
        follow = str(aa.get("recommended_follow_up", "NA")).strip() or "NA"

        alts = aa.get("alternative_actions", [])
        if isinstance(alts, str):
            alts = [alts]
        if not isinstance(alts, list):
            alts = []
        alts = [str(x).strip() for x in alts if str(x).strip()][:6]

        conf = aa.get("confidence_score", 0)
        try:
            conf_int = int(float(conf))
        except Exception:
            conf_int = 0
        conf_int = max(0, min(100, conf_int))

        reasoning = str(obj.get("reasoning", "insufficient evidence")).strip() or "insufficient evidence"
        reasoning = reasoning[:2000]

        return {
            "action_analysis": {
                "action": action,
                "intended_effect": intended,
                "predicted_impacts": predicted_norm,
                "phase_appropriateness": phase,
                "timing_considerations": timing,
                "alternative_actions": alts,
                "recommended_follow_up": follow,
                "confidence_score": conf_int,
            },
            "reasoning": reasoning,
        }
    except Exception:
        return fallback


def action_to_str(action_obj: Any) -> str:
    """Convert CybORG action object to a readable string for the analyzer."""
    if action_obj is None:
        return "NA"
    if isinstance(action_obj, str):
        return action_obj

    name = action_obj.__class__.__name__

    host = getattr(action_obj, "hostname", None)
    if host:
        return f"{name} host:{host}"

    for k in ["to_subnet", "subnet", "target_subnet", "dest_subnet"]:
        v = getattr(action_obj, k, None)
        if v:
            return f"{name} subnet:{v}"

    from_subnet = getattr(action_obj, "from_subnet", None)
    to_subnet = getattr(action_obj, "to_subnet", None)
    if from_subnet and to_subnet:
        return f"{name} from:{from_subnet} to:{to_subnet}"

    return name


def build_analysis_user_msg(agent_name: str, obs_message: str, action_str: str, reason: str) -> str:
    decision = {"action": action_str, "reason": reason or "NA"}
    return (
        f"AGENT_NAME: {agent_name}\n\n"
        f"# OBSERVATION\n{obs_message}\n\n"
        f"# PROPOSED_DECISION_JSON\n{json.dumps(decision, ensure_ascii=True)}"
    )


# -----------------------------
# Observation -> dict
# -----------------------------

def _sanitize_for_json(x: Any) -> Any:
    """Turn tensors/arrays/enums/objects into JSON-ish python primitives."""
    import numpy as np

    if isinstance(x, dict):
        return {str(k): _sanitize_for_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sanitize_for_json(v) for v in x]

    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()

    try:
        import torch  # type: ignore
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().tolist()
    except Exception:
        pass

    try:
        import enum, ipaddress
        if isinstance(x, enum.Enum):
            return str(x)
        if isinstance(x, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
            return str(x)
    except Exception:
        pass

    if isinstance(x, (bytes, bytearray)):
        try:
            return x.decode("utf-8", errors="ignore")
        except Exception:
            return str(x)

    if isinstance(x, (str, int, float, bool)) or x is None:
        return x

    return str(x)


def obs_to_dict(obs: Any) -> Dict[str, Any]:
    """
    Convert various observation containers into a plain python dict (json-like).
    """
    if isinstance(obs, (tuple, list)) and len(obs) == 2 and isinstance(obs[1], (dict, bool)):
        return obs_to_dict(obs[0])

    if isinstance(obs, dict):
        return _sanitize_for_json(obs)

    for attr in ("data", "raw", "observation", "obs"):
        if hasattr(obs, attr):
            try:
                v = getattr(obs, attr)
                if isinstance(v, dict):
                    return _sanitize_for_json(v)
                if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[1], (dict, bool)):
                    return obs_to_dict(v[0])
            except Exception:
                pass

    if hasattr(obs, "to_dict"):
        try:
            v = obs.to_dict()
            if isinstance(v, dict):
                return _sanitize_for_json(v)
        except Exception:
            pass

    if hasattr(obs, "__dict__"):
        try:
            d = {str(k): _sanitize_for_json(v) for k, v in vars(obs).items()}
            if "data" in d and isinstance(d["data"], dict):
                return _sanitize_for_json(d["data"])
            return _sanitize_for_json(d)
        except Exception:
            pass

    return {"_obs": str(obs)}


# -----------------------------
# SimpleImpactAnalyzer
# -----------------------------

class SimpleImpactAnalyzer:
    """
    Minimal impact analyzer wrapper.
    """

    def __init__(self, analysis_model_config_path: str, analysis_prompt_path: str):
        # Preserve absolute paths passed by evaluation.py.
        analysis_model_config_path = os.path.abspath(analysis_model_config_path)
        analysis_prompt_path = os.path.abspath(analysis_prompt_path)

        if not os.path.exists(analysis_model_config_path):
            raise FileNotFoundError(f"analysis model config not found: {analysis_model_config_path}")
        if not os.path.exists(analysis_prompt_path):
            raise FileNotFoundError(f"analysis prompt not found: {analysis_prompt_path}")

        self.mm = ModelManager(ConfigLoader.load_model_configuration(analysis_model_config_path))

        # The YAML loader also accepts a list of prompts.
        self.prompts = load_prompts_compatible(analysis_prompt_path)
        if not self.prompts:
            raise ValueError(f"analysis prompts is empty or invalid: {analysis_prompt_path}")

    def analyze(
        self,
        agent_name: str,
        observation: Any,
        last_action_str: str,
        action_obj: Any,
        reason: str = "NA",
    ) -> Dict[str, Any]:
        try:
            obs_dict = obs_to_dict(observation)

            obs_message = obs_formatter.format_observation(
                obs_dict,
                last_action_str,
                agent_name,
            )

            action_str = action_to_str(action_obj)
            user_msg = build_analysis_user_msg(agent_name, obs_message, action_str, reason or "NA")

            messages = list(self.prompts) + [{"role": "user", "content": user_msg}]
            analysis_raw = self.mm.generate_response(messages)

            out = parse_action_analysis_json(analysis_raw)
            out["analysis_raw"] = analysis_raw
            return out
        except Exception as e:
            return {
                "action_analysis": {
                    "action": "NA",
                    "intended_effect": "NA",
                    "predicted_impacts": {
                        "security_improvement": "low",
                        "availability_impact": "none",
                        "red_team_disruption": "none",
                        "green_agent_disruption": "none",
                        "mission_risk": "none",
                    },
                    "phase_appropriateness": "neutral",
                    "timing_considerations": "NA",
                    "alternative_actions": [],
                    "recommended_follow_up": "NA",
                    "confidence_score": 0,
                },
                "reasoning": "insufficient evidence",
                "analysis_raw": f"ERROR: {e}",
            }

    # Support the analyzer.audit call in evaluation.py.
    def audit(self, *args, **kwargs):
        return self.analyze(*args, **kwargs)
