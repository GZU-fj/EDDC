# Paper release, 2026-11-26: English presentation or artifact portability update.
# CybORG/Agents/LLMAgents/audit_utils.py
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict

from CybORG.Agents.LLMAgents.llm_adapter.config_loader import ConfigLoader
from CybORG.Agents.LLMAgents.llm_adapter.model_manager import ModelManager
from CybORG.Agents.LLMAgents.llm_adapter import obs_formatter


# -----------------------------
# Helpers: parse & formatting
# -----------------------------

def parse_audit_json(text: str) -> Dict[str, Any]:
    """
    Parse auditor output. Always returns dict with keys:
      - reasonable: bool
      - audit_reason: str
    """
    fallback = {"reasonable": False, "audit_reason": "insufficient evidence"}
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
        if "reasonable" not in obj or "audit_reason" not in obj:
            return fallback

        reasonable = obj["reasonable"]
        if isinstance(reasonable, str):
            reasonable = reasonable.strip().lower() == "true"
        elif not isinstance(reasonable, bool):
            reasonable = False

        audit_reason = str(obj["audit_reason"]).strip()
        if not audit_reason:
            audit_reason = "insufficient evidence"
        audit_reason = audit_reason[:120]

        return {"reasonable": bool(reasonable), "audit_reason": audit_reason}
    except Exception:
        return fallback


def action_to_str(action_obj: Any) -> str:
    """Convert CybORG action object to a readable string for auditor."""
    if action_obj is None:
        return "NA"
    if isinstance(action_obj, str):
        return action_obj

    name = action_obj.__class__.__name__

    host = getattr(action_obj, "hostname", None)
    if host:
        return f"{name} host:{host}"

    # Try alternate subnet field names.
    for k in ["to_subnet", "subnet", "target_subnet", "dest_subnet"]:
        v = getattr(action_obj, k, None)
        if v:
            return f"{name} subnet:{v}"

    from_subnet = getattr(action_obj, "from_subnet", None)
    to_subnet = getattr(action_obj, "to_subnet", None)
    if from_subnet and to_subnet:
        return f"{name} from:{from_subnet} to:{to_subnet}"

    return name


def build_audit_user_msg(agent_name: str, obs_message: str, action_str: str, reason: str) -> str:
    decision = {"action": action_str, "reason": reason or "NA"}
    return (
        f"AGENT_NAME: {agent_name}\n\n"
        f"# OBSERVATION\n{obs_message}\n\n"
        f"# PROPOSED_DECISION_JSON\n{json.dumps(decision, ensure_ascii=True)}"
    )


# -----------------------------
# Observation -> dict (key fix)
# -----------------------------

def _sanitize_for_json(x: Any) -> Any:
    """Turn tensors/arrays/enums/objects into JSON-ish python primitives."""
    import numpy as np

    # dict
    if isinstance(x, dict):
        return {str(k): _sanitize_for_json(v) for k, v in x.items()}

    # list/tuple
    if isinstance(x, (list, tuple)):
        return [_sanitize_for_json(v) for v in x]

    # numpy array / scalars
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()

    # torch tensor
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().tolist()
    except Exception:
        pass

    # enum / ipaddress
    try:
        import enum, ipaddress
        if isinstance(x, enum.Enum):
            return str(x)
        if isinstance(x, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
            return str(x)
    except Exception:
        pass

    # bytes
    if isinstance(x, (bytes, bytearray)):
        try:
            return x.decode("utf-8", errors="ignore")
        except Exception:
            return str(x)

    # primitive
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x

    # fallback
    return str(x)


def obs_to_dict(obs: Any) -> Dict[str, Any]:
    """
    Convert various observation containers into a plain python dict (json-like),
    so obs_formatter.format_observation() can work.

    Handles:
    - dict
    - CybORG Observation-like objects (with .data / .raw / .observation / .obs)
    - wrappers like (obs, info) / (obs, done_flag) -> unwrap obs
    - to_dict()
    - __dict__ fallback
    """
    # unwrap common (obs, info) or (obs, bool) wrappers
    if isinstance(obs, (tuple, list)) and len(obs) == 2 and isinstance(obs[1], (dict, bool)):
        return obs_to_dict(obs[0])

    # already dict
    if isinstance(obs, dict):
        return _sanitize_for_json(obs)

    # common Observation patterns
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

    # has to_dict()
    if hasattr(obs, "to_dict"):
        try:
            v = obs.to_dict()
            if isinstance(v, dict):
                return _sanitize_for_json(v)
        except Exception:
            pass

    # __dict__ fallback
    if hasattr(obs, "__dict__"):
        try:
            d = {str(k): _sanitize_for_json(v) for k, v in vars(obs).items()}
            # Some Observation types store main payload in d["data"]
            if "data" in d and isinstance(d["data"], dict):
                return _sanitize_for_json(d["data"])
            return _sanitize_for_json(d)
        except Exception:
            pass

    # last resort
    return {"_obs": str(obs)}


# -----------------------------
# SimpleAuditor
# -----------------------------

class SimpleAuditor:
    """
    Minimal auditor wrapper that you can import in evaluation.py and call:
      auditor.audit(agent_name, observation, last_action_str, action_obj, reason)
    """

    def __init__(self, audit_model_config_path: str, audit_prompt_path: str):
        """
        Paths:
        - If you pass relative paths, they will be resolved relative to the LLMAgents directory
          (CybORG/Agents/LLMAgents), NOT evaluation.py.
        """
        # LLMAgents directory (this file lives in CybORG/Agents/LLMAgents/)
        llm_agents_dir = os.path.abspath(os.path.dirname(__file__))

        def _resolve(p: str) -> str:
            if os.path.isabs(p):
                return p
            # resolve relative to LLMAgents dir
            return os.path.abspath(os.path.join(llm_agents_dir, p))

        audit_model_config_path = _resolve(audit_model_config_path)
        audit_prompt_path = _resolve(audit_prompt_path)

        if not os.path.exists(audit_model_config_path):
            raise FileNotFoundError(f"audit model config not found: {audit_model_config_path}")
        if not os.path.exists(audit_prompt_path):
            raise FileNotFoundError(f"audit prompt not found: {audit_prompt_path}")

        self.mm = ModelManager(ConfigLoader.load_model_configuration(audit_model_config_path))
        self.prompts = ConfigLoader.load_prompts(audit_prompt_path)

    def audit(
        self,
        agent_name: str,
        observation: Any,
        last_action_str: str,
        action_obj: Any,
        reason: str = "NA",
    ) -> Dict[str, Any]:
        """
        Run auditor BEFORE env.step().

        observation can be dict / Observation / (obs, info) wrapper etc.
        We will convert it to dict then format with obs_formatter.
        """
        try:
            obs_dict = obs_to_dict(observation)

            # IMPORTANT: always use obs_formatter as requested
            obs_message = obs_formatter.format_observation(
                obs_dict,
                last_action_str,
                agent_name,
            )

            action_str = action_to_str(action_obj)
            user_msg = build_audit_user_msg(agent_name, obs_message, action_str, reason or "NA")

            messages = list(self.prompts) + [{"role": "user", "content": user_msg}]
            audit_raw = self.mm.generate_response(messages)

            out = parse_audit_json(audit_raw)
            out["audit_raw"] = audit_raw
            return out

        except Exception as e:
            return {
                "reasonable": False,
                "audit_reason": "insufficient evidence",
                "audit_raw": f"ERROR: {e}",
            }
