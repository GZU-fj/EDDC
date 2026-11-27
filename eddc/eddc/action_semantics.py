"""Environment-provided action semantics for EDDC decisions."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import yaml

from .common import action_to_str


REQUIRED_ACTION_FIELDS = (
    "category",
    "target_scope",
    "disruptiveness",
    "reversibility",
    "collateral_risk",
    "evidence_requirement",
    "default_risk_tier",
    "safer_alternatives",
    "explanation_policy",
)
ENVIRONMENT_EFFECT_FIELDS = {
    "mechanism",
    "host_isolation",
    "host_reimage",
    "host_shutdown",
    "downtime_expected",
    "duration_ticks",
    "direct_cost",
}
UNKNOWN_ACTION_POLICY = (
    "Unknown actions use a fail-closed semantics fallback: require strong "
    "evidence, treat the risk tier as unknown_high, and do not silently handle "
    "the action as low risk."
)
UNKNOWN_ACTION_SEMANTICS = {
    "category": "unknown",
    "target_scope": "unknown",
    "disruptiveness": "unknown",
    "reversibility": "unknown",
    "collateral_risk": "unknown",
    "evidence_requirement": "strong",
    "default_risk_tier": "unknown_high",
    "safer_alternatives": ["Monitor"],
    "explanation_policy": UNKNOWN_ACTION_POLICY,
}
_LOW_AUTO_APPROVE_RISK_TIERS = {"none", "very_low", "low", "low_medium"}
_HIGH_EVIDENCE_REQUIREMENTS = {"moderate_to_high", "strong"}
_HIGH_DISRUPTIVENESS = {"medium_high", "high", "critical"}
_LOW_REVERSIBILITY = {"low", "limited", "none"}


class ActionSemanticsProvider:
    """Load and query action semantics supplied by an environment adapter."""

    def __init__(
        self,
        *,
        enabled: bool,
        version: Optional[str] = None,
        environment: Optional[str] = None,
        description: Optional[str] = None,
        actions: Optional[Mapping[str, Mapping[str, Any]]] = None,
        source_path: Optional[Union[str, Path]] = None,
        config_digest: Optional[str] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.version = str(version or "") or None
        self.environment = str(environment or "") or None
        self.description = str(description or "") or None
        self.source_path = Path(source_path).resolve() if source_path else None
        self.config_digest = config_digest
        self.actions = {
            str(key): _validate_action_semantics(str(key), value)
            for key, value in dict(actions or {}).items()
        }
        self._key_index = {_normalize_key(key): key for key in self.actions}

    @classmethod
    def disabled(cls) -> "ActionSemanticsProvider":
        return cls(enabled=False)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ActionSemanticsProvider":
        source_path = Path(path).resolve()
        raw_bytes = source_path.read_bytes()
        config = yaml.safe_load(raw_bytes.decode("utf-8")) or {}
        if not isinstance(config, Mapping):
            raise ValueError(f"action semantics config must be a mapping: {source_path}")
        actions = config.get("actions")
        if not isinstance(actions, Mapping) or not actions:
            raise ValueError(
                f"action semantics config must define a non-empty actions mapping: {source_path}"
            )
        digest = hashlib.sha256(raw_bytes).hexdigest()
        return cls(
            enabled=True,
            version=config.get("version"),
            environment=config.get("environment"),
            description=config.get("description"),
            actions=actions,
            source_path=source_path,
            config_digest=digest,
        )

    def resolve_action_key(self, action: Any) -> str:
        if not self.enabled:
            return "unknown"
        action_text = action_to_str(action)
        parsed_type = _parse_action_type(action_text)
        for candidate in (parsed_type, action_text.split(None, 1)[0] if action_text else None):
            if not candidate:
                continue
            canonical = self._key_index.get(_normalize_key(candidate))
            if canonical:
                return canonical
        return "unknown"

    def lookup(self, action: Any) -> Dict[str, Any]:
        action_text = action_to_str(action)
        action_key = self.resolve_action_key(action)
        matched = self.enabled and action_key in self.actions
        semantics = (
            dict(self.actions[action_key]) if matched else dict(UNKNOWN_ACTION_SEMANTICS)
        )
        semantics["safer_alternatives"] = list(semantics.get("safer_alternatives") or [])
        if isinstance(semantics.get("environment_effect"), Mapping):
            semantics["environment_effect"] = dict(semantics["environment_effect"])
        return {
            "action_key": action_key if matched else "unknown",
            "matched": bool(matched),
            "action_text": action_text,
            "environment": self.environment,
            "version": self.version,
            "source": self.source_summary(),
            **semantics,
        }

    def available_for_prompt(self) -> list[Dict[str, Any]]:
        if not self.enabled:
            return []
        return [
            {"action_key": key, **dict(value)}
            for key, value in sorted(self.actions.items(), key=lambda item: item[0])
        ]

    def alternatives_for_prompt(self, action: Any) -> list[Dict[str, Any]]:
        current = self.lookup(action)
        alternatives = current.get("safer_alternatives")
        if not isinstance(alternatives, list):
            return []
        return [self.lookup(str(action_key)) for action_key in alternatives]

    def source_summary(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "environment": self.environment,
            "version": self.version,
            "path": str(self.source_path) if self.source_path else None,
            "config_digest": self.config_digest,
            "unknown_policy": UNKNOWN_ACTION_POLICY,
        }

    def manifest_fields(self) -> Dict[str, Any]:
        return {
            "action_semantics_enabled": self.enabled,
            "action_semantics_environment": self.environment,
            "action_semantics_version": self.version,
            "action_semantics_path": str(self.source_path) if self.source_path else None,
            "action_semantics_unknown_policy": UNKNOWN_ACTION_POLICY,
            "action_semantics_hash": self.config_digest,
            "action_semantics_config_digest": self.config_digest,
        }

    def is_low_risk_auto_approve(self, action: Any) -> bool:
        if not self.enabled:
            return False
        semantics = self.lookup(action)
        if not semantics.get("matched"):
            return False
        if _norm(semantics.get("category")) == "no_operation":
            return True
        risk_tier = _norm(semantics.get("default_risk_tier"))
        if risk_tier not in _LOW_AUTO_APPROVE_RISK_TIERS:
            return False
        if _norm(semantics.get("evidence_requirement")) in _HIGH_EVIDENCE_REQUIREMENTS:
            return False
        if _norm(semantics.get("disruptiveness")) in _HIGH_DISRUPTIVENESS:
            return False
        if _norm(semantics.get("reversibility")) in _LOW_REVERSIBILITY:
            return False
        return True


def load_action_semantics(
    config: Optional[Mapping[str, Any]],
    config_path: Union[str, Path],
) -> ActionSemanticsProvider:
    config = dict(config or {})
    if not config or not bool(config.get("enabled", False)):
        return ActionSemanticsProvider.disabled()
    raw_path = config.get("path")
    if not raw_path:
        raise ValueError("action_semantics.enabled requires action_semantics.path")
    path = Path(raw_path)
    if not path.is_absolute():
        path = Path(config_path).resolve().parent / path
    return ActionSemanticsProvider.load(path)


def _validate_action_semantics(action_key: str, value: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"action semantics for {action_key} must be a mapping")
    missing = [field for field in REQUIRED_ACTION_FIELDS if field not in value]
    if missing:
        raise ValueError(
            f"action semantics for {action_key} missing required fields: {', '.join(missing)}"
        )
    normalized = {field: value.get(field) for field in REQUIRED_ACTION_FIELDS}
    alternatives = normalized.get("safer_alternatives")
    if alternatives is None:
        normalized["safer_alternatives"] = []
    elif isinstance(alternatives, (list, tuple)):
        normalized["safer_alternatives"] = [str(item) for item in alternatives]
    else:
        raise ValueError(f"safer_alternatives for {action_key} must be a list")
    if "environment_effect" in value:
        normalized["environment_effect"] = _validate_environment_effect(
            action_key, value.get("environment_effect")
        )
    return normalized


def _validate_environment_effect(action_key: str, value: Any) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"environment_effect for {action_key} must be a mapping")
    unknown = sorted(set(value) - ENVIRONMENT_EFFECT_FIELDS)
    if unknown:
        raise ValueError(
            f"environment_effect for {action_key} has unknown fields: {', '.join(unknown)}"
        )
    output = dict(value)
    if "mechanism" in output and not str(output["mechanism"] or "").strip():
        raise ValueError(
            f"environment_effect.mechanism for {action_key} must be non-empty"
        )
    for field in (
        "host_isolation",
        "host_reimage",
        "host_shutdown",
        "downtime_expected",
    ):
        if field in output and not isinstance(output[field], bool):
            raise ValueError(
                f"environment_effect.{field} for {action_key} must be boolean"
            )
    duration = output.get("duration_ticks")
    if "duration_ticks" in output and (
        isinstance(duration, bool) or not isinstance(duration, int) or duration < 0
    ):
        raise ValueError(
            f"environment_effect.duration_ticks for {action_key} must be a non-negative integer"
        )
    direct_cost = output.get("direct_cost")
    if "direct_cost" in output and (
        isinstance(direct_cost, bool)
        or not isinstance(direct_cost, (int, float))
        or not math.isfinite(float(direct_cost))
    ):
        raise ValueError(
            f"environment_effect.direct_cost for {action_key} must be finite"
        )
    return output


def _parse_action_type(action_text: Any) -> Optional[str]:
    text = "" if action_text is None else str(action_text).strip()
    if not text:
        return None
    try:
        from .pipeline import parse_executable_action

        parsed = parse_executable_action(text)
        action_type = parsed.get("action_type") if isinstance(parsed, Mapping) else None
        if action_type:
            return str(action_type)
    except Exception:
        pass
    match = re.match(r"^([A-Za-z][A-Za-z0-9_]*)", text)
    return match.group(1) if match else None


def _normalize_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").strip().lower())


def _norm(value: Any) -> str:
    return str(value or "").strip().lower()


def stable_config_digest(config: Mapping[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=True, sort_keys=True, default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()
