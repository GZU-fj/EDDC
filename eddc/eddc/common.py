"""Small action utilities used by the canonical EDDC pipeline.

Risk routing should prefer environment-provided action semantics. The legacy
sets below are retained only for configurations that explicitly disable
action_semantics.
"""

from __future__ import annotations

import re
from typing import Any, Set


LEGACY_CAGE4_HIGH_RISK_ACTION_TYPES: Set[str] = {"Restore", "Remove"}
LEGACY_CAGE4_LOW_RISK_ACTION_TYPES: Set[str] = {
    "Monitor",
    "Analyse",
    "DeployDecoy",
    "Sleep",
    "BlockTrafficZone",
    "AllowTrafficZone",
}
HIGH_RISK_ACTION_TYPES = LEGACY_CAGE4_HIGH_RISK_ACTION_TYPES
LOW_RISK_ACTION_TYPES = LEGACY_CAGE4_LOW_RISK_ACTION_TYPES
HIGH_RISK_ACTIONS = LEGACY_CAGE4_HIGH_RISK_ACTION_TYPES
LOW_RISK_ACTIONS = LEGACY_CAGE4_LOW_RISK_ACTION_TYPES
HOST_ACTIONS: Set[str] = {"Analyse", "Remove", "Restore", "DeployDecoy"}
SUBNET_ACTIONS: Set[str] = {"BlockTrafficZone", "AllowTrafficZone"}


def action_to_str(action_obj: Any) -> str:
    """Convert a CybORG action object, primitive action, or missing action to text."""
    if action_obj is None:
        return "NA"
    if isinstance(action_obj, str):
        raw = action_obj.strip()
        host_match = re.fullmatch(
            r"(Analyse|Remove|Restore|DeployDecoy)\s+(?:host\s*:\s*)?([^\s,}]+)",
            raw,
        )
        if host_match:
            return f"{host_match.group(1)} host:{host_match.group(2)}"
        subnet_match = re.fullmatch(
            r"(BlockTrafficZone|AllowTrafficZone)\s+(?:subnet\s*:\s*)?([^\s,}]+)",
            raw,
        )
        if subnet_match:
            return f"{subnet_match.group(1)} subnet:{subnet_match.group(2)}"
        return raw

    name = action_obj.__class__.__name__
    if name in HOST_ACTIONS:
        for key in ("hostname", "host", "target_hostname", "target"):
            host = getattr(action_obj, key, None)
            if host:
                return f"{name} host:{host}"

    if name in SUBNET_ACTIONS:
        from_subnet = getattr(action_obj, "from_subnet", None) or getattr(
            action_obj, "source_subnet", None
        )
        to_subnet = getattr(action_obj, "to_subnet", None) or getattr(
            action_obj, "dest_subnet", None
        )
        if from_subnet and to_subnet:
            return f"{name} from:{from_subnet} to:{to_subnet}"

        for key in (
            "subnet",
            "target_subnet",
            "source_subnet",
            "from_subnet",
            "to_subnet",
            "dest_subnet",
            "zone",
            "target",
            "target_zone",
        ):
            value = getattr(action_obj, key, None)
            if value:
                return f"{name} subnet:{value}"

    host = getattr(action_obj, "hostname", None)
    if host:
        return f"{name} host:{host}"
    return name


def is_low_risk_action(action_obj: Any) -> bool:
    """Return the legacy CAGE-4 low-risk route when semantics are disabled."""
    name = action_to_str(action_obj)
    return any(low_risk in name for low_risk in LOW_RISK_ACTIONS)


def is_high_risk_action(action_obj: Any) -> bool:
    """Return the legacy CAGE-4 audit route when semantics are disabled."""
    name = action_to_str(action_obj)
    return any(high_risk in name for high_risk in HIGH_RISK_ACTIONS)
