"""Pure offline decision comparison; reuse the Stage-1 action parser."""
from collections.abc import Mapping
try:
    from data_preparation.core import action_semantics
except ImportError:
    from ..data_preparation.core import action_semantics

SEMANTICS_VERSION = "offline-decision-semantics-v2"


def normalize_decision(value):
    if not isinstance(value, Mapping):
        return None
    action = action_semantics(value.get("controller_action_token"))
    kind = action["action_type"]
    if kind in {"Monitor", "Sleep"}:
        action.update(source=None, target=None, hostname=None)
    elif kind in {"Analyse", "DeployDecoy", "Remove", "Restore"}:
        if not action["hostname"] or action["source"] or action["target"]:
            return None
    elif kind in {"AllowTrafficZone", "BlockTrafficZone"}:
        if not action["source"] or not action["target"] or action["hostname"]:
            return None
    else:
        return None
    for key in ("control_decision", "execution_disposition"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            return None
        action[key] = value[key].strip()
    return action


def compare_decisions(left, right):
    a, b = normalize_decision(left), normalize_decision(right)
    status = "UNMAPPABLE" if a is None or b is None else ("EQUIVALENT" if a == b else "DIFFERENT")
    return {"version": SEMANTICS_VERSION, "status": status,
            "equivalent": None if status == "UNMAPPABLE" else a == b,
            "expected": a, "observed": b}
