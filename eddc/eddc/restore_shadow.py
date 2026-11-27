"""Deterministic Restore intent support and strict retarget candidates."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional

from .common import action_to_str
from .policy_metadata import (
    POLICY_METADATA_INSTRUMENTATION,
    POLICY_METADATA_SOURCE,
)
from .remove_shadow import MEDIUM_SIGNAL_TYPES, REMOVE_RETARGET_MEDIUM_STAGES


def build_restore_retarget_context(
    *,
    action: Any,
    restore_evidence_gate: Optional[Mapping[str, Any]],
    policy_metadata: Optional[Mapping[str, Any]],
    structured_local_events: Optional[Iterable[Mapping[str, Any]]],
    graph_trace: Optional[Mapping[str, Any]],
    precomputed_candidates: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build strict strong-evidence retarget candidates for PPO Restore."""
    metadata = dict(policy_metadata or {})
    gate = dict(restore_evidence_gate or {})
    original_target = _restore_target(action)
    context: Dict[str, Any] = {
        "mode": "normal_generation",
        "restore_type_prob": metadata.get("restore_type_prob"),
        "top1_host_action_type_prob": metadata.get(
            "top1_host_action_type_prob"
        ),
        "restore_type_relative_prob": metadata.get(
            "restore_type_relative_prob"
        ),
        "restore_type_rank": metadata.get("restore_type_rank"),
        "restore_type_support_available": False,
        "restore_type_support_passed": False,
        "restore_retarget_eligible": False,
        "restore_retarget_candidates": [],
        "restore_shadow_candidates": [],
        "restore_retarget_selected_target": None,
        "restore_retarget_applied": False,
        "restore_retarget_reason": "not_original_restore",
        "restore_audit_decision": None,
        "restore_audit_reason": None,
        "original_target": original_target,
        "original_target_evidence_reason": gate.get("reason"),
    }
    if original_target is None:
        return context
    if str(metadata.get("restore_target") or "") != original_target:
        context["restore_retarget_reason"] = "policy_restore_target_mismatch"
        return context

    support_available = _restore_type_support_available(metadata)
    type_rank = _positive_int(metadata.get("restore_type_rank"))
    type_relative = _number(metadata.get("restore_type_relative_prob"))
    support_passed = bool(
        support_available
        and type_rank is not None
        and type_rank <= 2
        and type_relative is not None
        and type_relative >= 0.70
    )
    context["restore_type_support_available"] = support_available
    context["restore_type_support_passed"] = support_passed

    target_support = _restore_target_support_by_host(metadata)
    strong, medium = _structured_restore_candidates(
        structured_local_events,
        target_support,
        original_target,
    )
    graph_medium = _graph_restore_candidates(
        graph_trace,
        target_support,
        original_target,
    )
    for hostname in strong:
        medium.pop(hostname, None)
        graph_medium.pop(hostname, None)
    context["restore_retarget_candidates"] = (
        [dict(item) for item in precomputed_candidates if isinstance(item, Mapping)]
        if precomputed_candidates is not None
        else sorted(strong.values(), key=_candidate_sort_key)[:3]
    )
    context["restore_shadow_candidates"] = _merge_shadow_candidates(
        medium,
        graph_medium,
    )

    if gate.get("decision") == "blocked":
        context["restore_retarget_reason"] = "original_restore_gate_blocked"
        return context
    if not support_available:
        context["restore_retarget_reason"] = "restore_type_support_unavailable"
        return context
    if not support_passed:
        context["restore_retarget_reason"] = "restore_type_support_below_threshold"
        return context
    if not context["restore_retarget_candidates"]:
        context["restore_retarget_reason"] = "no_strong_restore_candidate"
        return context

    context.update(
        mode="restore_retarget",
        restore_retarget_eligible=True,
        restore_retarget_reason="eligible_strong_restore_candidate_available",
    )
    return context


def build_restore_retarget_candidate_pool(
    *,
    action: Any,
    policy_metadata: Optional[Mapping[str, Any]],
    structured_local_events: Optional[Iterable[Mapping[str, Any]]],
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Precompute only exact structured-local strong Restore candidates."""
    metadata = dict(policy_metadata or {})
    original_target = _restore_target(action)
    if (
        original_target is None
        or str(metadata.get("restore_target") or "") != original_target
        or not _restore_type_support_available(metadata)
    ):
        return []
    rank = _positive_int(metadata.get("restore_type_rank"))
    relative = _number(metadata.get("restore_type_relative_prob"))
    if rank is None or rank > 2 or relative is None or relative < 0.70:
        return []
    target_support = _restore_target_support_by_host(metadata)
    strong, _ = _structured_restore_candidates(
        structured_local_events,
        target_support,
        original_target,
    )
    return sorted(strong.values(), key=_candidate_sort_key)[:max(0, int(limit))]


def _restore_type_support_available(metadata: Mapping[str, Any]) -> bool:
    return bool(
        metadata.get("policy_metadata_available") is True
        and metadata.get("policy_metadata_source") == POLICY_METADATA_SOURCE
        and metadata.get("policy_metadata_instrumentation")
        == POLICY_METADATA_INSTRUMENTATION
        and metadata.get("restore_probability_status") == "available"
        and metadata.get("restore_type_support_available") is True
        and _number(metadata.get("top1_host_action_type_prob")) not in (None, 0.0)
    )


def _restore_target_support_by_host(
    metadata: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}
    values = metadata.get("restore_target_support")
    if not isinstance(values, list):
        return output
    for value in values:
        if not isinstance(value, Mapping):
            continue
        hostname = str(value.get("hostname") or "").strip()
        relative = _number(value.get("relative_restore_target_prob"))
        rank = _positive_int(value.get("restore_target_rank"))
        if (
            hostname
            and relative is not None
            and relative >= 0.70
            and rank is not None
            and rank <= 10
        ):
            output[hostname] = dict(value)
    return output


def _structured_restore_candidates(
    events: Optional[Iterable[Mapping[str, Any]]],
    target_support: Mapping[str, Mapping[str, Any]],
    original_target: str,
) -> tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    strong: Dict[str, Dict[str, Any]] = {}
    medium: Dict[str, Dict[str, Any]] = {}
    for event in events or []:
        if not isinstance(event, Mapping):
            continue
        hostname = str(event.get("host") or "").strip()
        if hostname == original_target or hostname not in target_support:
            continue
        confidence = _as_int(event.get("confidence_cap")) or 0
        if confidence < 50:
            continue
        compromise = str(
            event.get("local_compromise_level") or "unknown"
        ).strip().lower()
        stage = str(event.get("suggested_stage") or "unknown").strip().lower()
        age = max(0, _as_int(event.get("age_steps")) or 0)
        if compromise in {"user", "admin"}:
            level = "strong"
            reason = "direct_local_compromise_evidence"
            destination = strong
        elif stage in REMOVE_RETARGET_MEDIUM_STAGES:
            level = "medium"
            reason = "structured_local_stage_evidence"
            destination = medium
        else:
            continue
        candidate = _candidate_payload(
            hostname,
            target_support[hostname],
            evidence_level=level,
            evidence_reason=reason,
            source="structured_local_events",
            age=age,
            evidence_details=[
                {
                    "event_type": event.get("event_type"),
                    "source_field": event.get("source_field"),
                    "suggested_stage": stage,
                    "confidence": confidence,
                    "local_compromise_level": compromise,
                    "age": age,
                }
            ],
        )
        _merge_candidate(destination, candidate)
    return strong, medium


def _graph_restore_candidates(
    graph_trace: Optional[Mapping[str, Any]],
    target_support: Mapping[str, Mapping[str, Any]],
    original_target: str,
) -> Dict[str, Dict[str, Any]]:
    if not isinstance(graph_trace, Mapping) or graph_trace.get("available") is not True:
        return {}
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for signal in graph_trace.get("signals") or []:
        if not isinstance(signal, Mapping):
            continue
        hostname = str(signal.get("target") or "").strip()
        age = max(0, _as_int(signal.get("age")) or 0)
        if (
            hostname == original_target
            or hostname not in target_support
            or signal.get("provenance") != "trusted_local"
            or signal.get("signal_type") not in MEDIUM_SIGNAL_TYPES
            or bool(signal.get("topology_only"))
            or age > 10
            or int(signal.get("local_signal_count") or 0) <= 0
            or int(signal.get("remote_signal_count") or 0) > 0
        ):
            continue
        grouped.setdefault(hostname, []).append(signal)

    output: Dict[str, Dict[str, Any]] = {}
    for hostname, signals in grouped.items():
        age = min(max(0, _as_int(item.get("age")) or 0) for item in signals)
        output[hostname] = _candidate_payload(
            hostname,
            target_support[hostname],
            evidence_level="medium",
            evidence_reason="trusted_local_exact_target_graph_signal",
            source="trusted_policy_graph",
            age=age,
            evidence_details=[
                {
                    "signal_type": item.get("signal_type"),
                    "provenance": item.get("provenance"),
                    "age": max(0, _as_int(item.get("age")) or 0),
                    "local_signal_count": int(item.get("local_signal_count") or 0),
                }
                for item in signals
            ],
        )
    return output


def _candidate_payload(
    hostname: str,
    target_support: Mapping[str, Any],
    *,
    evidence_level: str,
    evidence_reason: str,
    source: str,
    age: int,
    evidence_details: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "hostname": hostname,
        "evidence_level": evidence_level,
        "evidence_reason": evidence_reason,
        "source": source,
        "age": int(age),
        "target_given_restore_prob": target_support.get(
            "target_given_restore_prob"
        ),
        "relative_restore_target_prob": target_support.get(
            "relative_restore_target_prob"
        ),
        "restore_target_rank": target_support.get("restore_target_rank"),
        "evidence_details": evidence_details,
    }


def _merge_candidate(
    output: Dict[str, Dict[str, Any]],
    candidate: Mapping[str, Any],
) -> None:
    hostname = str(candidate.get("hostname") or "")
    previous = output.get(hostname)
    if previous is None:
        output[hostname] = dict(candidate)
        return
    preferred = (
        dict(candidate)
        if _candidate_sort_key(candidate) < _candidate_sort_key(previous)
        else dict(previous)
    )
    preferred["evidence_details"] = [
        *list(previous.get("evidence_details") or []),
        *list(candidate.get("evidence_details") or []),
    ]
    output[hostname] = preferred


def _merge_shadow_candidates(
    structured: Mapping[str, Mapping[str, Any]],
    graph: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}
    for candidate in structured.values():
        _merge_candidate(output, candidate)
    for candidate in graph.values():
        _merge_candidate(output, candidate)
    return sorted(output.values(), key=_candidate_sort_key)


def _candidate_sort_key(candidate: Mapping[str, Any]) -> tuple:
    direct_rank = 0 if str(candidate.get("source") or "").startswith(
        "structured_local_events"
    ) else 1
    probability = _number(candidate.get("target_given_restore_prob")) or 0.0
    return (
        direct_rank,
        max(0, _as_int(candidate.get("age")) or 0),
        -probability,
        str(candidate.get("hostname") or ""),
    )


def _restore_target(action: Any) -> Optional[str]:
    text = action_to_str(action)
    prefix = "Restore host:"
    if not text.startswith(prefix):
        return None
    target = text[len(prefix):].strip()
    return target or None


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _positive_int(value: Any) -> Optional[int]:
    number = _as_int(value)
    return number if number is not None and number > 0 else None


def _as_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
