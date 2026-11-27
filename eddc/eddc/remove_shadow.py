"""Read-only policy-graph tracking and Remove Shadow diagnostics."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .common import action_to_str
from .observation import decode_commvectors_for_agent, obs_to_dict
from .policy_metadata import (
    POLICY_METADATA_INSTRUMENTATION,
    POLICY_METADATA_SOURCE,
)


SHADOW_RULES = (
    "rank_rule",
    "relative_rule",
    "conditional_rule",
    "combined_rule",
)
MEDIUM_SIGNAL_TYPES = {
    "suspicious_process",
    "suspicious_file",
    "suspicious_connection",
    "compromised",
}
REMOVE_RETARGET_MEDIUM_STAGES = {
    "exploitation",
    "installation",
    "command_and_control",
    "actions_on_objectives",
}
TRUSTED_EVIDENCE_BASIS = "trusted_evidence"
PPO_POLICY_SUPPORT_BASIS = "ppo_policy_support"


def snapshot_policy_graph(graph_wrapper: Any, agent_name: str) -> Dict[str, Any]:
    """Copy the current agent graph without mutating GraphWrapper or its graph."""
    try:
        graphs = getattr(graph_wrapper, "graphs")
        graph = graphs.get(agent_name) if isinstance(graphs, Mapping) else None
        if graph is None:
            raise ValueError("agent_graph_missing")
        nodes = getattr(graph, "nodes")
        nids = getattr(graph, "nids")
        names = getattr(nids, "inv_mapping")
        if not isinstance(nodes, Mapping) or not isinstance(names, Mapping):
            raise ValueError("graph_nodes_or_names_unavailable")

        transient_edges = _edge_pairs(getattr(graph, "transient_edges", None))
        permanent_edges = _edge_pairs(getattr(graph, "permenant_edges", None))
        subnet_edges = _edge_pairs(getattr(graph, "subnet_connectivity", None))
        suspicious_ids = _suspicious_node_ids(
            getattr(graph, "host_to_sussy", None)
        )
        adjacency = _adjacency(transient_edges)
        signals: List[Dict[str, Any]] = []
        for raw_node_id, node in nodes.items():
            try:
                node_id = int(raw_node_id)
            except (TypeError, ValueError):
                continue
            node_name = str(names.get(node_id) or "")
            node_type = type(node).__name__
            target = _node_target(node_name, node_id, names, adjacency)
            features = _node_features(node)
            topology_only = False
            if node_type == "FileNode":
                signal_type = "suspicious_file"
            elif node_type == "ConnectionNode":
                is_default = _truthy_feature(features.get("is_default"))
                is_decoy = _truthy_feature(features.get("is_decoy"))
                topology_only = is_default or is_decoy
                if topology_only:
                    signal_type = "topology"
                elif node_id in suspicious_ids:
                    signal_type = "suspicious_process"
                else:
                    signal_type = "suspicious_connection"
            else:
                signal_type = "topology"
                topology_only = True

            fingerprint_payload = {
                "node_type": node_type,
                "node_name": node_name,
                "target": target,
                "features": features,
                "transient_neighbors": sorted(adjacency.get(node_id, set())),
            }
            signals.append(
                {
                    "signal_id": f"node:{node_id}",
                    "target": target,
                    "signal_type": signal_type,
                    "node_type": node_type,
                    "node_name": node_name,
                    "features": features,
                    "topology_only": bool(topology_only),
                    "fingerprint": _stable_json(fingerprint_payload),
                }
            )

        topology_fingerprint = _stable_json(
            {
                "permanent_edges": permanent_edges,
                "subnet_edges": subnet_edges,
            }
        )
        signals.append(
            {
                "signal_id": "graph:topology",
                "target": None,
                "signal_type": "topology",
                "node_type": "GraphTopology",
                "node_name": "graph_topology",
                "features": {},
                "topology_only": True,
                "fingerprint": topology_fingerprint,
            }
        )
        return {
            "available": True,
            "unavailable_reason": None,
            "agent": str(agent_name),
            "signals": signals,
        }
    except Exception as exc:
        return {
            "available": False,
            "unavailable_reason": (
                f"policy_graph_snapshot_error: {type(exc).__name__}: {exc}"
            ),
            "agent": str(agent_name),
            "signals": [],
        }


class PolicyGraphTracker:
    """Track graph changes while requiring same-tick raw-observation provenance."""

    def __init__(self) -> None:
        self.reset_episode()

    def reset_episode(self) -> None:
        self._states: Dict[str, Dict[str, Any]] = {}

    def update(
        self,
        agent_name: str,
        step_idx: int,
        raw_observation: Any,
        graph_snapshot: Mapping[str, Any],
    ) -> Dict[str, Any]:
        agent = str(agent_name)
        step = int(step_idx)
        state = self._states.setdefault(
            agent,
            {
                "initialized": False,
                "previous": {},
                "records": {},
                "available": False,
                "unavailable_reason": "policy_graph_not_observed",
                "last_step": None,
                "event_baseline_emitted": False,
                "event_state_id": None,
                "event_signals": {},
                "event_observed": False,
                "pending_event": None,
            },
        )
        if state.get("last_step") == step:
            return self.tick_trace(agent, step)
        state["pending_event"] = None

        available = bool(
            isinstance(graph_snapshot, Mapping)
            and graph_snapshot.get("available") is True
        )
        state["available"] = available
        state["unavailable_reason"] = (
            None
            if available
            else str(
                (graph_snapshot or {}).get("unavailable_reason")
                or "policy_graph_snapshot_unavailable"
            )
        )
        state["last_step"] = step
        if not available:
            self._capture_persistence_event(state, agent, step)
            return self.tick_trace(agent, step)

        obs = obs_to_dict(raw_observation)
        current: Dict[str, str] = {}
        baseline = not bool(state["initialized"])
        for raw_signal in graph_snapshot.get("signals") or []:
            if not isinstance(raw_signal, Mapping):
                continue
            signal = dict(raw_signal)
            signal_id = str(signal.get("signal_id") or "")
            fingerprint = str(signal.get("fingerprint") or "")
            if not signal_id:
                continue
            current[signal_id] = fingerprint
            changed = state["previous"].get(signal_id) != fingerprint
            if baseline or changed:
                provenance = _signal_provenance(
                    signal,
                    obs,
                    baseline=baseline,
                )
                self._record_signal(
                    state,
                    signal,
                    step,
                    provenance=provenance,
                    remote=False,
                )

        for remote_signal in _remote_signals(agent, obs):
            self._record_signal(
                state,
                remote_signal,
                step,
                provenance="remote",
                remote=True,
            )

        state["previous"] = current
        state["initialized"] = True
        self._capture_persistence_event(state, agent, step)
        return self.tick_trace(agent, step)

    def _capture_persistence_event(
        self,
        state: Dict[str, Any],
        agent: str,
        step: int,
    ) -> None:
        persistent_state = _persistent_graph_state(
            available=bool(state.get("available")),
            unavailable_reason=state.get("unavailable_reason"),
            records=state.get("records", {}).values(),
        )
        graph_state_id = _graph_state_id(persistent_state)
        previous_state_id = state.get("event_state_id")
        previous_signals = state.get("event_signals") or {}
        current_signals = {
            str(item["signal_id"]): item
            for item in persistent_state["signals"]
        }
        first_observation = not bool(state.get("event_observed"))
        first_available = bool(
            persistent_state["available"]
            and not state.get("event_baseline_emitted")
        )

        if first_available:
            event = {
                "event_type": "baseline",
                "agent": agent,
                "step": step,
                "graph_state_id": graph_state_id,
                "available": True,
                "unavailable_reason": None,
                "signals": persistent_state["signals"],
            }
            state["event_baseline_emitted"] = True
        elif first_observation or graph_state_id != previous_state_id:
            changed_signals = [
                signal
                for signal_id, signal in current_signals.items()
                if previous_signals.get(signal_id) != signal
            ]
            event = {
                "event_type": "availability" if first_observation else "delta",
                "agent": agent,
                "step": step,
                "base_graph_state_id": previous_state_id,
                "graph_state_id": graph_state_id,
                "available": persistent_state["available"],
                "unavailable_reason": persistent_state["unavailable_reason"],
                "changed_signals": changed_signals,
            }
        else:
            event = None

        state["event_observed"] = True
        state["event_state_id"] = graph_state_id
        state["event_signals"] = current_signals
        state["pending_event"] = event

    def consume_persistence_event(
        self,
        agent_name: str,
    ) -> Optional[Dict[str, Any]]:
        """Return the current tick's persistence event at most once."""
        state = self._states.get(str(agent_name))
        if state is None:
            return None
        event = state.get("pending_event")
        state["pending_event"] = None
        return dict(event) if isinstance(event, Mapping) else None

    def graph_state_id(self, agent_name: str) -> Optional[str]:
        state = self._states.get(str(agent_name))
        if state is None:
            return None
        state_id = state.get("event_state_id")
        return str(state_id) if state_id else None

    def _record_signal(
        self,
        state: Dict[str, Any],
        signal: Mapping[str, Any],
        step: int,
        *,
        provenance: str,
        remote: bool,
    ) -> None:
        signal_id = str(signal.get("signal_id") or "")
        if not signal_id:
            return
        record = state["records"].get(signal_id)
        if record is None:
            record = {
                "signal_id": signal_id,
                "target": signal.get("target"),
                "signal_type": str(signal.get("signal_type") or "unknown"),
                "provenance": provenance,
                "first_seen": step,
                "last_seen": step,
                "local_signal_count": 0,
                "remote_signal_count": 0,
                "topology_only": bool(signal.get("topology_only")),
            }
            state["records"][signal_id] = record
        else:
            record.update(
                {
                    "target": signal.get("target"),
                    "signal_type": str(
                        signal.get("signal_type") or record.get("signal_type")
                    ),
                    "provenance": provenance,
                    "last_seen": step,
                    "topology_only": bool(signal.get("topology_only")),
                }
            )
        if remote:
            record["remote_signal_count"] += 1
        elif provenance == "trusted_local":
            record["local_signal_count"] += 1

    def tick_trace(self, agent_name: str, step_idx: int) -> Dict[str, Any]:
        agent = str(agent_name)
        step = int(step_idx)
        state = self._states.get(agent)
        if state is None:
            return {
                "available": False,
                "unavailable_reason": "policy_graph_not_observed",
                "agent": agent,
                "step": step,
                "local_signal_count": 0,
                "remote_signal_count": 0,
                "max_age": None,
                "topology_only": None,
                "signals": [],
            }
        signals = []
        for record in state["records"].values():
            item = dict(record)
            item["age"] = max(0, step - int(item["last_seen"]))
            signals.append(item)
        signals.sort(
            key=lambda item: (
                str(item.get("target") or ""),
                str(item.get("signal_type") or ""),
                str(item.get("signal_id") or ""),
            )
        )
        ages = [int(item["age"]) for item in signals]
        return {
            "available": bool(state.get("available")),
            "unavailable_reason": state.get("unavailable_reason"),
            "agent": agent,
            "step": step,
            "local_signal_count": sum(
                int(item.get("local_signal_count") or 0) for item in signals
            ),
            "remote_signal_count": sum(
                int(item.get("remote_signal_count") or 0) for item in signals
            ),
            "max_age": max(ages) if ages else None,
            "topology_only": (
                bool(signals)
                and all(bool(item.get("topology_only")) for item in signals)
            ),
            "signals": signals,
        }

    def evidence_for_target(
        self,
        agent_name: str,
        step_idx: int,
        target: Optional[str],
    ) -> Dict[str, Any]:
        trace = self.tick_trace(agent_name, step_idx)
        if not trace["available"]:
            return {
                "available": False,
                "unavailable_reason": trace.get("unavailable_reason"),
                "target": target,
                "evidence_level": "unknown",
                "reason": "policy_graph_unavailable",
                "local_signal_count": 0,
                "remote_signal_count": trace["remote_signal_count"],
                "max_age": None,
                "topology_only": None,
                "signals": [],
            }
        if not target:
            return {
                "available": True,
                "unavailable_reason": None,
                "target": None,
                "evidence_level": "insufficient",
                "reason": "remove_target_missing",
                "local_signal_count": 0,
                "remote_signal_count": trace["remote_signal_count"],
                "max_age": None,
                "topology_only": None,
                "signals": [],
            }

        exact = [
            item
            for item in trace["signals"]
            if _same_target(item.get("target"), target)
        ]
        qualifying = [
            item
            for item in exact
            if item.get("provenance") == "trusted_local"
            and item.get("signal_type") in MEDIUM_SIGNAL_TYPES
            and int(item.get("age") or 0) <= 10
            and not bool(item.get("topology_only"))
        ]
        non_topology = [item for item in exact if not item.get("topology_only")]
        remote_visible = trace["remote_signal_count"] > 0
        if qualifying:
            level, reason = "medium", "trusted_local_exact_target_signal"
        elif any(item.get("provenance") == "unknown" for item in non_topology):
            level, reason = "insufficient", "unknown_provenance"
        elif any(
            item.get("provenance") == "trusted_local"
            and item.get("signal_type") in MEDIUM_SIGNAL_TYPES
            and int(item.get("age") or 0) > 10
            for item in exact
        ):
            level, reason = "insufficient", "graph_signal_age_exceeds_10"
        elif non_topology and all(
            item.get("signal_type") == "scanned" for item in non_topology
        ):
            level, reason = "insufficient", "scanned_only"
        elif any(
            not item.get("topology_only")
            and item.get("provenance") != "remote"
            and not _same_target(item.get("target"), target)
            for item in trace["signals"]
        ):
            level, reason = "insufficient", "graph_target_mismatch"
        elif remote_visible and not non_topology:
            level, reason = "insufficient", "remote_only"
        elif exact and all(bool(item.get("topology_only")) for item in exact):
            level, reason = "insufficient", "topology_only"
        else:
            level, reason = "insufficient", "no_exact_target_graph_signal"

        age_scope = non_topology or exact
        ages = [int(item.get("age") or 0) for item in age_scope]
        return {
            "available": True,
            "unavailable_reason": None,
            "target": target,
            "evidence_level": level,
            "reason": reason,
            "local_signal_count": sum(
                int(item.get("local_signal_count") or 0) for item in exact
            ),
            "remote_signal_count": trace["remote_signal_count"],
            "max_age": max(ages) if ages else None,
            "topology_only": (
                bool(exact)
                and all(bool(item.get("topology_only")) for item in exact)
            ),
            "signals": exact,
        }


def build_graph_remove_shadow(
    *,
    action: Any,
    policy_metadata: Optional[Mapping[str, Any]],
    tracker: PolicyGraphTracker,
    agent_name: str,
    step_idx: int,
) -> Dict[str, Any]:
    metadata = dict(policy_metadata or {})
    action_target = _remove_target(action)
    if action_target is None:
        return {
            "status": "not_applicable",
            "target": None,
            "probability": _probability_payload(metadata, "not_applicable"),
            "graph_evidence": _not_applicable_graph_evidence(),
            "rules": {
                name: _rule_result("not_applicable", None, None, "not_remove")
                for name in SHADOW_RULES
            },
        }

    probability_status = str(
        metadata.get("remove_probability_status") or "unavailable"
    )
    target = str(metadata.get("remove_target") or action_target)
    probability = _probability_payload(metadata, probability_status)
    graph_evidence = tracker.evidence_for_target(agent_name, step_idx, target)
    valid_count = _positive_int(probability.get("valid_remove_action_count"))
    conditional_threshold = (
        max(0.05, 1.0 / valid_count) if valid_count is not None else None
    )
    rank = _positive_int(probability.get("remove_target_rank"))
    relative = _number(probability.get("relative_remove_target_prob"))
    conditional = _number(probability.get("target_given_remove_prob"))
    conditions = {
        "rank_rule": None if rank is None else rank <= 3,
        "relative_rule": None if relative is None else relative >= 0.50,
        "conditional_rule": (
            None
            if conditional is None or conditional_threshold is None
            else conditional >= conditional_threshold
        ),
    }
    conditions["combined_rule"] = (
        None
        if any(conditions[name] is None for name in SHADOW_RULES[:3])
        else all(bool(conditions[name]) for name in SHADOW_RULES[:3])
    )

    graph_available = graph_evidence.get("available") is True
    probability_available = probability_status == "available"
    rules: Dict[str, Dict[str, Any]] = {}
    for name in SHADOW_RULES:
        condition = conditions[name]
        if not graph_available or not probability_available or condition is None:
            rules[name] = _rule_result(
                "unknown",
                condition,
                None,
                "graph_or_probability_unavailable",
            )
        elif graph_evidence.get("evidence_level") != "medium":
            rules[name] = _rule_result(
                "not_approve",
                condition,
                False,
                "graph_evidence_not_medium",
            )
        elif condition:
            rules[name] = _rule_result(
                "approve", condition, True, "shadow_conditions_met"
            )
        else:
            rules[name] = _rule_result(
                "not_approve", condition, False, "probability_rule_not_met"
            )

    return {
        "status": "available" if graph_available and probability_available else "unknown",
        "target": target,
        "probability": probability,
        "graph_evidence": graph_evidence,
        "conditional_threshold": conditional_threshold,
        "rules": rules,
    }


def build_remove_retarget_context(
    *,
    action: Any,
    remove_evidence_gate: Optional[Mapping[str, Any]],
    policy_metadata: Optional[Mapping[str, Any]],
    structured_local_events: Optional[Iterable[Mapping[str, Any]]],
    graph_trace: Optional[Mapping[str, Any]],
    precomputed_candidates: Optional[Iterable[Mapping[str, Any]]] = None,
    precomputed_policy_candidates: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a deterministic candidate set for preserving a PPO Remove intent."""
    metadata = dict(policy_metadata or {})
    gate = dict(remove_evidence_gate or {})
    target = _remove_target(action)
    context: Dict[str, Any] = {
        "mode": "normal_generation",
        "remove_type_prob": metadata.get("remove_type_prob"),
        "top1_host_action_type_prob": metadata.get(
            "top1_host_action_type_prob"
        ),
        "remove_type_relative_prob": metadata.get("remove_type_relative_prob"),
        "remove_type_rank": metadata.get("remove_type_rank"),
        "remove_type_support_available": False,
        "remove_type_support_passed": False,
        "remove_retarget_eligible": False,
        "remove_retarget_candidates": [],
        "remove_retarget_selected_target": None,
        "remove_retarget_basis": None,
        "policy_supported_candidate_count": 0,
        "remove_retarget_selected_basis": None,
        "policy_target_support_passed": None,
        "remove_retarget_reason": "not_original_remove",
        "original_target": target,
        "original_target_evidence_reason": gate.get("reason"),
    }
    if target is None:
        return context
    if str(metadata.get("remove_target") or "") != target:
        context["remove_retarget_reason"] = "policy_remove_target_mismatch"
        return context

    type_support_available = _remove_type_support_available(metadata)
    type_rank = _positive_int(metadata.get("remove_type_rank"))
    type_relative = _number(metadata.get("remove_type_relative_prob"))
    type_support_passed = bool(
        type_support_available
        and type_rank is not None
        and type_rank <= 2
        and type_relative is not None
        and type_relative >= 0.70
    )
    context["remove_type_support_available"] = type_support_available
    context["remove_type_support_passed"] = type_support_passed

    if gate.get("evidence_level") != "insufficient" or gate.get("decision") != "revise":
        context["remove_retarget_reason"] = "original_remove_gate_not_insufficient_revise"
        return context
    if not type_support_available:
        context["remove_retarget_reason"] = "remove_type_support_unavailable"
        return context
    if not type_support_passed:
        context["remove_retarget_reason"] = "remove_type_support_below_threshold"
        return context

    candidates = (
        [dict(item) for item in precomputed_candidates if isinstance(item, Mapping)]
        if precomputed_candidates is not None
        else build_remove_retarget_candidate_pool(
            action=action,
            policy_metadata=metadata,
            structured_local_events=structured_local_events,
            graph_trace=graph_trace,
        )
    )
    if candidates:
        context.update(
            mode="remove_retarget",
            remove_retarget_basis=TRUSTED_EVIDENCE_BASIS,
            remove_retarget_candidates=candidates,
            remove_retarget_eligible=True,
            remove_retarget_reason="eligible_trusted_candidate_available",
        )
        return context

    policy_candidates = (
        [
            dict(item)
            for item in precomputed_policy_candidates
            if isinstance(item, Mapping)
        ]
        if precomputed_policy_candidates is not None
        else build_remove_policy_supported_candidate_pool(
            action=action,
            policy_metadata=metadata,
        )
    )
    context["policy_supported_candidate_count"] = len(policy_candidates)
    if not policy_candidates:
        context["remove_retarget_reason"] = "no_trusted_remove_candidate"
        return context

    context.update(
        mode="remove_policy_retarget",
        remove_retarget_basis=PPO_POLICY_SUPPORT_BASIS,
        remove_retarget_candidates=policy_candidates,
        remove_retarget_eligible=True,
        policy_target_support_passed=False,
        remove_retarget_reason="eligible_policy_supported_low_evidence_candidate",
    )
    return context


def build_remove_retarget_candidate_pool(
    *,
    action: Any,
    policy_metadata: Optional[Mapping[str, Any]],
    structured_local_events: Optional[Iterable[Mapping[str, Any]]],
    graph_trace: Optional[Mapping[str, Any]],
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Precompute the trusted Remove candidates sent to the existing impact call."""
    metadata = dict(policy_metadata or {})
    target = _remove_target(action)
    if (
        target is None
        or str(metadata.get("remove_target") or "") != target
        or not _remove_type_support_available(metadata)
    ):
        return []
    rank = _positive_int(metadata.get("remove_type_rank"))
    relative = _number(metadata.get("remove_type_relative_prob"))
    if rank is None or rank > 2 or relative is None or relative < 0.70:
        return []
    target_support = _remove_target_support_by_host(metadata)
    direct = _structured_remove_candidates(structured_local_events, target_support)
    graph = _graph_remove_candidates(graph_trace, target_support)
    candidates = _merge_remove_candidates(direct, graph)
    return candidates[:max(0, int(limit))]


def build_remove_policy_supported_candidate_pool(
    *,
    action: Any,
    policy_metadata: Optional[Mapping[str, Any]],
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Build the isolated low-evidence fallback from the same PPO forward."""
    metadata = dict(policy_metadata or {})
    target = _remove_target(action)
    if (
        target is None
        or str(metadata.get("remove_target") or "") != target
        or not _remove_type_support_available(metadata)
    ):
        return []
    type_rank = _positive_int(metadata.get("remove_type_rank"))
    type_relative = _number(metadata.get("remove_type_relative_prob"))
    if (
        type_rank is None
        or type_rank > 2
        or type_relative is None
        or not math.isfinite(type_relative)
        or type_relative > 1.0
        or type_relative < 0.70
    ):
        return []

    candidates: List[Dict[str, Any]] = []
    for hostname, support in _remove_target_support_by_host(metadata).items():
        rank = _positive_int(support.get("remove_target_rank"))
        relative = _number(support.get("relative_remove_target_prob"))
        conditional = _number(support.get("target_given_remove_prob"))
        if (
            rank is None
            or rank > 5
            or relative is None
            or not math.isfinite(relative)
            or relative > 1.0
            or relative < 0.60
            or conditional is None
            or not math.isfinite(conditional)
            or conditional > 1.0
            or conditional <= 0.0
        ):
            continue
        candidates.append(
            {
                "hostname": hostname,
                "candidate_basis": PPO_POLICY_SUPPORT_BASIS,
                "evidence_level": "low",
                "evidence_reason": "policy_supported_low_evidence",
                "source": "ppo_remove_target_distribution",
                "age": None,
                "target_given_remove_prob": conditional,
                "relative_remove_target_prob": relative,
                "remove_target_rank": rank,
                "evidence_details": [],
            }
        )
    candidates.sort(
        key=lambda candidate: (
            int(candidate["remove_target_rank"]),
            -float(candidate["relative_remove_target_prob"]),
            -float(candidate["target_given_remove_prob"]),
            str(candidate["hostname"]),
        )
    )
    return candidates[:max(0, int(limit))]


def _remove_type_support_available(metadata: Mapping[str, Any]) -> bool:
    return bool(
        metadata.get("policy_metadata_available") is True
        and metadata.get("policy_metadata_source") == POLICY_METADATA_SOURCE
        and metadata.get("policy_metadata_instrumentation")
        == POLICY_METADATA_INSTRUMENTATION
        and metadata.get("remove_probability_status") == "available"
        and metadata.get("remove_type_support_available") is True
        and _number(metadata.get("top1_host_action_type_prob")) not in (None, 0.0)
    )


def _remove_target_support_by_host(
    metadata: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}
    values = metadata.get("remove_target_support")
    if not isinstance(values, list):
        return output
    for value in values:
        if not isinstance(value, Mapping):
            continue
        hostname = str(value.get("hostname") or "").strip()
        if hostname:
            output[hostname] = dict(value)
    return output


def _structured_remove_candidates(
    events: Optional[Iterable[Mapping[str, Any]]],
    target_support: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}
    for raw_event in events or []:
        if not isinstance(raw_event, Mapping):
            continue
        hostname = str(raw_event.get("host") or "").strip()
        if hostname not in target_support:
            continue
        confidence = _as_int(raw_event.get("confidence_cap")) or 0
        stage = str(raw_event.get("suggested_stage") or "unknown").strip().lower()
        compromise = str(
            raw_event.get("local_compromise_level") or "unknown"
        ).strip().lower()
        if confidence < 50:
            continue
        if compromise in {"user", "admin"}:
            level = "strong"
            reason = "direct_local_compromise_evidence"
        elif stage in REMOVE_RETARGET_MEDIUM_STAGES:
            level = "medium"
            reason = "structured_local_stage_evidence"
        else:
            continue
        age = max(0, _as_int(raw_event.get("age_steps")) or 0)
        candidate = _candidate_payload(
            hostname,
            target_support[hostname],
            evidence_level=level,
            evidence_reason=reason,
            source="structured_local_events",
            age=age,
            evidence_details=[
                {
                    "event_type": raw_event.get("event_type"),
                    "source_field": raw_event.get("source_field"),
                    "suggested_stage": stage,
                    "confidence": confidence,
                    "local_compromise_level": compromise,
                    "age": age,
                }
            ],
        )
        previous = output.get(hostname)
        if previous is None:
            output[hostname] = candidate
            continue
        preferred = (
            candidate
            if _candidate_sort_key(candidate) < _candidate_sort_key(previous)
            else previous
        )
        merged = dict(preferred)
        merged["evidence_details"] = [
            *list(previous.get("evidence_details") or []),
            *list(candidate.get("evidence_details") or []),
        ]
        output[hostname] = merged
    return output


def _graph_remove_candidates(
    graph_trace: Optional[Mapping[str, Any]],
    target_support: Mapping[str, Mapping[str, Any]],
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
            hostname not in target_support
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
        "candidate_basis": TRUSTED_EVIDENCE_BASIS,
        "evidence_level": evidence_level,
        "evidence_reason": evidence_reason,
        "source": source,
        "age": int(age),
        "target_given_remove_prob": target_support.get("target_given_remove_prob"),
        "relative_remove_target_prob": target_support.get(
            "relative_remove_target_prob"
        ),
        "remove_target_rank": target_support.get("remove_target_rank"),
        "evidence_details": evidence_details,
    }


def _merge_remove_candidates(
    direct: Mapping[str, Mapping[str, Any]],
    graph: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for hostname in set(direct) | set(graph):
        direct_item = direct.get(hostname)
        graph_item = graph.get(hostname)
        if direct_item is not None:
            merged = dict(direct_item)
            if graph_item is not None:
                merged["source"] = "structured_local_events+trusted_policy_graph"
                merged["age"] = min(int(merged["age"]), int(graph_item["age"]))
                merged["evidence_details"] = [
                    *list(merged.get("evidence_details") or []),
                    *list(graph_item.get("evidence_details") or []),
                ]
        else:
            merged = dict(graph_item or {})
        output.append(merged)
    output.sort(key=_candidate_sort_key)
    return output


def _candidate_sort_key(candidate: Mapping[str, Any]) -> tuple:
    evidence_rank = {"strong": 0, "medium": 1}.get(
        str(candidate.get("evidence_level") or ""), 2
    )
    source_rank = 0 if str(candidate.get("source") or "").startswith(
        "structured_local_events"
    ) else 1
    probability = _number(candidate.get("target_given_remove_prob")) or 0.0
    return (
        evidence_rank,
        source_rank,
        max(0, _as_int(candidate.get("age")) or 0),
        -probability,
        str(candidate.get("hostname") or ""),
    )


def summarize_shadow_records(records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    evidence_distribution: Counter[str] = Counter()
    probability_distribution: Counter[str] = Counter()
    rule_counts = {
        name: Counter({"approve": 0, "not_approve": 0, "unknown": 0})
        for name in SHADOW_RULES
    }
    total_records = 0
    remove_records = 0
    not_applicable_records = 0
    legacy_unavailable_records = 0
    for record in records:
        if not isinstance(record, Mapping):
            continue
        total_records += 1
        shadow = record.get("graph_remove_shadow")
        if not isinstance(shadow, Mapping):
            security_report = record.get("security_report")
            if isinstance(security_report, Mapping):
                shadow = security_report.get("graph_remove_shadow")
        if not isinstance(shadow, Mapping):
            action = _record_action(record)
            if _remove_target(action) is None:
                not_applicable_records += 1
                continue
            remove_records += 1
            legacy_unavailable_records += 1
            evidence_distribution["unknown"] += 1
            probability_distribution["legacy_unavailable"] += 1
            for name in SHADOW_RULES:
                rule_counts[name]["unknown"] += 1
            continue

        if shadow.get("status") == "not_applicable":
            not_applicable_records += 1
            continue
        remove_records += 1
        graph_evidence = shadow.get("graph_evidence")
        if not isinstance(graph_evidence, Mapping):
            graph_evidence = {}
        probability = shadow.get("probability")
        if not isinstance(probability, Mapping):
            probability = {}
        evidence_distribution[
            str(graph_evidence.get("evidence_level") or "unknown")
        ] += 1
        probability_distribution[
            str(probability.get("status") or "unavailable")
        ] += 1
        rules = shadow.get("rules")
        if not isinstance(rules, Mapping):
            rules = {}
        for name in SHADOW_RULES:
            rule = rules.get(name)
            status = (
                str(rule.get("status") or "unknown")
                if isinstance(rule, Mapping)
                else "unknown"
            )
            if status not in {"approve", "not_approve", "unknown"}:
                status = "unknown"
            rule_counts[name][status] += 1

    rule_summary = {}
    for name, counts in rule_counts.items():
        known = counts["approve"] + counts["not_approve"]
        rule_summary[name] = {
            "approve_count": counts["approve"],
            "not_approve_count": counts["not_approve"],
            "unknown_count": counts["unknown"],
            "known_count": known,
            "approval_rate": (
                round(counts["approve"] / known, 4) if known else None
            ),
        }
    return {
        "total_records": total_records,
        "remove_records": remove_records,
        "not_applicable_records": not_applicable_records,
        "legacy_unavailable_records": legacy_unavailable_records,
        "graph_evidence_distribution": dict(evidence_distribution),
        "probability_status_distribution": dict(probability_distribution),
        "rules": rule_summary,
    }


def _signal_provenance(
    signal: Mapping[str, Any],
    observation: Mapping[str, Any],
    *,
    baseline: bool,
) -> str:
    if signal.get("topology_only"):
        return "topology"
    if baseline:
        return "unknown"
    target = signal.get("target")
    host_info = _host_info(observation, target)
    if host_info is None:
        return "unknown"
    signal_type = str(signal.get("signal_type") or "")
    if signal_type == "suspicious_file":
        return (
            "trusted_local"
            if _raw_file_matches(
                signal.get("node_name"),
                host_info.get("Files"),
            )
            else "unknown"
        )
    if signal_type in {"suspicious_process", "suspicious_connection"}:
        source_port = _node_port(signal.get("node_name"))
        for process in _mapping_items(host_info.get("Processes")):
            connections = _mapping_items(process.get("Connections"))
            if not connections:
                continue
            if source_port is None or any(
                source_port in {
                    _as_int(connection.get("local_port")),
                    _as_int(connection.get("remote_port")),
                }
                for connection in connections
            ):
                return "trusted_local"
        return "unknown"
    if signal_type == "compromised":
        return "trusted_local" if _has_mapping_items(host_info.get("Sessions")) else "unknown"
    if signal_type == "scanned":
        return "trusted_local"
    return "unknown"


def _remote_signals(agent_name: str, observation: Mapping[str, Any]) -> List[Dict[str, Any]]:
    signals = []
    for index, item in enumerate(
        decode_commvectors_for_agent(agent_name, observation.get("message", []))
    ):
        compromise = str(item.get("compromise_level") or "none")
        signal_type = (
            "remote_compromised"
            if compromise in {"netscan_remote_exploit", "user", "admin"}
            else "remote_message"
        )
        signals.append(
            {
                "signal_id": f"remote:{item.get('sender_agent', index)}:{signal_type}",
                "target": None,
                "signal_type": signal_type,
                "topology_only": False,
            }
        )
    return signals


def _probability_payload(metadata: Mapping[str, Any], status: str) -> Dict[str, Any]:
    return {
        "status": status,
        "unavailable_reason": metadata.get(
            "remove_probability_unavailable_reason"
        ),
        "remove_target": metadata.get("remove_target"),
        "remove_type_prob": metadata.get("remove_type_prob"),
        "top1_host_action_type_prob": metadata.get(
            "top1_host_action_type_prob"
        ),
        "remove_type_relative_prob": metadata.get("remove_type_relative_prob"),
        "remove_type_rank": metadata.get("remove_type_rank"),
        "remove_type_support_available": metadata.get(
            "remove_type_support_available"
        ),
        "remove_type_support_passed": metadata.get(
            "remove_type_support_passed"
        ),
        "target_given_remove_prob": metadata.get("target_given_remove_prob"),
        "relative_remove_target_prob": metadata.get(
            "relative_remove_target_prob"
        ),
        "remove_target_rank": metadata.get("remove_target_rank"),
        "valid_remove_action_count": metadata.get("valid_remove_action_count"),
    }


def _not_applicable_graph_evidence() -> Dict[str, Any]:
    return {
        "available": True,
        "unavailable_reason": None,
        "target": None,
        "evidence_level": "not_applicable",
        "reason": "not_remove",
        "local_signal_count": 0,
        "remote_signal_count": 0,
        "max_age": None,
        "topology_only": None,
        "signals": [],
    }


def _rule_result(
    status: str,
    condition_met: Optional[bool],
    would_approve: Optional[bool],
    reason: str,
) -> Dict[str, Any]:
    return {
        "status": status,
        "condition_met": condition_met,
        "would_approve": would_approve,
        "reason": reason,
    }


def _record_action(record: Mapping[str, Any]) -> Any:
    for field in ("proposed_action_text", "original_action", "proposed_action"):
        value = record.get(field)
        if value not in (None, ""):
            return value
    return None


def _remove_target(action: Any) -> Optional[str]:
    text = action_to_str(action)
    prefix = "Remove host:"
    if not text.startswith(prefix):
        return None
    target = text[len(prefix):].strip()
    return target or None


def _node_target(
    node_name: str,
    node_id: int,
    names: Mapping[Any, Any],
    adjacency: Mapping[int, set],
) -> Optional[str]:
    if ":" in node_name:
        prefix = node_name.split(":", 1)[0]
        if prefix:
            return prefix
    if "_host_" in node_name and ":" not in node_name:
        return node_name
    for neighbor in sorted(adjacency.get(node_id, set())):
        candidate = str(names.get(neighbor) or "")
        if "_host_" in candidate and ":" not in candidate:
            return candidate
    return None


def _node_features(node: Any) -> Dict[str, Any]:
    features = getattr(node, "feats", None)
    if not isinstance(features, Mapping):
        return {}
    return {str(key): _json_scalar(value) for key, value in features.items()}


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_scalar(item) for item in value]
    return str(value)


def _edge_pairs(value: Any) -> List[List[int]]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return []
    left, right = value
    try:
        return [
            [int(source), int(target)]
            for source, target in zip(list(left), list(right))
        ]
    except Exception:
        return []


def _adjacency(edges: Iterable[Iterable[int]]) -> Dict[int, set]:
    output: Dict[int, set] = {}
    for source, target in edges:
        output.setdefault(int(source), set()).add(int(target))
        output.setdefault(int(target), set()).add(int(source))
    return output


def _suspicious_node_ids(value: Any) -> set:
    if not isinstance(value, Mapping):
        return set()
    output = set()
    for items in value.values():
        try:
            output.update(int(item) for item in items)
        except Exception:
            continue
    return output


def _host_info(
    observation: Mapping[str, Any], target: Any
) -> Optional[Mapping[str, Any]]:
    target_text = str(target or "")
    direct = observation.get(target_text)
    if isinstance(direct, Mapping):
        return direct
    for key, value in observation.items():
        if not isinstance(value, Mapping):
            continue
        system_info = value.get("System info")
        if isinstance(system_info, Mapping):
            hostname = system_info.get("Hostname") or system_info.get("hostname")
            if str(hostname or "") == target_text:
                return value
        if str(key) == target_text:
            return value
    return None


def _mapping_items(value: Any) -> List[Mapping[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _has_mapping_items(value: Any) -> bool:
    return bool(_mapping_items(value))


def _raw_file_matches(node_name: Any, value: Any) -> bool:
    text = str(node_name or "")
    suffix = text.split(":", 1)[1] if ":" in text else ""
    normalized_suffix = suffix.replace("/", "\\").casefold()
    for item in _mapping_items(value):
        path = str(item.get("Path") or item.get("path") or "")
        filename = str(
            item.get("File Name")
            or item.get("file_name")
            or item.get("name")
            or ""
        )
        if not filename:
            continue
        candidate = f"{path}\\{filename}".replace("/", "\\").casefold()
        if normalized_suffix == candidate or normalized_suffix.endswith(
            f"\\{filename.casefold()}"
        ):
            return True
    return False


def _node_port(value: Any) -> Optional[int]:
    text = str(value or "")
    if ":" not in text:
        return None
    return _as_int(text.rsplit(":", 1)[-1])


def _as_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _positive_int(value: Any) -> Optional[int]:
    parsed = _as_int(value)
    return parsed if parsed is not None and parsed > 0 else None


def _number(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed


def _truthy_feature(value: Any) -> bool:
    if isinstance(value, str):
        try:
            return float(value) > 0
        except ValueError:
            return value.strip().lower() in {"true", "yes"}
    return bool(value)


def _same_target(left: Any, right: Any) -> bool:
    return str(left or "").strip().casefold() == str(right or "").strip().casefold()


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)


_PERSISTENT_SIGNAL_FIELDS = (
    "signal_id",
    "target",
    "signal_type",
    "provenance",
    "first_seen",
    "last_seen",
    "local_signal_count",
    "remote_signal_count",
    "topology_only",
)


def _persistent_signal(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        field: record.get(field)
        for field in _PERSISTENT_SIGNAL_FIELDS
    }


def _persistent_graph_state(
    *,
    available: bool,
    unavailable_reason: Any,
    records: Iterable[Mapping[str, Any]],
) -> Dict[str, Any]:
    signals = [
        _persistent_signal(record)
        for record in records
        if isinstance(record, Mapping) and record.get("signal_id")
    ]
    signals.sort(key=lambda item: str(item.get("signal_id") or ""))
    return {
        "available": bool(available),
        "unavailable_reason": (
            None if available else str(unavailable_reason or "policy_graph_unavailable")
        ),
        "signals": signals,
    }


def _graph_state_id(state: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        state,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


def policy_graph_state_id(graph_trace: Mapping[str, Any]) -> str:
    """Hash persistent graph state while excluding tick-local age and step."""
    return _graph_state_id(
        _persistent_graph_state(
            available=graph_trace.get("available") is True,
            unavailable_reason=graph_trace.get("unavailable_reason"),
            records=graph_trace.get("signals") or [],
        )
    )
