from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional


KILL_CHAIN_STAGES = {
    "reconnaissance",
    "weaponization",
    "delivery",
    "exploitation",
    "installation",
    "command_and_control",
    "actions_on_objectives",
    "unknown",
}
KILL_CHAIN_STAGE_ALIASES = {
    "command and control": "command_and_control",
    "command-and-control": "command_and_control",
    "command&control": "command_and_control",
    "c2": "command_and_control",
    "actions on objectives": "actions_on_objectives",
    "actions-on-objectives": "actions_on_objectives",
    "impact": "actions_on_objectives",
}
LOCAL_COMPROMISE_LEVELS = {"none", "user", "admin", "unknown"}
UNKNOWN_REASONS = {
    "no_visible_evidence",
    "remote_signal_only",
    "ambiguous_local_evidence",
    "unsupported_observable_stage",
}
REMOTE_RISK_LEVELS = {"none", "low", "medium", "high"}
REMOTE_COMPROMISE_LEVELS = {"none", "netscan_remote_exploit", "user", "admin"}
_LOCAL_STAGE_PRIORITY = {
    "actions_on_objectives": 5,
    "command_and_control": 4,
    "installation": 3,
    "exploitation": 2,
    "reconnaissance": 1,
}
ALLOWED_ACTION_TYPES = {
    "Monitor",
    "Analyse",
    "Remove",
    "Restore",
    "DeployDecoy",
    "BlockTrafficZone",
    "AllowTrafficZone",
}
DISALLOWED_ACTION_TYPES = {
    "Isolate",
    "Quarantine",
    "Contain",
    "Disconnect",
    "Clean",
    "Reimage",
    "Reset",
    "Kill",
    "Patch",
    "Shutdown",
    "Block",
    "Unblock",
    "Terminate",
    "Reboot",
}
GENERATED_HOST_ACTIONS = {"Analyse", "Remove", "Restore", "DeployDecoy"}
GENERATED_SUBNET_ACTIONS = {"BlockTrafficZone", "AllowTrafficZone"}
GENERATED_ACTION_TYPE_ALIASES = {
    "Analyze": "Analyse",
    "Analayse": "Analyse",
}
GENERATED_STRATEGY_ACTION_FIELDS = (
    "action",
    "executable_action",
    "proposed_action",
    "strategy",
    "final_action",
    "command",
)
HOST_RE = re.compile(
    r"\b[a-zA-Z0-9]+(?:_[a-zA-Z0-9]+)*_subnet_(?:user|server)_host_\d+\b"
)
EVIDENCE_TEXT_FIELDS = (
    "evidence",
    "text",
    "message",
    "description",
    "raw",
    "raw_evidence",
    "raw evidence",
    "hostname",
    "host",
    "source_host",
    "destination_host",
)
RAW_EVIDENCE_FIELDS = (
    "raw_evidence",
    "raw evidence",
    "observable_evidence",
    "observable evidence",
)
ATTACK_EVIDENCE_RE = re.compile(
    r"(?:\bCRITICAL\b|\bALERT\b|compromise detected|admin-level compromise|"
    r"user-level compromise|connection to|connection observed|suspicious connection|"
    r"suspicious outbound|\bC2\b|command and control|commvector|\bIOC\b|"
    r"observed on host|Hostname\s*:)",
    flags=re.IGNORECASE,
)
GENERATED_CONNECTION_EVIDENCE_RE = re.compile(
    r"(?:repeated[-_\s]+connection|external[-_\s]+connection|c2[-_\s]+suspected|"
    r"suspicious[-_\s]+communication)",
    flags=re.IGNORECASE,
)
GENERATED_SUBNET_EVIDENCE_RE = re.compile(
    r"(?:subnet[-_\s]*level.*(?:c2|command[-_\s]+and[-_\s]+control)|"
    r"(?:c2|command[-_\s]+and[-_\s]+control).*subnet|lateral[-_\s]+movement|"
    r"suspicious[-_\s]+traffic)",
    flags=re.IGNORECASE,
)
GENERATED_RERANK_TEXT_FIELDS = (
    "evidence",
    "evidence_summary",
    "reason",
    "rationale",
    "selection_reason",
    "supporting_evidence",
    "active_attack_vectors",
    "predicted_next_attack_step",
    "uncertainty",
)
GENERATOR_TYPES = {"rl", "llm", "rule", "cti", "openc2", "unknown"}
POLICY_METADATA_DIAGNOSTIC_FIELDS = (
    "policy_metadata_available",
    "policy_metadata_source",
    "policy_metadata_instrumentation",
    "policy_metadata_unavailable_reason",
)
POLICY_METADATA_SUPPORT_FIELDS = (
    "selected_action_prob",
    "action_prob",
    "prob",
    "selected_action_log_prob",
    "policy_entropy",
    "entropy",
    "top_k_action_ids",
    "top_k_action_probs",
)
POLICY_METADATA_EXPECTED_SOURCE = "instrumented_get_action_same_forward"
POLICY_METADATA_EXPECTED_INSTRUMENTATION = "eddc_runtime_wrapper"


def first_present(*values: Any) -> Any:
    """Return the first usable value without treating numeric zero as missing."""
    for value in values:
        if value not in (None, ""):
            return value
    return None


def compute_top_k_rank(action_id: Any, top_k_action_ids: Any) -> Optional[int]:
    """Return the one-based rank of an action id in a policy top-k list."""
    if action_id in (None, "") or not isinstance(top_k_action_ids, (list, tuple)):
        return None
    target_id = str(action_id)
    for rank, candidate_id in enumerate(top_k_action_ids, start=1):
        if str(candidate_id) == target_id:
            return rank
    return None


def compute_rl_support_score(
    selected_action_prob: Any = None,
    top1_action_prob: Any = None,
    policy_entropy: Any = None,
    top_k_rank: Optional[int] = None,
    max_entropy_ref: float = 5.2,
) -> tuple[float, str, Dict[str, Any]]:
    """Compute policy support relative to the same-forward top-1 action."""
    probability = _finite_number(selected_action_prob)
    top1_probability = _finite_number(top1_action_prob)
    entropy = _finite_number(policy_entropy)
    max_entropy = _finite_number(max_entropy_ref)
    if max_entropy is None or max_entropy <= 0:
        max_entropy = 5.2
    rank: Optional[int]
    try:
        rank = int(top_k_rank) if top_k_rank not in (None, "") else None
    except (TypeError, ValueError):
        rank = None
    if rank is not None and rank <= 0:
        rank = None

    relative_probability: Optional[float] = None
    relative_probability_unavailable_reason: Optional[str] = None
    if probability is None:
        relative_probability_unavailable_reason = "selected_action_prob_missing"
    elif top1_probability is None:
        relative_probability_unavailable_reason = "top1_action_prob_missing"
    elif top1_probability <= 0:
        relative_probability_unavailable_reason = "top1_action_prob_not_positive"
    else:
        relative_probability = _clamp(probability / top1_probability, 0.0, 1.0)

    missing_probability = probability is None
    missing_top1_probability = top1_probability is None
    missing_relative_probability = relative_probability is None
    missing_entropy = entropy is None
    missing_rank = rank is None
    prob_score = 0.0 if missing_relative_probability else relative_probability
    if missing_entropy:
        normalized_entropy = None
        entropy_score = 0.5
    else:
        normalized_entropy = min(max(entropy, 0.0) / max_entropy, 1.0)
        entropy_score = 1.0 - normalized_entropy

    if rank == 1:
        rank_score = 1.0
    elif rank is not None and rank <= 3:
        rank_score = 0.7
    elif rank is not None and rank <= 10:
        rank_score = 0.5
    else:
        rank_score = 0.2

    diagnostics = {
        "prob_score": prob_score,
        "prob_score_basis": "selected_over_top1",
        "absolute_selected_action_prob": probability,
        "top1_action_prob": top1_probability,
        "relative_action_prob": relative_probability,
        "relative_probability_unavailable_reason": (
            relative_probability_unavailable_reason
        ),
        "entropy_score": entropy_score,
        "rank_score": rank_score,
        "normalized_entropy": normalized_entropy,
        "missing_selected_action_prob": missing_probability,
        "missing_top1_action_prob": missing_top1_probability,
        "missing_relative_action_prob": missing_relative_probability,
        "missing_policy_entropy": missing_entropy,
        "missing_top_k_rank": missing_rank,
        "max_entropy_ref": max_entropy,
    }
    if missing_relative_probability:
        return 0.0, "unknown", diagnostics

    support_score = 0.5 * prob_score + 0.3 * entropy_score + 0.2 * rank_score
    if support_score >= 0.70:
        support_level = "high"
    elif support_score >= 0.40:
        support_level = "medium"
    else:
        support_level = "low"
    return support_score, support_level, diagnostics


def build_generator_context(
    generator_type: Optional[str] = None,
    candidate_action: Optional[str] = None,
    record_metadata: Optional[dict] = None,
    action_id_map: Optional[dict] = None,
    agent_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Build generator-agnostic support context, with full RL support today."""
    metadata = record_metadata if isinstance(record_metadata, dict) else {}
    raw_generator_type = first_present(generator_type, metadata.get("generator_type"), "rl")
    resolved_type = str(raw_generator_type).strip().lower()
    if resolved_type not in GENERATOR_TYPES:
        resolved_type = "unknown"
    if resolved_type == "rl":
        return build_rl_generator_context(
            candidate_action=candidate_action,
            record_metadata=metadata,
            action_id_map=action_id_map,
            agent_name=agent_name,
        )
    return {
        "generator_type": resolved_type,
        "generator_name": str(
            first_present(
                metadata.get("generator_name"),
                metadata.get("model_name"),
                metadata.get("policy_name"),
                "unknown",
            )
        ),
        "candidate_action": str(
            first_present(
                candidate_action,
                metadata.get("original_action"),
                metadata.get("action"),
                metadata.get("policy_action"),
                "unknown",
            )
        ),
        "support_score": 0.0,
        "support_level": "unknown",
        "support_evidence": {},
        "diagnostics": {"unsupported_generator_type": True},
        "limitations": ["This generator type is not fully implemented yet."],
    }


def build_rl_generator_context(
    candidate_action: Optional[str] = None,
    record_metadata: Optional[dict] = None,
    action_id_map: Optional[dict] = None,
    agent_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct policy support context from an offline CAGE-4 RL record."""
    metadata = dict(record_metadata) if isinstance(record_metadata, dict) else {}
    metadata = _sanitize_rl_policy_metadata(metadata)
    policy_metadata_explicitly_unavailable = (
        metadata.get("policy_metadata_available") is False
    )
    action_id = metadata.get("action_id")
    top_k_action_ids = _list_or_empty(metadata.get("top_k_action_ids"))
    top_k_action_probs = _list_or_empty(metadata.get("top_k_action_probs"))
    top_k_rank = compute_top_k_rank(action_id, top_k_action_ids)
    selected_action_prob = _finite_number(
        first_present(
            metadata.get("selected_action_prob"),
            metadata.get("action_prob"),
            metadata.get("prob"),
        )
    )
    selected_action_log_prob = _finite_number(metadata.get("selected_action_log_prob"))
    policy_entropy = _finite_number(
        first_present(metadata.get("policy_entropy"), metadata.get("entropy"))
    )
    finite_top_k_probs = [
        probability
        for probability in (_finite_number(value) for value in top_k_action_probs)
        if probability is not None
    ]
    top1_action_prob = max(finite_top_k_probs) if finite_top_k_probs else None
    if policy_metadata_explicitly_unavailable:
        top_k_action_ids = []
        top_k_action_probs = []
        top_k_rank = None
        selected_action_prob = None
        selected_action_log_prob = None
        policy_entropy = None
        top1_action_prob = None
    reward = _finite_number(first_present(metadata.get("reward"), metadata.get("step_reward")))
    step_mean_reward = _finite_number(
        first_present(metadata.get("step_mean_reward"), metadata.get("mean_step_reward"))
    )
    episode_total_reward = _finite_number(metadata.get("episode_total_reward"))
    episode_mean_step_reward = _finite_number(metadata.get("episode_mean_step_reward"))
    resolved_action = first_present(
        candidate_action,
        metadata.get("original_action"),
        metadata.get("action"),
        metadata.get("policy_action"),
        _action_text_from_map(action_id_map, agent_name, action_id),
        "unknown",
    )
    support_score, support_level, diagnostics = compute_rl_support_score(
        selected_action_prob=selected_action_prob,
        top1_action_prob=top1_action_prob,
        policy_entropy=policy_entropy,
        top_k_rank=top_k_rank,
    )
    for diagnostic_field in POLICY_METADATA_DIAGNOSTIC_FIELDS:
        diagnostics[diagnostic_field] = metadata.get(diagnostic_field)
    support_evidence = {
        "reward": reward,
        "step_mean_reward": step_mean_reward,
        "episode": metadata.get("episode"),
        "episode_total_reward": episode_total_reward,
        "episode_mean_step_reward": episode_mean_step_reward,
    }
    if not policy_metadata_explicitly_unavailable:
        support_evidence.update(
            {
                "selected_action_prob": selected_action_prob,
                "selected_action_log_prob": selected_action_log_prob,
                "top1_action_prob": top1_action_prob,
                "relative_action_prob": diagnostics.get("relative_action_prob"),
                "prob_score_basis": diagnostics.get("prob_score_basis"),
                "policy_entropy": policy_entropy,
                "top_k_rank": top_k_rank,
                "top_k_action_ids": top_k_action_ids,
                "top_k_action_probs": top_k_action_probs,
            }
        )
    return {
        "generator_type": "rl",
        "generator_name": str(
            first_present(
                metadata.get("generator_name"),
                metadata.get("model_name"),
                metadata.get("policy_name"),
                "GNN-PPO",
            )
        ),
        "candidate_action": str(resolved_action),
        "support_score": support_score,
        "support_level": support_level,
        "support_evidence": support_evidence,
        "diagnostics": diagnostics,
        "limitations": [
            "RL support reflects learned reward patterns and may not expose direct local attack evidence.",
            "Reward is included as contextual evidence but is not treated as direct causal proof for this single action.",
        ],
    }


def _sanitize_rl_policy_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    has_policy_support = any(
        _has_policy_metadata_support_value(metadata.get(field))
        for field in POLICY_METADATA_SUPPORT_FIELDS
    )
    has_same_forward_provenance = (
        metadata.get("policy_metadata_source") == POLICY_METADATA_EXPECTED_SOURCE
        and metadata.get("policy_metadata_instrumentation")
        == POLICY_METADATA_EXPECTED_INSTRUMENTATION
    )
    if (
        metadata.get("policy_metadata_available") or has_policy_support
    ) and not has_same_forward_provenance:
        metadata["policy_metadata_available"] = False
        metadata.setdefault("policy_metadata_source", "unavailable")
        metadata.setdefault("policy_metadata_instrumentation", "unavailable")
        metadata["policy_metadata_unavailable_reason"] = (
            "policy_metadata_provenance_missing"
        )
        for field in POLICY_METADATA_SUPPORT_FIELDS:
            metadata.pop(field, None)

    if metadata.get("policy_metadata_available") is False:
        metadata.setdefault("policy_metadata_source", "unavailable")
        metadata.setdefault("policy_metadata_instrumentation", "unavailable")
        metadata.setdefault(
            "policy_metadata_unavailable_reason",
            "policy_metadata_not_available",
        )
        for field in POLICY_METADATA_SUPPORT_FIELDS:
            metadata.pop(field, None)

    if any(field in metadata for field in POLICY_METADATA_DIAGNOSTIC_FIELDS):
        if metadata.get("policy_metadata_available"):
            metadata.setdefault("policy_metadata_unavailable_reason", None)
        metadata.setdefault("policy_metadata_available", False)
        metadata.setdefault("policy_metadata_source", "unavailable")
        metadata.setdefault("policy_metadata_instrumentation", "unavailable")
        metadata.setdefault(
            "policy_metadata_unavailable_reason",
            "policy_metadata_not_available",
        )
    return metadata


def _has_policy_metadata_support_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value != ""
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) > 0
    return True


def _finite_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _list_or_empty(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _action_text_from_map(
    action_id_map: Optional[dict], agent_name: Optional[str], action_id: Any
) -> Optional[Any]:
    if not isinstance(action_id_map, Mapping) or action_id in (None, ""):
        return None
    agents = action_id_map.get("agents")
    maps = agents if isinstance(agents, Mapping) else action_id_map
    if not isinstance(maps, Mapping):
        return None
    agent_map = maps.get(str(agent_name)) if agent_name not in (None, "") else maps
    if not isinstance(agent_map, Mapping):
        return None
    return first_present(agent_map.get(str(action_id)), agent_map.get(action_id))


def normalize_kill_chain_context(
    value: Mapping[str, Any],
    defender_visible_evidence: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Normalize local-model kill-chain variants into the canonical wire shape."""
    if not isinstance(value, Mapping):
        raise ValueError("kill_chain context must be an object")

    normalized = dict(value)
    nested = value.get("kill_chain")
    nested_dict = dict(nested) if isinstance(nested, Mapping) else {}
    flat_indicators = {
        "stage",
        "local_kill_chain_stage",
        "kill_chain_stage",
        "current_stage",
        "confidence",
        "confidence_score",
        "evidence",
        "scope",
    }
    if not nested_dict and not any(key in value for key in flat_indicators):
        raise ValueError("kill_chain must be an object or include local kill-chain fields")

    raw_stage = _first_present(
        nested_dict.get("stage"),
        value.get("local_kill_chain_stage"),
        value.get("stage"),
        value.get("kill_chain_stage"),
        value.get("current_stage"),
        nested_dict.get("kill_chain_stage"),
        nested_dict.get("current_stage"),
    )
    stage = normalize_kill_chain_stage(raw_stage)
    raw_confidence = _first_present(
        nested_dict.get("confidence"),
        value.get("confidence"),
        nested_dict.get("confidence_score"),
        value.get("confidence_score"),
    )
    confidence = normalize_kill_chain_confidence(raw_confidence)
    evidence = normalize_list(_first_present(nested_dict.get("evidence"), value.get("evidence"), []))
    scope = str(_first_present(nested_dict.get("scope"), value.get("scope"), "local_agent") or "local_agent")
    existing_affected_hosts = normalize_list(value.get("affected_hosts"))
    affected_hosts, affected_hosts_source = _extract_trusted_hosts_with_source(
        value, defender_visible_evidence
    )
    normalization_warning = None
    if (
        stage == "unknown"
        and confidence == 0
        and not evidence
        and existing_affected_hosts
        and not affected_hosts
    ):
        affected_hosts_source = "model_output"
        normalization_warning = "removed_untrusted_affected_hosts_without_evidence"
    elif not affected_hosts_source:
        affected_hosts_source = "model_output" if existing_affected_hosts else "unknown"
    if stage == "command_and_control" and not evidence and affected_hosts:
        evidence = _unique_values(
            [
                text
                for _, text in _trusted_evidence_text_items(value, defender_visible_evidence)
                if extract_hosts_from_evidence_text(text)
            ]
        )

    normalized.update(
        {
            "local_kill_chain_stage": stage,
            "confidence": confidence,
            "evidence": evidence,
            "scope": scope,
            "affected_hosts": affected_hosts,
            "affected_hosts_source": affected_hosts_source,
            "affected_subnets": normalize_list(value.get("affected_subnets")),
            "active_attack_vectors": normalize_list(value.get("active_attack_vectors")),
            "local_compromise_level": normalize_local_compromise_level(
                value.get("local_compromise_level")
            ),
            "evidence_summary": _unknown_if_empty(value.get("evidence_summary")),
            "uncertainty": _unknown_if_empty(value.get("uncertainty")),
            "recommended_priority": _unknown_if_empty(value.get("recommended_priority")),
            "predicted_next_attack_step": _unknown_if_empty(
                _first_present(
                    value.get("predicted_next_attack_step"),
                    value.get("predicted_next_step"),
                )
            ),
            "local_events": _normalize_local_events(
                (
                    defender_visible_evidence.get("local_events")
                    if isinstance(defender_visible_evidence, Mapping)
                    else value.get("local_events")
                )
            ),
            "current_local_events": _normalize_local_events(
                (
                    defender_visible_evidence.get("current_local_events")
                    if isinstance(defender_visible_evidence, Mapping)
                    else value.get("current_local_events")
                )
            ),
            "historical_local_events": _normalize_local_events(
                (
                    defender_visible_evidence.get("historical_local_events")
                    if isinstance(defender_visible_evidence, Mapping)
                    else value.get("historical_local_events")
                )
            ),
            "remote_risk_context": _normalize_remote_risk_context(
                (
                    defender_visible_evidence.get("remote_risk_context")
                    if isinstance(defender_visible_evidence, Mapping)
                    else value.get("remote_risk_context")
                )
            ),
            "unknown_reason": (
                defender_visible_evidence.get("unknown_reason")
                if isinstance(defender_visible_evidence, Mapping)
                else value.get("unknown_reason")
            ),
            "observation_source": (
                defender_visible_evidence.get("observation_source")
                if isinstance(defender_visible_evidence, Mapping)
                else value.get("observation_source")
            ),
            "observation_tick_id": (
                defender_visible_evidence.get("observation_tick_id")
                if isinstance(defender_visible_evidence, Mapping)
                else value.get("observation_tick_id")
            ),
            "raw_visible_host_count": _nonnegative_int(
                (
                    defender_visible_evidence.get("raw_visible_host_count")
                    if isinstance(defender_visible_evidence, Mapping)
                    else value.get("raw_visible_host_count")
                )
            ),
            "local_event_count": _nonnegative_int(
                (
                    defender_visible_evidence.get("local_event_count")
                    if isinstance(defender_visible_evidence, Mapping)
                    else value.get("local_event_count")
                )
            ),
            "remote_signal_count": _nonnegative_int(
                (
                    defender_visible_evidence.get("remote_signal_count")
                    if isinstance(defender_visible_evidence, Mapping)
                    else value.get("remote_signal_count")
                )
            ),
            "evidence_extraction_diagnostics": (
                dict(defender_visible_evidence.get("evidence_extraction_diagnostics") or {})
                if isinstance(defender_visible_evidence, Mapping)
                else dict(value.get("evidence_extraction_diagnostics") or {})
                if isinstance(value.get("evidence_extraction_diagnostics"), Mapping)
                else {}
            ),
        }
    )
    if normalization_warning:
        normalized["affected_hosts_normalization_warning"] = normalization_warning
    else:
        normalized.pop("affected_hosts_normalization_warning", None)
    normalized["predicted_next_step"] = normalized["predicted_next_attack_step"]
    normalized["kill_chain"] = {
        **nested_dict,
        "scope": scope,
        "stage": stage,
        "confidence": confidence,
        "evidence": evidence,
    }
    normalized = _apply_direct_local_evidence_fallback(normalized, defender_visible_evidence)
    return normalize_kill_chain_text_consistency(normalized)


def normalize_kill_chain_stage(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return "unknown"
    compact = " ".join(text.replace("_", " ").replace("/", " ").replace("-", " ").split())
    aliased = KILL_CHAIN_STAGE_ALIASES.get(text) or KILL_CHAIN_STAGE_ALIASES.get(compact)
    normalized = aliased or compact.replace(" ", "_")
    return normalized if normalized in KILL_CHAIN_STAGES else "unknown"


def normalize_kill_chain_confidence(value: Any) -> int:
    if value in (None, ""):
        return 0
    if isinstance(value, bool):
        raise ValueError("kill_chain.confidence must be numeric")
    raw = str(value).strip()
    percentage = raw.endswith("%")
    if percentage:
        raw = raw[:-1].strip()
    try:
        number = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("kill_chain.confidence must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError("kill_chain.confidence must be numeric")
    if not percentage and 0 < number < 1.0:
        number *= 100.0
    return max(0, min(100, int(round(number))))


def normalize_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def extract_hosts_from_evidence_text(evidence_items: Any) -> List[str]:
    """Extract CAGE-style hostnames from textual evidence while preserving order."""
    hosts: List[str] = []
    for text in _evidence_text_items(evidence_items):
        for match in HOST_RE.finditer(text):
            hostname = match.group(0)
            if hostname not in hosts:
                hosts.append(hostname)
    return hosts


def extract_hosts_from_trusted_evidence(
    kill_chain_context: Mapping[str, Any],
    defender_visible_evidence: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Extract affected CAGE-4 hosts only from evidence-bearing fields."""
    hosts, _ = _extract_trusted_hosts_with_source(
        kill_chain_context, defender_visible_evidence
    )
    return hosts


def normalize_local_compromise_level(value: Any) -> str:
    normalized = str(value or "unknown").strip().lower()
    return normalized if normalized in LOCAL_COMPROMISE_LEVELS else "unknown"


def _normalize_local_events(value: Any) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for item in normalize_list(value):
        if not isinstance(item, Mapping):
            continue
        raw_stage = str(item.get("suggested_stage") or "unknown").strip().lower()
        try:
            confidence_cap = normalize_kill_chain_confidence(item.get("confidence_cap"))
        except ValueError:
            confidence_cap = 0
        try:
            step_idx = int(item.get("step_idx") or 0)
        except (TypeError, ValueError):
            step_idx = 0
        try:
            age_steps = max(0, int(item.get("age_steps") or 0))
        except (TypeError, ValueError):
            age_steps = 0
        events.append(
            {
                **dict(item),
                "event_type": str(item.get("event_type") or "unknown"),
                "host": str(item.get("host") or "unknown"),
                "source_field": str(item.get("source_field") or "unknown"),
                "evidence_text": str(item.get("evidence_text") or "unknown"),
                "suggested_stage": raw_stage,
                "confidence_cap": confidence_cap,
                "step_idx": step_idx,
                "age_steps": age_steps,
                "local_compromise_level": normalize_local_compromise_level(
                    item.get("local_compromise_level")
                ),
            }
        )
    return events


def _normalize_remote_risk_context(value: Any) -> Dict[str, Any]:
    source = dict(value) if isinstance(value, Mapping) else {}
    risk_level = str(source.get("risk_level") or "none").strip().lower()
    if risk_level not in REMOTE_RISK_LEVELS:
        risk_level = "none"
    compromise = str(
        source.get("max_reported_compromise") or "none"
    ).strip().lower()
    if compromise not in REMOTE_COMPROMISE_LEVELS:
        compromise = "none"
    try:
        signal_count = max(0, int(source.get("signal_count") or 0))
    except (TypeError, ValueError):
        signal_count = 0
    return {
        "signal_present": bool(source.get("signal_present")),
        "risk_level": risk_level,
        "max_reported_compromise": compromise,
        "reporting_agents": [
            str(item) for item in normalize_list(source.get("reporting_agents")) if str(item)
        ],
        "signaled_network_agents": [
            str(item)
            for item in normalize_list(source.get("signaled_network_agents"))
            if str(item)
        ],
        "signal_count": signal_count,
        "limitations": str(
            source.get("limitations")
            or "Remote reports are not proof of local compromise."
        ),
    }


def _max_local_compromise(local_events: List[Dict[str, Any]]) -> str:
    rank = {"unknown": 0, "none": 1, "user": 2, "admin": 3}
    level = "unknown"
    for event in local_events:
        candidate = normalize_local_compromise_level(
            event.get("local_compromise_level")
        )
        if rank[candidate] > rank[level]:
            level = candidate
    return level


def _generated_action_type_token(value: Any) -> Optional[str]:
    raw = str(value or "").strip()
    match = re.match(r"([A-Za-z][A-Za-z0-9]*)", raw)
    return match.group(1) if match else None


def _generated_action_type_alias(value: Any) -> Optional[str]:
    text = str(value or "").strip()
    if not text:
        return None
    return GENERATED_ACTION_TYPE_ALIASES.get(text)


def _canonical_generated_action_type(value: Any) -> str:
    text = str(value or "").strip()
    return _generated_action_type_alias(text) or text


def _generated_action_alias_info(
    action: Any,
    explicit_action_type: Any = None,
) -> tuple[Optional[str], Optional[str]]:
    for value in (_generated_action_type_token(action), explicit_action_type):
        canonical = _generated_action_type_alias(value)
        if canonical:
            return str(value).strip(), canonical
    return None, None


def _normalize_generated_candidate(candidate: Any) -> Dict[str, Any]:
    if isinstance(candidate, Mapping):
        normalized = dict(candidate)
        raw_action_type = candidate.get("action_type")
        raw_action = first_present(
            candidate.get("action"),
            candidate.get("selected_action"),
            candidate.get("strategy"),
        )
    else:
        raw_action = candidate
        raw_action_type = None
        normalized = {"action": str(candidate or "").strip()}

    raw_action_text = str(raw_action or "").strip()
    alias_original, alias_canonical = _generated_action_alias_info(
        raw_action_text,
        raw_action_type,
    )
    monitor_not_allowed = _is_monitor_strategy_generation_action(raw_action_text)
    canonical_action = (
        None if monitor_not_allowed else _canonical_generated_action(raw_action_text)
    )
    disallowed_type = _disallowed_generated_action_type(raw_action_text)
    monitor_with_target = _monitor_has_target(raw_action_text)
    grammar_legal = (
        bool(canonical_action)
        and not monitor_not_allowed
        and not disallowed_type
        and not monitor_with_target
    )
    parsed_action_type = _generated_action_type(canonical_action or raw_action_text) or "Unknown"
    invalid_reason = None
    if not grammar_legal:
        if monitor_not_allowed:
            invalid_reason = "monitor_not_allowed_in_strategy_generation"
        elif disallowed_type:
            invalid_reason = "generated_action_not_in_allowed_action_space"
        elif _missing_required_generated_action_target(raw_action_text):
            invalid_reason = "missing_required_action_target"
        else:
            invalid_reason = "generated_action_not_in_allowed_action_space"

    if "action" not in normalized:
        normalized["action"] = raw_action_text
    normalized.update(
        {
            "grammar_legal": grammar_legal,
            "parsed_action_type": parsed_action_type,
            "normalized_action": canonical_action if grammar_legal else None,
            "invalid_candidate_action": not grammar_legal,
            "action_type_alias_normalized": bool(alias_canonical),
        }
    )
    if alias_canonical:
        if "action_type" in normalized and _generated_action_type_alias(raw_action_type):
            normalized["action_type"] = alias_canonical
        normalized["action_type_alias_original"] = alias_original
        normalized["action_type_alias_canonical"] = alias_canonical
    if invalid_reason:
        normalized["invalid_reason"] = invalid_reason
    return normalized


def _candidate_selection_score(candidate: Mapping[str, Any]) -> float:
    score = _finite_number(candidate.get("selection_score"))
    return score if score is not None else 0.0


def _candidate_reranked_selection_score(
    candidate: Mapping[str, Any],
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
    generator_context: Optional[Mapping[str, Any]] = None,
) -> float:
    stored_score = _finite_number(candidate.get("reranked_selection_score"))
    if stored_score is not None:
        return stored_score
    bonus, _ = _generated_candidate_rerank_bonus(
        candidate,
        kill_chain_context,
        action_target_alignment,
        generator_context,
    )
    return _candidate_selection_score(candidate) + bonus


def _generated_candidate_rerank_bonus(
    candidate: Mapping[str, Any],
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
    generator_context: Optional[Mapping[str, Any]] = None,
) -> tuple[float, List[str]]:
    action_type, target_type, target = _generated_candidate_action_parts(candidate)
    if action_type in {"Remove", "Restore"}:
        return _generated_candidate_mismatch_penalty(
            candidate,
            kill_chain_context,
            action_target_alignment,
            action_type,
            target_type,
            target,
        )

    stage = _generated_rerank_stage(kill_chain_context)
    evidence_support = _generated_candidate_evidence_support(candidate)
    allow_positive = not (
        stage == "unknown" and evidence_support in {"", "none", "low", "unknown"}
    )
    evidence_text = _generated_rerank_evidence_text(
        candidate, kill_chain_context, generator_context
    )
    bonus = 0.0
    reasons: List[str] = []
    remote_risk = (
        kill_chain_context.get("remote_risk_context")
        if isinstance(kill_chain_context, Mapping)
        else None
    )
    remote_signal_only = bool(
        stage == "unknown"
        and isinstance(remote_risk, Mapping)
        and remote_risk.get("signal_present")
        and kill_chain_context.get("unknown_reason") == "remote_signal_only"
    )

    if remote_signal_only and action_type in {"Analyse", "DeployDecoy"} and target:
        bonus += 0.06
        reasons.append("remote_risk_prioritizes_low_disruption_evidence_action")

    if action_type == "DeployDecoy" and target_type == "host":
        if allow_positive and stage == "command_and_control":
            affected_hosts = _generated_rerank_affected_hosts(kill_chain_context)
            if target and target in affected_hosts:
                bonus += 0.12
                reasons.append("command_and_control_affected_host_deploy_decoy")
            else:
                bonus += 0.08
                reasons.append("command_and_control_deploy_decoy")
        if allow_positive and GENERATED_CONNECTION_EVIDENCE_RE.search(evidence_text):
            bonus += 0.08
            reasons.append("connection_evidence_deploy_decoy")

    if (
        action_type == "BlockTrafficZone"
        and target_type == "subnet"
        and allow_positive
        and GENERATED_SUBNET_EVIDENCE_RE.search(evidence_text)
    ):
        bonus += 0.10
        reasons.append("subnet_evidence_block_traffic")

    mismatch_penalty, mismatch_reasons = _generated_candidate_mismatch_penalty(
        candidate,
        kill_chain_context,
        action_target_alignment,
        action_type,
        target_type,
        target,
    )
    return bonus + mismatch_penalty, [*reasons, *mismatch_reasons]


def _annotate_generated_candidate_rerank(
    candidate: Dict[str, Any],
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
    generator_context: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    base_score = _candidate_selection_score(candidate)
    bonus, reasons = _generated_candidate_rerank_bonus(
        candidate,
        kill_chain_context,
        action_target_alignment,
        generator_context,
    )
    candidate["rerank_bonus"] = bonus
    candidate["reranked_selection_score"] = base_score + bonus
    candidate["rerank_reason"] = reasons
    return candidate


def _generated_candidate_mismatch_penalty(
    candidate: Mapping[str, Any],
    kill_chain_context: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]],
    action_type: Optional[str],
    target_type: Optional[str],
    target: Optional[str],
) -> tuple[float, List[str]]:
    if _generated_candidate_target_alignment(
        candidate,
        kill_chain_context,
        action_target_alignment,
        action_type,
        target_type,
        target,
    ) == "mismatch":
        return -0.20, ["target_alignment_mismatch_penalty"]
    return 0.0, []


def _generated_candidate_is_blocked_high_risk_mismatch(
    candidate: Mapping[str, Any],
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> bool:
    action_type, target_type, target = _generated_candidate_action_parts(candidate)
    return action_type in {"Remove", "Restore"} and _generated_candidate_target_alignment(
        candidate,
        kill_chain_context,
        action_target_alignment,
        action_type,
        target_type,
        target,
    ) == "mismatch"


def _generated_action_is_blocked_high_risk_mismatch(
    action: Any,
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> bool:
    return _generated_candidate_is_blocked_high_risk_mismatch(
        {"normalized_action": action},
        kill_chain_context,
        action_target_alignment,
    )


def _generated_candidate_action_parts(
    candidate: Mapping[str, Any],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    action = str(candidate.get("normalized_action") or candidate.get("action") or "").strip()
    host_match = re.fullmatch(
        r"(Analyse|Remove|Restore|DeployDecoy)\s+host:([^\s]+)", action
    )
    if host_match:
        return host_match.group(1), "host", host_match.group(2)
    subnet_match = re.fullmatch(
        r"(BlockTrafficZone|AllowTrafficZone)\s+subnet:([^\s]+)", action
    )
    if subnet_match:
        return subnet_match.group(1), "subnet", subnet_match.group(2)
    return _generated_action_type(action), None, None


def _generated_candidate_target_alignment(
    candidate: Mapping[str, Any],
    kill_chain_context: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]],
    action_type: Optional[str],
    target_type: Optional[str],
    target: Optional[str],
) -> Optional[str]:
    valid_alignments = {"matched", "mismatch", "unknown", "not_applicable"}
    structured_fallback: Optional[str] = None

    if isinstance(action_target_alignment, Mapping):
        aligned_target = action_target_alignment.get("generated_action_target")
        aligned_target_text = (
            str(aligned_target).strip() if aligned_target not in (None, "") else ""
        )
        target_text = str(target).strip() if target not in (None, "") else ""
        alignment = str(
            action_target_alignment.get("generated_target_alignment") or ""
        ).strip().lower()
        if alignment == "mismatch" and (
            not aligned_target_text or aligned_target_text == target_text
        ):
            return alignment
        if (
            aligned_target_text
            and aligned_target_text == target_text
            and alignment in valid_alignments
        ):
            if alignment == "matched":
                return alignment
            structured_fallback = alignment

    if action_type in {"Analyse", "Remove", "Restore", "DeployDecoy"}:
        if target_type == "host" and target:
            affected_hosts = _generated_rerank_affected_hosts(kill_chain_context)
            if affected_hosts:
                return "matched" if target in affected_hosts else "mismatch"
        elif structured_fallback is None:
            structured_fallback = "unknown"

    for key in ("target_alignment", "generated_target_alignment"):
        value = str(candidate.get(key) or "").strip().lower()
        if value in valid_alignments:
            return value

    if structured_fallback is not None:
        return structured_fallback
    if action_type in {"Analyse", "Remove", "Restore", "DeployDecoy"}:
        return "unknown"
    return None


def _generated_rerank_stage(
    kill_chain_context: Optional[Mapping[str, Any]],
) -> str:
    if not isinstance(kill_chain_context, Mapping):
        return "unknown"
    nested = kill_chain_context.get("kill_chain")
    nested_dict = nested if isinstance(nested, Mapping) else {}
    return normalize_kill_chain_stage(
        _first_present(
            kill_chain_context.get("local_kill_chain_stage"),
            kill_chain_context.get("stage"),
            nested_dict.get("stage"),
        )
    )


def _generated_candidate_evidence_support(candidate: Mapping[str, Any]) -> str:
    for key in ("evidence_support", "evidence_strength", "support_level", "support"):
        value = str(candidate.get(key) or "").strip().lower()
        if value:
            return value
    return ""


def _generated_rerank_affected_hosts(
    kill_chain_context: Optional[Mapping[str, Any]],
) -> List[str]:
    if not isinstance(kill_chain_context, Mapping):
        return []
    hosts: List[str] = []
    for value in normalize_list(kill_chain_context.get("affected_hosts")):
        host = str(value).strip()
        if host and host not in hosts:
            hosts.append(host)
    return hosts


def _generated_rerank_evidence_text(
    candidate: Mapping[str, Any],
    kill_chain_context: Optional[Mapping[str, Any]],
    generator_context: Optional[Mapping[str, Any]],
) -> str:
    values: List[Any] = [candidate]
    if isinstance(kill_chain_context, Mapping):
        nested = kill_chain_context.get("kill_chain")
        if isinstance(nested, Mapping):
            values.append(nested)
        values.append(kill_chain_context)
    if isinstance(generator_context, Mapping):
        values.append(generator_context.get("support_evidence"))
    text_items: List[str] = []
    for value in values:
        text_items.extend(_generated_rerank_text_items(value))
    return " ".join(text_items).lower()


def _generated_rerank_text_items(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Mapping):
        text_items: List[str] = []
        for field_name in GENERATED_RERANK_TEXT_FIELDS:
            if field_name in value:
                text_items.extend(_generated_rerank_text_items(value.get(field_name)))
        return text_items
    if isinstance(value, (list, tuple)):
        text_items = []
        for item in value:
            text_items.extend(_generated_rerank_text_items(item))
        return text_items
    return []


def _valid_generated_candidates(
    candidates: List[Dict[str, Any]],
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    return [
        candidate
        for candidate in candidates
        if candidate.get("grammar_legal") is True and candidate.get("normalized_action")
        and not _generated_candidate_is_blocked_high_risk_mismatch(
            candidate,
            kill_chain_context,
            action_target_alignment,
        )
    ]


def _select_highest_llm_scoring_valid_candidate(
    candidates: List[Dict[str, Any]],
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    valid_candidates = _valid_generated_candidates(
        candidates,
        kill_chain_context,
        action_target_alignment,
    )
    if not valid_candidates:
        return None
    return max(
        enumerate(valid_candidates),
        key=lambda item: (_candidate_selection_score(item[1]), -item[0]),
    )[1]


def _select_highest_scoring_valid_candidate(
    candidates: List[Dict[str, Any]],
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
    generator_context: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    valid_candidates = _valid_generated_candidates(
        candidates,
        kill_chain_context,
        action_target_alignment,
    )
    if not valid_candidates:
        return None
    return max(
        enumerate(valid_candidates),
        key=lambda item: (
            _candidate_reranked_selection_score(
                item[1],
                kill_chain_context,
                action_target_alignment,
                generator_context,
            ),
            -item[0],
        ),
    )[1]


def _generated_strategy_selection_source(
    candidates: List[Dict[str, Any]],
    selected_candidate: Optional[Dict[str, Any]],
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    if selected_candidate is None:
        return None
    llm_candidate = _select_highest_llm_scoring_valid_candidate(
        candidates,
        kill_chain_context,
        action_target_alignment,
    )
    if llm_candidate is selected_candidate:
        return "llm_selection_score"
    return "reranked_selection_score"


def _generated_strategy_invalid_reason(action: Any) -> str:
    if _is_monitor_strategy_generation_action(action):
        return "monitor_not_allowed_in_strategy_generation"
    if _monitor_has_target(action):
        return "monitor_must_not_have_target"
    if _missing_required_generated_action_target(action):
        return "missing_required_action_target"
    return "generated_action_not_in_allowed_action_space"


def _finalize_generated_strategy(
    normalized: Dict[str, Any],
    action: str,
    *,
    invalid_generated_action: bool,
    invalid_generated_action_original: Optional[Any],
    invalid_generated_action_type: Optional[str],
    normalization_reason: Optional[str],
    normalized_to_monitor: bool,
    grammar_legal: bool,
) -> Dict[str, Any]:
    normalized.update(
        {
            "generation_status": "ok",
            "fallback_recommended": False,
            "action": action,
            "strategy": action,
            "selected_action": action,
            "invalid_generated_action": invalid_generated_action,
            "invalid_generated_action_original": invalid_generated_action_original,
            "invalid_generated_action_type": invalid_generated_action_type,
            "normalization_reason": normalization_reason,
            "normalized_to_monitor": normalized_to_monitor,
            "grammar_legal": grammar_legal,
        }
    )
    _replace_generated_action_aliases(normalized, action)
    normalized["selected_action"] = action
    return normalized


def _finalize_no_viable_non_monitor_candidate(
    normalized: Dict[str, Any],
    *,
    invalid_generated_action: bool,
    invalid_generated_action_original: Optional[Any],
    invalid_generated_action_type: Optional[str],
    normalization_reason: Optional[str],
    candidate_missing_reason: Optional[str] = None,
    semantic_no_viable_non_monitor_candidate: bool = False,
) -> Dict[str, Any]:
    normalized.update(
        {
            "generation_status": "no_viable_non_monitor_candidate",
            "fallback_recommended": True,
            "selected_action": None,
            "action": None,
            "strategy": None,
            "invalid_generated_action": invalid_generated_action,
            "invalid_generated_action_original": invalid_generated_action_original,
            "invalid_generated_action_type": invalid_generated_action_type,
            "normalization_reason": normalization_reason,
            "candidate_missing_reason": candidate_missing_reason
            or normalization_reason
            or "no_viable_non_monitor_candidate",
            "no_viable_non_monitor_candidate_semantic": bool(
                semantic_no_viable_non_monitor_candidate
            ),
            "normalized_to_monitor": False,
            "grammar_legal": False,
        }
    )
    for key in GENERATED_STRATEGY_ACTION_FIELDS:
        if key in normalized or key in {"action", "strategy"}:
            normalized[key] = None
    normalized["selected_action"] = None
    return normalized


def normalize_generated_strategy(
    data: Mapping[str, Any],
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    original_action: Optional[Any] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
    generator_context: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Constrain generated executable actions to the supported EDDC grammar."""
    del original_action
    if not isinstance(data, Mapping):
        raise ValueError("generated strategy must be an object")

    normalized = dict(data)
    normalized.pop("selection_source", None)
    raw_candidates = data.get("candidates")
    candidate_items = raw_candidates if isinstance(raw_candidates, list) else []
    normalized_candidates = [
        _normalize_generated_candidate(candidate) for candidate in candidate_items
    ]
    for candidate in normalized_candidates:
        _annotate_generated_candidate_rerank(
            candidate,
            kill_chain_context=kill_chain_context,
            action_target_alignment=action_target_alignment,
            generator_context=generator_context,
        )
    if "candidates" in data or normalized_candidates:
        normalized["candidates"] = normalized_candidates

    selected_action_type = _generated_action_type(
        _canonical_generated_action(
            first_present(
                data.get("selected_action"),
                data.get("strategy"),
                data.get("action"),
            )
        )
    )
    remove_retarget_context = _remove_retarget_context(generator_context)
    if (
        remove_retarget_context is not None
        and selected_action_type == "Remove"
    ):
        return _normalize_remove_retarget_strategy(
            data,
            normalized,
            normalized_candidates,
            remove_retarget_context,
        )
    restore_retarget_context = _restore_retarget_context(generator_context)
    if (
        restore_retarget_context is not None
        and selected_action_type == "Restore"
    ):
        return _normalize_restore_retarget_strategy(
            data,
            normalized,
            normalized_candidates,
            restore_retarget_context,
        )

    if str(data.get("generation_status") or "").strip() == "no_viable_non_monitor_candidate":
        return _finalize_no_viable_non_monitor_candidate(
            normalized,
            invalid_generated_action=bool(data.get("invalid_generated_action", False)),
            invalid_generated_action_original=data.get("invalid_generated_action_original"),
            invalid_generated_action_type=data.get("invalid_generated_action_type"),
            normalization_reason=data.get("normalization_reason"),
            candidate_missing_reason="semantic_no_viable_non_monitor_candidate",
            semantic_no_viable_non_monitor_candidate=True,
        )

    selected_original = str(data.get("selected_action") or "").strip()
    selected_monitor_requested = _is_exact_monitor(selected_original)
    selected_monitor_with_target = _monitor_has_target(selected_original)
    selected_canonical = (
        None
        if selected_monitor_requested or selected_monitor_with_target
        else _canonical_generated_action(selected_original)
    )
    selected_invalid_type = (
        "Monitor"
        if selected_monitor_requested
        else "Monitor_with_target"
        if selected_monitor_with_target
        else _disallowed_generated_action_type(selected_original)
    )

    if normalized_candidates:
        replacement_candidate = _select_highest_scoring_valid_candidate(
            normalized_candidates,
            kill_chain_context=kill_chain_context,
            action_target_alignment=action_target_alignment,
            generator_context=generator_context,
        )
        if replacement_candidate:
            replacement_action = str(replacement_candidate["normalized_action"])
            selection_source = _generated_strategy_selection_source(
                normalized_candidates,
                replacement_candidate,
                kill_chain_context=kill_chain_context,
                action_target_alignment=action_target_alignment,
            )
            if selection_source:
                normalized["selection_source"] = selection_source
            selected_was_legal = bool(selected_canonical and not selected_invalid_type)
            if not selected_original or selected_was_legal:
                normalization_reason = (
                    None
                    if selected_was_legal and replacement_action == selected_canonical
                    else "selected_reranked_valid_candidate"
                )
                return _finalize_generated_strategy(
                    normalized,
                    replacement_action,
                    invalid_generated_action=False,
                    invalid_generated_action_original=None,
                    invalid_generated_action_type=None,
                    normalization_reason=normalization_reason,
                    normalized_to_monitor=False,
                    grammar_legal=True,
                )
            return _finalize_generated_strategy(
                normalized,
                replacement_action,
                invalid_generated_action=True,
                invalid_generated_action_original=selected_original,
                invalid_generated_action_type=selected_invalid_type
                or _generated_action_type(selected_original),
                normalization_reason=(
                    "monitor_selected_action_replaced_by_valid_non_monitor_candidate"
                    if selected_monitor_requested
                    else "invalid_selected_action_replaced_by_valid_candidate"
                ),
                normalized_to_monitor=False,
                grammar_legal=True,
            )

        if (
            selected_original
            and selected_canonical
            and not selected_invalid_type
            and not _generated_action_is_blocked_high_risk_mismatch(
                selected_canonical,
                kill_chain_context,
                action_target_alignment,
            )
        ):
            return _finalize_generated_strategy(
                normalized,
                selected_canonical,
                invalid_generated_action=False,
                invalid_generated_action_original=None,
                invalid_generated_action_type=None,
                normalization_reason=None,
                normalized_to_monitor=False,
                grammar_legal=True,
            )

        return _finalize_no_viable_non_monitor_candidate(
            normalized,
            invalid_generated_action=True,
            invalid_generated_action_original=selected_original or None,
            invalid_generated_action_type=(
                selected_invalid_type
                or _generated_action_type(selected_original)
                or "no_valid_non_monitor_candidate"
            ),
            normalization_reason="no_valid_non_monitor_candidate",
            candidate_missing_reason="no_valid_non_monitor_candidate",
        )

    if selected_original:
        if selected_canonical and not selected_invalid_type:
            if _generated_action_is_blocked_high_risk_mismatch(
                selected_canonical,
                kill_chain_context,
                action_target_alignment,
            ):
                return _finalize_no_viable_non_monitor_candidate(
                    normalized,
                    invalid_generated_action=True,
                    invalid_generated_action_original=selected_original,
                    invalid_generated_action_type=_generated_action_type(selected_original),
                    normalization_reason="no_valid_non_monitor_candidate",
                    candidate_missing_reason="target_alignment_mismatch",
                )
            return _finalize_generated_strategy(
                normalized,
                selected_canonical,
                invalid_generated_action=False,
                invalid_generated_action_original=None,
                invalid_generated_action_type=None,
                normalization_reason=None,
                normalized_to_monitor=False,
                grammar_legal=True,
            )

    legacy_actions = [
        str(data.get(key)).strip()
        for key in GENERATED_STRATEGY_ACTION_FIELDS
        if data.get(key) not in (None, "")
    ]
    if not legacy_actions and not selected_original:
        return _finalize_no_viable_non_monitor_candidate(
            normalized,
            invalid_generated_action=True,
            invalid_generated_action_original=None,
            invalid_generated_action_type="missing",
            normalization_reason="no_valid_non_monitor_candidate",
            candidate_missing_reason="empty_parsed_strategy",
        )
    disallowed = next(
        (
            (candidate, invalid_type)
            for candidate in legacy_actions
            for invalid_type in [_disallowed_generated_action_type(candidate)]
            if invalid_type
        ),
        None,
    )
    selected_action = legacy_actions[0] if legacy_actions else selected_original
    monitor_legacy_action = next(
        (
            candidate
            for candidate in legacy_actions
            if _is_monitor_strategy_generation_action(candidate)
        ),
        None,
    )
    if monitor_legacy_action:
        return _finalize_no_viable_non_monitor_candidate(
            normalized,
            invalid_generated_action=True,
            invalid_generated_action_original=monitor_legacy_action,
            invalid_generated_action_type=(
                "Monitor_with_target"
                if _monitor_has_target(monitor_legacy_action)
                else "Monitor"
            ),
            normalization_reason="no_valid_non_monitor_candidate",
            candidate_missing_reason="no_valid_non_monitor_candidate",
        )

    canonical_action = (
        None
        if _is_monitor_strategy_generation_action(selected_action)
        else _canonical_generated_action(selected_action)
    )
    if disallowed or canonical_action is None:
        invalid_original = disallowed[0] if disallowed else selected_action
        invalid_type = disallowed[1] if disallowed else _generated_action_type(selected_action)
        return _finalize_no_viable_non_monitor_candidate(
            normalized,
            invalid_generated_action=True,
            invalid_generated_action_original=invalid_original,
            invalid_generated_action_type=invalid_type,
            normalization_reason="no_valid_non_monitor_candidate",
            candidate_missing_reason="no_valid_non_monitor_candidate",
        )
    if _generated_action_is_blocked_high_risk_mismatch(
        canonical_action,
        kill_chain_context,
        action_target_alignment,
    ):
        return _finalize_no_viable_non_monitor_candidate(
            normalized,
            invalid_generated_action=True,
            invalid_generated_action_original=selected_action,
            invalid_generated_action_type=_generated_action_type(selected_action),
            normalization_reason="no_valid_non_monitor_candidate",
            candidate_missing_reason="target_alignment_mismatch",
        )

    return _finalize_generated_strategy(
        normalized,
        canonical_action,
        invalid_generated_action=False,
        invalid_generated_action_original=None,
        invalid_generated_action_type=None,
        normalization_reason=None,
        normalized_to_monitor=False,
        grammar_legal=True,
    )


def normalize_kill_chain_text_consistency(
    kill_chain_context: Mapping[str, Any],
) -> Dict[str, Any]:
    """Repair text fields that deny already established structured evidence."""
    normalized = dict(kill_chain_context)
    nested = normalized.get("kill_chain")
    nested_dict = dict(nested) if isinstance(nested, Mapping) else {}
    stage = normalize_kill_chain_stage(
        _first_present(nested_dict.get("stage"), normalized.get("local_kill_chain_stage"))
    )
    confidence = normalize_kill_chain_confidence(
        _first_present(nested_dict.get("confidence"), normalized.get("confidence"))
    )
    level = normalize_local_compromise_level(normalized.get("local_compromise_level"))
    hosts = [str(item) for item in normalize_list(normalized.get("affected_hosts")) if str(item)]
    evidence = [
        str(item)
        for item in normalize_list(_first_present(nested_dict.get("evidence"), normalized.get("evidence")))
        if str(item)
    ]
    evidence_summary = str(normalized.get("evidence_summary") or "unknown")
    uncertainty = str(normalized.get("uncertainty") or "unknown")

    if stage != "unknown" and _denies_identified_stage(uncertainty):
        _rewrite_text_field(
            normalized,
            "uncertainty",
            _consistent_uncertainty(stage, level),
        )

    current_summary = str(normalized.get("evidence_summary") or evidence_summary)
    if level in {"admin", "user"} and _denies_direct_evidence(current_summary):
        _rewrite_text_field(
            normalized,
            "evidence_summary",
            _compromise_evidence_summary(level, hosts),
        )
    elif stage == "command_and_control" and _denies_direct_evidence(current_summary):
        detail = "; ".join(evidence) or "local connection telemetry"
        _rewrite_text_field(
            normalized,
            "evidence_summary",
            f"Observed connection evidence supports a command_and_control hypothesis: {detail}.",
        )

    current_summary = str(normalized.get("evidence_summary") or evidence_summary)
    if hosts and not any(host.lower() in current_summary.lower() for host in hosts):
        _rewrite_text_field(
            normalized,
            "evidence_summary",
            f"{current_summary.rstrip('.')} Affected host(s): {', '.join(hosts)}.",
        )

    normalized["local_kill_chain_stage"] = stage
    normalized["confidence"] = confidence
    normalized["local_compromise_level"] = level
    normalized["affected_hosts"] = hosts
    normalized["evidence"] = evidence
    normalized["kill_chain"] = {
        **nested_dict,
        "stage": stage,
        "confidence": confidence,
        "evidence": evidence,
    }
    return normalized


def _apply_direct_local_evidence_fallback(
    normalized: Dict[str, Any],
    defender_visible_evidence: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(defender_visible_evidence, Mapping):
        return normalized

    local_events = _normalize_local_events(defender_visible_evidence.get("local_events"))
    remote_risk = _normalize_remote_risk_context(
        defender_visible_evidence.get("remote_risk_context")
    )
    normalized["local_events"] = local_events
    normalized["remote_risk_context"] = remote_risk

    model_stage = normalized["local_kill_chain_stage"]
    normalized["model_original_stage"] = model_stage
    normalized["raw_kill_chain_stage"] = model_stage

    supported_events = [
        event
        for event in local_events
        if normalize_kill_chain_stage(event.get("suggested_stage")) != "unknown"
    ]
    unsupported_events = [
        event
        for event in local_events
        if str(event.get("suggested_stage") or "unknown") not in KILL_CHAIN_STAGES
    ]
    if supported_events:
        selected = min(
            supported_events,
            key=lambda event: (
                int(event.get("age_steps") or 0),
                -int(event.get("confidence_cap") or 0),
                -_LOCAL_STAGE_PRIORITY.get(
                    normalize_kill_chain_stage(event.get("suggested_stage")), 0
                ),
            ),
        )
        stage = normalize_kill_chain_stage(selected.get("suggested_stage"))
        relevant_events = [
            event
            for event in supported_events
            if normalize_kill_chain_stage(event.get("suggested_stage")) == stage
            and int(event.get("age_steps") or 0) == int(selected.get("age_steps") or 0)
        ]
        confidence = max(int(event.get("confidence_cap") or 0) for event in relevant_events)
        evidence = _unique_values(
            [
                str(event.get("evidence_text"))
                for event in relevant_events
                if str(event.get("evidence_text") or "").strip()
            ]
        )
        affected_hosts = _unique_values(
            [
                str(event.get("host"))
                for event in relevant_events
                if str(event.get("host") or "").strip()
            ]
        )
        compromise = _max_local_compromise(local_events)

        normalized["local_kill_chain_stage"] = stage
        normalized["local_compromise_level"] = compromise
        normalized["confidence"] = confidence
        normalized["evidence"] = evidence
        normalized["affected_hosts"] = affected_hosts
        normalized["affected_hosts_source"] = "structured_local_events"
        normalized["unknown_reason"] = None
        if stage == "command_and_control":
            normalized["active_attack_vectors"] = _unique_values(
                [*normalized["active_attack_vectors"], "c2_suspected", "external_connection"]
            )
        normalized["kill_chain"] = {
            **normalized["kill_chain"],
            "stage": stage,
            "confidence": confidence,
            "evidence": evidence,
        }
        if compromise in {"admin", "user"}:
            summary = (
                f"{_compromise_evidence_summary(compromise, affected_hosts)} "
                f"The mapped local stage is {stage}."
            )
        else:
            summary = f"Structured local evidence supports {stage}: {'; '.join(evidence)}."
        _rewrite_text_field(normalized, "evidence_summary", summary)
        _rewrite_text_field(
            normalized,
            "uncertainty",
            _consistent_uncertainty(stage, compromise),
        )
        return normalized

    if unsupported_events:
        unknown_reason = "unsupported_observable_stage"
    elif local_events:
        unknown_reason = "ambiguous_local_evidence"
    elif remote_risk["signal_present"]:
        unknown_reason = "remote_signal_only"
    else:
        unknown_reason = "no_visible_evidence"

    normalized["local_kill_chain_stage"] = "unknown"
    normalized["local_compromise_level"] = _max_local_compromise(local_events)
    normalized["confidence"] = 0
    normalized["evidence"] = [
        str(event.get("evidence_text"))
        for event in local_events
        if str(event.get("evidence_text") or "").strip()
    ]
    normalized["affected_hosts"] = []
    normalized["affected_hosts_source"] = "none"
    normalized["unknown_reason"] = unknown_reason
    normalized["kill_chain"] = {
        **normalized["kill_chain"],
        "stage": "unknown",
        "confidence": 0,
        "evidence": normalized["evidence"],
    }
    uncertainty_messages = {
        "no_visible_evidence": "No visible local attack evidence is available.",
        "remote_signal_only": (
            "Only remote risk signals are available; remote commvector is not proof "
            "of local compromise."
        ),
        "ambiguous_local_evidence": (
            "Visible local evidence is ambiguous and does not support a deterministic "
            "kill-chain stage."
        ),
        "unsupported_observable_stage": (
            "Visible local evidence cannot be mapped to a supported observable stage."
        ),
    }
    _rewrite_text_field(normalized, "uncertainty", uncertainty_messages[unknown_reason])
    _rewrite_text_field(
        normalized,
        "evidence_summary",
        uncertainty_messages[unknown_reason],
    )
    return normalized


def _remove_retarget_context(
    generator_context: Optional[Mapping[str, Any]],
) -> Optional[Mapping[str, Any]]:
    if not isinstance(generator_context, Mapping):
        return None
    context = generator_context.get("remove_retarget")
    if not isinstance(context, Mapping):
        return None
    if (
        context.get("remove_retarget_eligible") is not True
        or context.get("mode") not in {
            "remove_retarget",
            "remove_policy_retarget",
        }
    ):
        return None
    return context


def _restore_retarget_context(
    generator_context: Optional[Mapping[str, Any]],
) -> Optional[Mapping[str, Any]]:
    if not isinstance(generator_context, Mapping):
        return None
    context = generator_context.get("restore_retarget")
    if not isinstance(context, Mapping):
        return None
    if (
        context.get("restore_retarget_eligible") is not True
        or context.get("mode") != "restore_retarget"
    ):
        return None
    return context


def _normalize_remove_retarget_strategy(
    data: Mapping[str, Any],
    normalized: Dict[str, Any],
    normalized_candidates: List[Dict[str, Any]],
    context: Mapping[str, Any],
) -> Dict[str, Any]:
    allowed_hosts = {
        str(item.get("hostname") or "")
        for item in context.get("remove_retarget_candidates") or []
        if isinstance(item, Mapping) and str(item.get("hostname") or "")
    }
    invalid_reason: Optional[str] = None
    aliases = [
        str(data.get(key) or "").strip()
        for key in ("selected_action", "strategy", "action")
    ]
    if str(data.get("generation_status") or "") != "ok":
        invalid_reason = "remove_retarget_no_viable_output"
    elif not allowed_hosts:
        invalid_reason = "remove_retarget_candidate_set_empty"
    elif any(not value for value in aliases) or len(set(aliases)) != 1:
        invalid_reason = "remove_retarget_action_alias_mismatch"

    selected_canonical = (
        _canonical_generated_action(aliases[0]) if aliases[0] else None
    )
    selected_parts = _generated_candidate_action_parts(
        {"normalized_action": selected_canonical}
    )
    if invalid_reason is None and (
        selected_parts[0] != "Remove"
        or selected_parts[1] != "host"
        or selected_parts[2] not in allowed_hosts
    ):
        invalid_reason = "remove_retarget_selected_action_not_allowed"

    raw_candidates = data.get("candidates")
    if invalid_reason is None and (
        not isinstance(raw_candidates, list)
        or not raw_candidates
        or len(normalized_candidates) != len(raw_candidates)
    ):
        invalid_reason = "remove_retarget_generated_candidates_missing"

    candidate_actions = set()
    if invalid_reason is None:
        for candidate in normalized_candidates:
            action_type, target_type, target = _generated_candidate_action_parts(
                candidate
            )
            if (
                candidate.get("grammar_legal") is not True
                or action_type != "Remove"
                or target_type != "host"
                or target not in allowed_hosts
            ):
                invalid_reason = "remove_retarget_candidate_action_not_allowed"
                break
            candidate_actions.add(str(candidate.get("normalized_action") or ""))
    if invalid_reason is None and selected_canonical not in candidate_actions:
        invalid_reason = "remove_retarget_selected_action_not_in_candidates"

    if invalid_reason is not None:
        return _finalize_no_viable_non_monitor_candidate(
            normalized,
            invalid_generated_action=True,
            invalid_generated_action_original=aliases[0] or None,
            invalid_generated_action_type=(
                _generated_action_type(aliases[0]) if aliases[0] else "missing"
            ),
            normalization_reason=invalid_reason,
            candidate_missing_reason=invalid_reason,
        )

    normalized["selection_source"] = "llm_selected_remove_retarget_candidate"
    return _finalize_generated_strategy(
        normalized,
        str(selected_canonical),
        invalid_generated_action=False,
        invalid_generated_action_original=None,
        invalid_generated_action_type=None,
        normalization_reason=None,
        normalized_to_monitor=False,
        grammar_legal=True,
    )


def _normalize_restore_retarget_strategy(
    data: Mapping[str, Any],
    normalized: Dict[str, Any],
    normalized_candidates: List[Dict[str, Any]],
    context: Mapping[str, Any],
) -> Dict[str, Any]:
    allowed_hosts = {
        str(item.get("hostname") or "")
        for item in context.get("restore_retarget_candidates") or []
        if isinstance(item, Mapping)
        and item.get("evidence_level") == "strong"
        and str(item.get("hostname") or "")
    }
    invalid_reason: Optional[str] = None
    aliases = [
        str(data.get(key) or "").strip()
        for key in ("selected_action", "strategy", "action")
    ]
    if str(data.get("generation_status") or "") != "ok":
        invalid_reason = "restore_retarget_no_viable_output"
    elif not allowed_hosts:
        invalid_reason = "restore_retarget_candidate_set_empty"
    elif any(not value for value in aliases) or len(set(aliases)) != 1:
        invalid_reason = "restore_retarget_action_alias_mismatch"

    selected_canonical = (
        _canonical_generated_action(aliases[0]) if aliases[0] else None
    )
    selected_parts = _generated_candidate_action_parts(
        {"normalized_action": selected_canonical}
    )
    if invalid_reason is None and (
        selected_parts[0] != "Restore"
        or selected_parts[1] != "host"
        or selected_parts[2] not in allowed_hosts
    ):
        invalid_reason = "restore_retarget_selected_action_not_allowed"

    raw_candidates = data.get("candidates")
    if invalid_reason is None and (
        not isinstance(raw_candidates, list)
        or not raw_candidates
        or len(normalized_candidates) != len(raw_candidates)
    ):
        invalid_reason = "restore_retarget_generated_candidates_missing"

    candidate_actions = set()
    if invalid_reason is None:
        for candidate in normalized_candidates:
            action_type, target_type, target = _generated_candidate_action_parts(
                candidate
            )
            if (
                candidate.get("grammar_legal") is not True
                or action_type != "Restore"
                or target_type != "host"
                or target not in allowed_hosts
            ):
                invalid_reason = "restore_retarget_candidate_action_not_allowed"
                break
            candidate_actions.add(str(candidate.get("normalized_action") or ""))
    if invalid_reason is None and selected_canonical not in candidate_actions:
        invalid_reason = "restore_retarget_selected_action_not_in_candidates"

    if invalid_reason is not None:
        return _finalize_no_viable_non_monitor_candidate(
            normalized,
            invalid_generated_action=True,
            invalid_generated_action_original=aliases[0] or None,
            invalid_generated_action_type=(
                _generated_action_type(aliases[0]) if aliases[0] else "missing"
            ),
            normalization_reason=invalid_reason,
            candidate_missing_reason=invalid_reason,
        )

    normalized["selection_source"] = (
        "llm_selected_restore_retarget_candidate"
    )
    return _finalize_generated_strategy(
        normalized,
        str(selected_canonical),
        invalid_generated_action=False,
        invalid_generated_action_original=None,
        invalid_generated_action_type=None,
        normalization_reason=None,
        normalized_to_monitor=False,
        grammar_legal=True,
    )


def _canonical_generated_action(value: Optional[str]) -> Optional[str]:
    raw = str(value or "").strip()
    if _is_exact_monitor(raw):
        return None
    host_match = re.fullmatch(
        r"([A-Za-z][A-Za-z0-9]*)\s+(?:host\s*:\s*)?([^\s,:}]+)", raw
    )
    if host_match:
        action_type = _canonical_generated_action_type(host_match.group(1))
        target = host_match.group(2).strip().strip('"')
        if action_type in GENERATED_HOST_ACTIONS:
            return f"{action_type} host:{target}"
    subnet_match = re.fullmatch(
        r"([A-Za-z][A-Za-z0-9]*)\s+(?:subnet\s*:\s*)?([^\s,:}]+)", raw
    )
    if subnet_match:
        action_type = _canonical_generated_action_type(subnet_match.group(1))
        target = subnet_match.group(2).strip().strip('"')
        if action_type in GENERATED_SUBNET_ACTIONS:
            return f"{action_type} subnet:{target}"
    return None


def _is_exact_monitor(value: Any) -> bool:
    return str(value or "").strip().lower() == "monitor"


def _is_monitor_strategy_generation_action(value: Any) -> bool:
    return _is_exact_monitor(value) or _monitor_has_target(value)


def _monitor_has_target(value: Any) -> bool:
    return bool(re.fullmatch(r"Monitor\s+.+", str(value or "").strip(), flags=re.IGNORECASE))


def _disallowed_generated_action_type(value: Any) -> Optional[str]:
    raw = str(value or "")
    for action_type in DISALLOWED_ACTION_TYPES:
        if re.search(rf"\b{re.escape(action_type)}\b", raw, flags=re.IGNORECASE):
            return action_type
    return None


def _generated_action_type(value: Any) -> Optional[str]:
    candidate = _generated_action_type_token(value)
    if not candidate:
        return None
    for action_type in ALLOWED_ACTION_TYPES | DISALLOWED_ACTION_TYPES:
        if candidate.lower() == action_type.lower():
            return action_type
    return candidate


def _missing_required_generated_action_target(value: Any) -> bool:
    raw = str(value or "").strip()
    action_type = _generated_action_type(raw)
    if action_type not in GENERATED_HOST_ACTIONS | GENERATED_SUBNET_ACTIONS:
        return False
    remainder = raw[len(action_type) :].strip()
    if not remainder:
        return True
    expected_label = "host" if action_type in GENERATED_HOST_ACTIONS else "subnet"
    return re.fullmatch(rf"{expected_label}\s*:\s*", remainder) is not None


def _replace_generated_action_aliases(normalized: Dict[str, Any], action: str) -> None:
    for key in GENERATED_STRATEGY_ACTION_FIELDS:
        if key in normalized or key in {"action", "strategy"}:
            normalized[key] = action


def _denies_identified_stage(text: Any) -> bool:
    lowered = str(text or "").lower()
    return any(
        phrase in lowered
        for phrase in (
            "cannot be determined",
            "unknown",
            "no direct evidence",
            "no compromise evidence",
            "insufficient evidence to determine",
            "stage cannot",
        )
    )


def _denies_direct_evidence(text: Any) -> bool:
    lowered = str(text or "").lower()
    return any(
        phrase in lowered
        for phrase in (
            "unknown",
            "no direct evidence",
            "no evidence",
            "no compromise evidence",
            "cannot be determined",
            "insufficient evidence",
        )
    )


def _compromise_evidence_summary(level: str, hosts: List[Any]) -> str:
    host_text = ", ".join(str(item) for item in hosts) or "unknown affected host"
    return f"Direct local evidence indicates {level}-level compromise on affected host(s): {host_text}."


def _consistent_uncertainty(stage: str, level: str) -> str:
    if stage == "actions_on_objectives" and level == "admin":
        return (
            "The observed local evidence supports an admin-level compromise and "
            "actions_on_objectives stage; remaining uncertainty concerns action-target "
            "alignment and operational impact."
        )
    if stage == "installation" and level == "user":
        return (
            "The observed local evidence supports a user-level compromise and installation "
            "stage; remaining uncertainty concerns the completeness of host-level telemetry."
        )
    if stage == "command_and_control":
        return (
            "The observed connection evidence supports a command_and_control hypothesis; "
            "remaining uncertainty concerns whether the connection is malicious or benign."
        )
    return (
        f"The observed local evidence supports the {stage} stage; remaining uncertainty "
        "concerns the completeness of available telemetry."
    )


def _rewrite_text_field(normalized: Dict[str, Any], field_name: str, value: str) -> None:
    current = str(normalized.get(field_name) or "unknown")
    if current == value:
        return
    normalized.setdefault(f"raw_{field_name}", current)
    normalized[field_name] = value


def _matching_evidence(values: List[str], marker: str) -> List[str]:
    lowered_marker = marker.lower()
    return [item for item in values if lowered_marker in item.lower()]


def _extract_hosts(values: List[str]) -> List[str]:
    hosts = extract_hosts_from_evidence_text(values)
    for value in _evidence_text_items(values):
        match = re.search(r"\bin\s+host\s+([^\s|,]+)", value, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1)
            if candidate.lower().endswith("_subnet"):
                continue
            if candidate not in hosts:
                hosts.append(candidate)
    return hosts


def _extract_trusted_hosts_with_source(
    kill_chain_context: Mapping[str, Any],
    defender_visible_evidence: Optional[Mapping[str, Any]],
) -> tuple[List[str], Optional[str]]:
    hosts: List[str] = []
    source: Optional[str] = None
    for source_name, text in _trusted_evidence_text_items(
        kill_chain_context, defender_visible_evidence
    ):
        extracted = extract_hosts_from_evidence_text(text)
        if extracted and source is None:
            source = source_name
        hosts = _unique_values([*hosts, *extracted])
    return hosts, source


def _trusted_evidence_text_items(
    kill_chain_context: Mapping[str, Any],
    defender_visible_evidence: Optional[Mapping[str, Any]],
) -> List[tuple[str, str]]:
    nested = kill_chain_context.get("kill_chain")
    nested_dict = dict(nested) if isinstance(nested, Mapping) else {}
    sources: List[tuple[str, Any, bool]] = [
        ("evidence", nested_dict.get("evidence"), False),
        ("evidence", kill_chain_context.get("evidence"), False),
    ]
    if isinstance(defender_visible_evidence, Mapping):
        sources.extend(
            [
                (
                    "direct_local_suspicious_activity",
                    defender_visible_evidence.get("direct_local_suspicious_activity"),
                    False,
                ),
                (
                    "structured_local_events",
                    defender_visible_evidence.get("local_events"),
                    False,
                ),
            ]
        )
    for container in (nested_dict, kill_chain_context, defender_visible_evidence or {}):
        if isinstance(container, Mapping):
            sources.extend(
                ("raw_evidence", container.get(field_name), False)
                for field_name in RAW_EVIDENCE_FIELDS
            )
            sources.append(("raw_evidence", container.get("raw"), True))
    sources.extend(
        [
            ("model_output", kill_chain_context.get("evidence_summary"), True),
            ("model_output", kill_chain_context.get("uncertainty"), True),
        ]
    )

    items: List[tuple[str, str]] = []
    for source_name, value, require_evidence_keyword in sources:
        for text in _evidence_text_items(value):
            if require_evidence_keyword and not ATTACK_EVIDENCE_RE.search(text):
                continue
            items.append((source_name, text))
    return items


def _evidence_text_items(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, Mapping):
        texts: List[str] = []
        for field_name in EVIDENCE_TEXT_FIELDS:
            if field_name in value:
                texts.extend(_evidence_text_items(value.get(field_name)))
        return texts
    if isinstance(value, (list, tuple)):
        texts = []
        for item in value:
            texts.extend(_evidence_text_items(item))
        return texts
    return []


def _first_present(*values: Any) -> Any:
    return first_present(*values)


def _unknown_if_empty(value: Any) -> str:
    return str(value) if value not in (None, "") else "unknown"


def _unique_values(values: List[Any]) -> List[Any]:
    output: List[Any] = []
    for value in values:
        if value not in output:
            output.append(value)
    return output


def _merge_uncertainty(existing: Any, message: str) -> str:
    text = str(existing or "").strip()
    if not text or text == "unknown":
        return message
    if message.lower() in text.lower():
        return text
    return f"{text}; {message}"


@dataclass
class EDDCResult:
    """Canonical result of one EDDC decision review."""

    decision: str
    final_action: Any
    original_action: Any
    impact_analysis: Dict[str, Any]
    kill_chain_context: Dict[str, Any]
    original_action_audit: Dict[str, Any]
    generator_context: Dict[str, Any] = field(default_factory=dict)
    generated_strategy: Optional[Dict[str, Any]] = None
    generated_strategy_audit: Optional[Dict[str, Any]] = None
    audit_required: bool = True
    audit_attempted: bool = False
    audit_executed: bool = False
    fallback_reason: Optional[str] = None
    explanation_report: Dict[str, Any] = field(default_factory=dict)
    security_report: Dict[str, Any] = field(default_factory=dict)
    pipeline_version: str = "eddc-canonical-v1"

    # Transition-only attributes read by existing online/output consumers.
    semantic_context: Optional[Dict[str, Any]] = None
    audit_result: Optional[Dict[str, Any]] = None
    kill_chain: Dict[str, Any] = field(default_factory=dict)
    counterfactual: Dict[str, Any] = field(default_factory=dict)
    verdict: Dict[str, Any] = field(default_factory=dict)
    recommended_alternative: Optional[Dict[str, Any]] = None
    defense_strategy: Optional[Dict[str, Any]] = None
    recommended_strategy: Optional[Dict[str, Any]] = None
    generated_strategy_pre_audit: Optional[Dict[str, Any]] = None
    strategy_audit: Optional[Dict[str, Any]] = None
    strategy_revision_history: list = field(default_factory=list)
    strategy_counterfactual: Dict[str, Any] = field(default_factory=dict)
    strategy_decision: Optional[str] = None
    kill_chain_context_parsed: Optional[Dict[str, Any]] = None
    l1_propagated: bool = False
    audit_decision: Optional[str] = None
    audit_approved: bool = False
    low_risk_auto_approved: bool = False
    lcs_override_auto_approved: bool = False
    low_lcs_constrained: bool = False
    enforcement_reason: str = "eddc_review"
    lcs_threshold: Optional[float] = None
    e2cp_state: Optional[Dict[str, Any]] = None
    consistency: Optional[Dict[str, Any]] = None
    tau_c_eff: Optional[float] = None
    p_fa_prior: Optional[float] = None
    rab: Optional[float] = None
    e2cp_enforced: bool = False
    selection_source: Optional[str] = None
    control_decision: Optional[str] = None
    execution_disposition: Optional[str] = None
    constraint_enforced: Optional[bool] = None
    original_audit_decision: Optional[str] = None
    generated_audit_decision: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return the canonical, non-E2CP wire shape."""
        result = {
            "decision": self.decision,
            "final_action": self.final_action,
            "original_action": self.original_action,
            "impact_analysis": self.impact_analysis,
            "kill_chain_context": self.kill_chain_context,
            "original_action_audit": self.original_action_audit,
            "generator_context": self.generator_context,
            "generated_strategy": self.generated_strategy,
            "generated_strategy_audit": self.generated_strategy_audit,
            "audit_required": self.audit_required,
            "audit_attempted": self.audit_attempted,
            "audit_executed": self.audit_executed,
            "fallback_reason": self.fallback_reason,
            "explanation_report": self.explanation_report,
            "security_report": self.security_report,
            "pipeline_version": self.pipeline_version,
        }
        if self.pipeline_version == "eddc-canonical-v1.2":
            result.update(
                control_decision=self.control_decision,
                execution_disposition=self.execution_disposition,
                constraint_enforced=self.constraint_enforced,
                original_audit_decision=self.original_audit_decision,
                generated_audit_decision=self.generated_audit_decision,
            )
        return result


# One-release reader/import compatibility only; it is not an E2CP execution path.
E2CPResult = EDDCResult
