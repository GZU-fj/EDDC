from __future__ import annotations

from collections import Counter
import re
from typing import Any, Dict, List, Mapping, Optional


WARNING_MSG = "WARNING: Suspicious process detected"
ALERT_MSG = "ALERT: User-level compromise detected"
MAXIMUM_ALERT_MSG = "CRITICAL: Admin-level compromise detected"
REMOTE_RISK_LIMITATION = "Remote reports are not proof of local compromise."

AGENT_NETWORKS = {
    "blue_agent_0": ["restricted_zone_a_subnet"],
    "blue_agent_1": ["operational_zone_a_subnet"],
    "blue_agent_2": ["restricted_zone_b_subnet"],
    "blue_agent_3": ["operational_zone_b_subnet"],
    "blue_agent_4": [
        "admin_network_subnet",
        "office_network_subnet",
        "public_access_zone_subnet",
    ],
}

COMPROMISE_LEVELS = {
    0: "none",
    1: "netscan_remote_exploit",
    2: "user",
    3: "admin",
}

_REMOTE_COMPROMISE_RANK = {
    "none": 0,
    "netscan_remote_exploit": 1,
    "user": 2,
    "admin": 3,
}
_FILE_INSTALLATION_MARKERS = ("backdoor", "implant", "persist", "malicious")
_EXPLOIT_MARKERS = (
    "exploit_success",
    "exploit successful",
    "remote exploit",
    "exploited",
)
_DISCOVERY_MARKERS = ("nmap", "port scan", "service discovery", "network scan")
_SERVICE_IMPACT_MARKERS = (
    "service impact",
    "service degraded",
    "degraded service",
    "service unavailable",
    "service down",
    "service disrupted",
    "service destroyed",
    "stopped unexpectedly",
)


def obs_to_dict(obs: Any) -> Dict[str, Any]:
    """Convert common observation containers into JSON-like dictionaries."""
    if isinstance(obs, (tuple, list)) and len(obs) == 2 and isinstance(obs[1], (dict, bool)):
        return obs_to_dict(obs[0])
    if isinstance(obs, dict):
        return _sanitize_for_json(obs)
    for attr in ("data", "raw", "observation", "obs"):
        if not hasattr(obs, attr):
            continue
        try:
            value = getattr(obs, attr)
        except Exception:
            continue
        if isinstance(value, dict):
            return _sanitize_for_json(value)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return obs_to_dict(value[0])
    if hasattr(obs, "to_dict"):
        try:
            value = obs.to_dict()
            if isinstance(value, dict):
                return _sanitize_for_json(value)
        except Exception:
            pass
    if hasattr(obs, "__dict__"):
        try:
            return _sanitize_for_json(vars(obs))
        except Exception:
            pass
    return {"_obs": str(obs)}


def extract_visible_host_profiles(
    observation: Any, step_idx: int
) -> Dict[str, Dict[str, Any]]:
    """Extract bounded host facts from only the current agent observation."""
    obs = obs_to_dict(observation)
    ignored = {"success", "action", "phase", "mission_phase", "message"}
    profiles: Dict[str, Dict[str, Any]] = {}
    for raw_name, raw_host in obs.items():
        if raw_name in ignored or not isinstance(raw_host, Mapping):
            continue
        hostname = _visible_host_name(str(raw_name), raw_host)
        profile: Dict[str, Any] = {
            "hostname": hostname,
            "last_seen_step": int(step_idx),
        }
        for source_field, output_field in (
            ("Processes", "observed_process_summary"),
            ("Files", "observed_file_summary"),
            ("Connections", "observed_connection_summary"),
        ):
            if source_field in raw_host:
                profile[output_field] = _bounded_observed_collection_summary(
                    raw_host.get(source_field)
                )
        profiles[hostname] = profile
    return profiles


def build_candidate_host_profile(
    hostname: Any,
    step_idx: int,
    cached_profile: Optional[Mapping[str, Any]] = None,
    trusted_policy_graph: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build compact context without simulator, peer-observation, or future truth."""
    host = str(hostname or "")
    step = int(step_idx)
    cached = dict(cached_profile) if isinstance(cached_profile, Mapping) else {}
    zone, role = _parse_cage4_hostname(host)
    last_seen = cached.get("last_seen_step")
    try:
        observation_age = max(0, step - int(last_seen)) if last_seen is not None else None
    except (TypeError, ValueError):
        last_seen = None
        observation_age = None

    provenance: List[str] = []
    field_provenance: Dict[str, List[str]] = {"hostname": ["supplied_candidate"]}
    if zone is not None or role is not None:
        provenance.append("hostname_structure")
    if zone is not None:
        field_provenance["network_zone"] = ["hostname_structure"]
    if role is not None:
        field_provenance["host_role"] = ["hostname_structure"]

    observation_source = None
    if last_seen is not None:
        observation_source = (
            "current_agent_observation"
            if observation_age == 0
            else "historical_current_agent_observation"
        )
        provenance.append(observation_source)
        for field in (
            "last_seen_step",
            "observed_process_summary",
            "observed_file_summary",
            "observed_connection_summary",
        ):
            if field in cached:
                field_provenance[field] = [observation_source]

    graph_signals = []
    graph = trusted_policy_graph if isinstance(trusted_policy_graph, Mapping) else {}
    for value in graph.get("signals") or []:
        if not isinstance(value, Mapping):
            continue
        if str(value.get("target") or "") != host:
            continue
        if value.get("provenance") != "trusted_local" or bool(value.get("topology_only")):
            continue
        graph_signals.append(value)
    graph_summary = None
    graph_ages: List[int] = []
    if graph_signals:
        for signal in graph_signals:
            try:
                graph_ages.append(max(0, int(signal.get("age") or 0)))
            except (TypeError, ValueError):
                continue
        graph_summary = {
            "signal_count": len(graph_signals),
            "signal_types": _unique_strings(
                signal.get("signal_type") for signal in graph_signals
            )[:3],
            "max_age_steps": max(graph_ages) if graph_ages else None,
        }
        provenance.append("trusted_policy_graph")
        field_provenance["trusted_policy_signal_summary"] = [
            "trusted_policy_graph"
        ]

    age_steps = observation_age
    if age_steps is None and graph_ages:
        age_steps = min(graph_ages)
    output: Dict[str, Any] = {
        "hostname": host,
        "network_zone": zone,
        "host_role": role,
        "currently_visible": observation_age == 0,
        "last_seen_step": last_seen,
        "age_steps": age_steps,
        "provenance": provenance,
        "field_provenance": field_provenance,
    }
    for field in (
        "observed_process_summary",
        "observed_file_summary",
        "observed_connection_summary",
    ):
        if field in cached:
            output[field] = dict(cached[field])
    if graph_summary is not None:
        output["trusted_policy_signal_summary"] = graph_summary

    unavailable = ["service_importance"]
    for field in (
        "network_zone",
        "host_role",
        "last_seen_step",
        "age_steps",
        "observed_process_summary",
        "observed_file_summary",
        "observed_connection_summary",
        "trusted_policy_signal_summary",
    ):
        if output.get(field) is None:
            unavailable.append(field)
    output["unavailable_fields"] = unavailable
    if observation_source is not None or graph_summary is not None:
        output["status"] = "available"
    elif zone is not None or role is not None:
        output["status"] = "partial"
    else:
        output["status"] = "unavailable"
    return output


def _parse_cage4_hostname(hostname: str) -> tuple[Optional[str], Optional[str]]:
    match = re.match(
        r"^(?P<zone>.+?)_subnet_(?P<role>server|user)_host_\d+$",
        str(hostname or ""),
    )
    if not match:
        return None, None
    return match.group("zone"), match.group("role")


def _bounded_observed_collection_summary(value: Any) -> Dict[str, int]:
    if isinstance(value, (list, tuple)):
        count = len(value)
    elif isinstance(value, Mapping):
        count = 1
    else:
        count = 0
    return {"entry_count": min(count, 999)}


def format_observation(
    observation: Dict[str, Any],
    last_action: str,
    agent_name: str,
    record_metadata: Optional[Mapping[str, Any]] = None,
) -> str:
    obs = obs_to_dict(observation)
    metadata = record_metadata if isinstance(record_metadata, Mapping) else {}
    mission_phase = _first_present_value(
        obs.get("phase"),
        obs.get("mission_phase"),
        metadata.get("mission_phase"),
        "unknown",
    )
    lines = [
        f"Mission Phase: {mission_phase}",
        f"Last Action : {last_action}",
        f"Last Action Status: {obs.get('success', 'unknown')}",
        "Communication Vectors: ",
    ]
    lines.extend(_format_comm_vector_message(agent_name, obs.get("message", [])))
    suspicious_activity = _format_suspicious_activity(obs)
    if suspicious_activity:
        lines.append("\nSuspicious Activity Detected:")
        lines.extend(f"- {activity}" for activity in suspicious_activity)
    else:
        lines.append("\nSuspicious Activity Detected: None")
    return "# OBSERVATION\n\n" + "\n".join(lines)


def extract_local_events(observation: Any, step_idx: int = 0) -> List[Dict[str, Any]]:
    """Extract deterministic, traceable events from one agent's local observation."""
    obs = obs_to_dict(observation)
    events: List[Dict[str, Any]] = []
    seen = set()

    def add_event(
        event_type: str,
        host: str,
        source_field: str,
        evidence_text: str,
        suggested_stage: str,
        confidence_cap: int,
        local_compromise_level: str = "unknown",
    ) -> None:
        key = (event_type, host, source_field, evidence_text, suggested_stage)
        if key in seen:
            return
        seen.add(key)
        events.append(
            {
                "event_type": event_type,
                "host": host,
                "source_field": source_field,
                "evidence_text": evidence_text,
                "suggested_stage": suggested_stage,
                "confidence_cap": max(0, min(100, int(confidence_cap))),
                "step_idx": int(step_idx),
                "age_steps": 0,
                "local_compromise_level": local_compromise_level,
            }
        )

    for key, value in obs.items():
        if key in {"success", "action", "phase", "mission_phase", "message"}:
            continue
        if not isinstance(value, Mapping):
            continue

        host = _visible_host_name(str(key), value)
        host_text = str(value).lower()
        has_host_artifact = False
        suspicious_process_indices = set()
        connection_records: List[Dict[str, Any]] = []

        for file_info in _list_of_mappings(value.get("Files")):
            file_name = str(
                _first_present_value(
                    file_info.get("File Name"),
                    file_info.get("file_name"),
                    file_info.get("name"),
                    "unknown",
                )
            )
            lowered_name = file_name.lower()
            if lowered_name in {"cmd.sh", "cmd.exe"} or lowered_name.startswith("cmd."):
                has_host_artifact = True
                add_event(
                    "malicious_artifact",
                    host,
                    "Files",
                    f"{ALERT_MSG} in host {host}: file={file_name}",
                    "installation",
                    75,
                    "user",
                )
            elif lowered_name in {"escalate.sh", "escalate.exe"} or lowered_name.startswith(
                "escalate."
            ):
                has_host_artifact = True
                add_event(
                    "malicious_artifact",
                    host,
                    "Files",
                    f"{MAXIMUM_ALERT_MSG} in host {host}: file={file_name}",
                    "installation",
                    80,
                    "admin",
                )
            elif any(marker in lowered_name for marker in _FILE_INSTALLATION_MARKERS):
                has_host_artifact = True
                add_event(
                    "malicious_artifact",
                    host,
                    "Files",
                    f"Suspicious installation artifact observed on host {host}: file={file_name}",
                    "installation",
                    70,
                )
            elif any(marker in lowered_name for marker in _EXPLOIT_MARKERS):
                add_event(
                    "exploit_indicator",
                    host,
                    "Files",
                    f"Remote exploitation indicator observed on host {host}: file={file_name}",
                    "exploitation",
                    65,
                )

        for process_index, process in enumerate(_list_of_mappings(value.get("Processes"))):
            process_without_connections = {
                field: item for field, item in process.items() if field != "Connections"
            }
            process_text = str(process_without_connections).lower()
            process_name = str(
                _first_present_value(
                    process.get("Process Name"),
                    process.get("process_name"),
                    process.get("name"),
                    process.get("PID"),
                    f"process_{process_index}",
                )
            )
            weak_suspicion = "PID" in process and "username" not in process
            malicious_process = any(
                marker in process_text
                for marker in ("backdoor", "implant", "malicious", "persistence", "cmd.")
            )
            explicit_exploit = any(marker in process_text for marker in _EXPLOIT_MARKERS)
            if weak_suspicion or malicious_process or explicit_exploit:
                suspicious_process_indices.add(process_index)
            if malicious_process:
                has_host_artifact = True
                add_event(
                    "malicious_artifact",
                    host,
                    "Processes",
                    f"Suspicious process observed on host {host}: process={process_name}",
                    "installation",
                    70,
                )
            elif explicit_exploit:
                add_event(
                    "exploit_indicator",
                    host,
                    "Processes",
                    f"Remote exploitation indicator observed on host {host}: process={process_name}",
                    "exploitation",
                    65,
                )
            elif weak_suspicion:
                add_event(
                    "exploit_indicator",
                    host,
                    "Processes",
                    f"{WARNING_MSG} on host {host}: process={process_name}",
                    "unknown",
                    25,
                )

            for connection in _list_of_mappings(process.get("Connections")):
                remote_address = _first_present_value(
                    connection.get("remote_address"),
                    connection.get("Remote Address"),
                    connection.get("remote_ip"),
                )
                if not remote_address:
                    continue
                remote_port = _first_present_value(
                    connection.get("remote_port"),
                    connection.get("Remote Port"),
                    connection.get("port"),
                )
                connection_records.append(
                    {
                        "process_index": process_index,
                        "process_name": process_name,
                        "remote_address": str(remote_address),
                        "remote_port": None if remote_port in (None, "") else str(remote_port),
                    }
                )

        if any(marker in host_text for marker in _EXPLOIT_MARKERS):
            add_event(
                "exploit_indicator",
                host,
                "host_observation",
                f"Explicit remote exploitation success indicator observed on host {host}",
                "exploitation",
                65,
            )
        if any(marker in host_text for marker in _SERVICE_IMPACT_MARKERS):
            add_event(
                "service_impact",
                host,
                "host_observation",
                f"Service degradation or mission impact observed on host {host}",
                "actions_on_objectives",
                85,
            )

        endpoints = {
            (item["remote_address"], item["remote_port"]) for item in connection_records
        }
        remote_hosts = {item["remote_address"] for item in connection_records}
        remote_ports = {
            item["remote_port"] for item in connection_records if item["remote_port"] is not None
        }
        explicit_discovery = any(marker in host_text for marker in _DISCOVERY_MARKERS)
        if explicit_discovery or len(endpoints) >= 3 or len(remote_hosts) >= 3 or len(remote_ports) >= 3:
            add_event(
                "service_discovery",
                host,
                "Connections",
                (
                    f"Multi-target or multi-service discovery observed on host {host}: "
                    f"endpoints={len(endpoints)}, remote_hosts={len(remote_hosts)}, "
                    f"remote_ports={len(remote_ports)}"
                ),
                "reconnaissance",
                55,
            )

        repeated_connections = Counter(
            (item["process_index"], item["remote_address"]) for item in connection_records
        )
        repeated_keys = {key for key, count in repeated_connections.items() if count >= 3}
        for (process_index, remote_address), count in repeated_connections.items():
            process_name = next(
                (
                    item["process_name"]
                    for item in connection_records
                    if item["process_index"] == process_index
                    and item["remote_address"] == remote_address
                ),
                f"process_{process_index}",
            )
            if count >= 3 and (
                process_index in suspicious_process_indices or has_host_artifact
            ):
                add_event(
                    "suspicious_connection",
                    host,
                    "Processes.Connections",
                    (
                        f"Repeated connection observed on host {host}: process={process_name}, "
                        f"remote_address={remote_address}, count={count}; "
                        "corroborated by suspicious process or malicious artifact"
                    ),
                    "command_and_control",
                    60,
                )
            elif count >= 3:
                add_event(
                    "suspicious_connection",
                    host,
                    "Processes.Connections",
                    (
                        f"Repeated connection observed on host {host}: process={process_name}, "
                        f"remote_address={remote_address}, count={count}; "
                        "no independent malicious-process or artifact corroboration"
                    ),
                    "unknown",
                    30,
                )

        for item in connection_records:
            key_pair = (item["process_index"], item["remote_address"])
            if key_pair in repeated_keys:
                continue
            port_text = (
                f", remote_port={item['remote_port']}" if item["remote_port"] is not None else ""
            )
            add_event(
                "suspicious_connection",
                host,
                "Processes.Connections",
                (
                    f"Connection fact observed on host {host}: process={item['process_name']}, "
                    f"remote_address={item['remote_address']}{port_text}; "
                    "single connection is not sufficient for C2"
                ),
                "unknown",
                15,
            )

    return events


def build_remote_risk_context(
    decoded_commvectors: Any,
    enabled: bool = True,
) -> Dict[str, Any]:
    decoded = decoded_commvectors if isinstance(decoded_commvectors, list) else []
    if not enabled:
        return {
            "signal_present": False,
            "risk_level": "none",
            "max_reported_compromise": "none",
            "reporting_agents": [],
            "signaled_network_agents": [],
            "signal_count": 0,
            "limitations": REMOTE_RISK_LIMITATION,
        }

    risk_items = [item for item in decoded if isinstance(item, Mapping) and item.get("risk_signal")]
    reporting_agents = _unique_strings(item.get("sender_agent") for item in risk_items)
    signaled_network_agents = _unique_strings(
        agent
        for item in risk_items
        for agent in item.get("signal_agents", [])
        if isinstance(item.get("signal_agents"), list)
    )
    max_level = "none"
    for item in risk_items:
        level = str(item.get("compromise_level") or "none")
        if _REMOTE_COMPROMISE_RANK.get(level, 0) > _REMOTE_COMPROMISE_RANK.get(max_level, 0):
            max_level = level
    if max_level in {"user", "admin"}:
        risk_level = "high"
    elif max_level == "netscan_remote_exploit":
        risk_level = "medium"
    elif signaled_network_agents:
        risk_level = "low"
    else:
        risk_level = "none"
    return {
        "signal_present": bool(risk_items),
        "risk_level": risk_level,
        "max_reported_compromise": max_level,
        "reporting_agents": reporting_agents,
        "signaled_network_agents": signaled_network_agents,
        "signal_count": len(risk_items),
        "limitations": REMOTE_RISK_LIMITATION,
    }


def build_defender_visible_evidence(
    agent_name: str,
    observation: Any,
    last_action: str,
    original_action: str,
    record_metadata: Optional[Mapping[str, Any]] = None,
    step_idx: int = 0,
    local_events: Optional[List[Dict[str, Any]]] = None,
    historical_local_events: Optional[List[Dict[str, Any]]] = None,
    remote_risk_enabled: bool = True,
) -> Dict[str, Any]:
    """Produce current-agent evidence without simulator truth or peer observations."""
    obs = obs_to_dict(observation)
    current_events = (
        [dict(item) for item in local_events]
        if isinstance(local_events, list)
        else extract_local_events(obs, step_idx=step_idx)
    )
    history_events = (
        [dict(item) for item in historical_local_events]
        if isinstance(historical_local_events, list)
        else []
    )
    combined_events = [*current_events, *history_events]
    direct_activity = [
        str(item.get("evidence_text"))
        for item in combined_events
        if str(item.get("evidence_text") or "").strip()
    ]
    commvectors = decode_commvectors_for_agent(agent_name, obs.get("message", []))
    remote_risk = build_remote_risk_context(commvectors, enabled=remote_risk_enabled)
    metadata = record_metadata if isinstance(record_metadata, Mapping) else {}
    unknown_reason = _unknown_reason(combined_events, remote_risk)
    raw_visible_host_count = _raw_visible_host_count(obs)
    diagnostics = {
        "extractor": "deterministic_local_events_v1",
        "current_step_idx": int(step_idx),
        "current_local_event_count": len(current_events),
        "historical_local_event_count": len(history_events),
        "supported_stage_event_count": sum(
            1 for item in combined_events if item.get("suggested_stage") != "unknown"
        ),
        "ordinary_connection_fact_count": sum(
            1
            for item in current_events
            if item.get("event_type") == "suspicious_connection"
            and item.get("suggested_stage") == "unknown"
        ),
        "remote_reports_are_local_proof": False,
        "action_target_used_as_attack_evidence": False,
    }
    return {
        "current_agent": str(agent_name),
        "defended_subnets": AGENT_NETWORKS.get(str(agent_name), []),
        "mission_phase": _first_present_value(
            obs.get("phase"),
            obs.get("mission_phase"),
            metadata.get("mission_phase"),
            "unknown",
        ),
        "last_action": str(last_action or "unknown"),
        "last_action_status": str(obs.get("success", "unknown")),
        "original_action": str(original_action or "unknown"),
        "observation_source": str(
            metadata.get("observation_source") or "current_agent_observation"
        ),
        "observation_tick_id": metadata.get("observation_tick_id"),
        "episode": metadata.get("episode"),
        "step": metadata.get("step", step_idx),
        "raw_visible_host_count": raw_visible_host_count,
        "local_event_count": len(combined_events),
        "remote_signal_count": int(remote_risk["signal_count"]),
        "local_events": combined_events,
        "current_local_events": current_events,
        "historical_local_events": history_events,
        "direct_local_suspicious_activity": direct_activity,
        "decoded_commvectors": commvectors,
        "remote_risk_context": remote_risk,
        "evidence_extraction_diagnostics": diagnostics,
        "unknown_reason": unknown_reason,
        "action_target_note": (
            "original_action describes proposed defensive intent; it is not attack evidence"
        ),
        "evidence_boundary": (
            "current-agent local evidence and independent remote risk context only; "
            "no global state, red action truth, future data, or peer full observation"
        ),
    }


def build_kill_chain_evidence_payload(
    defender_visible_evidence: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build the single, de-duplicated evidence view sent to kill-chain LLM."""
    evidence = (
        dict(defender_visible_evidence)
        if isinstance(defender_visible_evidence, Mapping)
        else {}
    )
    episode = evidence.get("episode")
    events: List[Dict[str, Any]] = []
    seen = set()
    for field_name in (
        "current_local_events",
        "historical_local_events",
        "local_events",
    ):
        values = evidence.get(field_name)
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, Mapping):
                continue
            event = dict(value)
            key = (
                event.get("episode", episode),
                event.get("step_idx", evidence.get("step")),
                str(event.get("host") or ""),
                str(event.get("event_type") or ""),
                str(event.get("source_field") or ""),
                str(event.get("suggested_stage") or ""),
                str(event.get("evidence_text") or ""),
            )
            if key in seen:
                continue
            seen.add(key)
            events.append(event)

    event_groups = _compact_kill_chain_event_groups(events)
    represented_event_count = sum(
        int(event.get("event_count") or 1) for event in event_groups
    )
    aggregated_group_count = sum(
        1 for event in event_groups if int(event.get("event_count") or 1) > 1
    )

    remote_risk = evidence.get("remote_risk_context")
    diagnostics = evidence.get("evidence_extraction_diagnostics")
    return {
        "current_agent": evidence.get("current_agent"),
        "defended_subnets": list(evidence.get("defended_subnets") or []),
        "mission_phase": evidence.get("mission_phase"),
        "last_action": evidence.get("last_action"),
        "last_action_status": evidence.get("last_action_status"),
        "original_action": evidence.get("original_action"),
        "observation_source": evidence.get("observation_source"),
        "observation_tick_id": evidence.get("observation_tick_id"),
        "episode": episode,
        "step": evidence.get("step"),
        "raw_visible_host_count": evidence.get("raw_visible_host_count", 0),
        "local_event_count": len(events),
        "local_event_group_count": len(event_groups),
        "local_events_compacted": aggregated_group_count > 0,
        "remote_signal_count": evidence.get("remote_signal_count", 0),
        "local_events": event_groups,
        "event_compaction": {
            "original_event_count": len(events),
            "group_count": len(event_groups),
            "represented_event_count": represented_event_count,
            "aggregated_group_count": aggregated_group_count,
            "stage_group_omitted": False,
        },
        "remote_risk_context": (
            dict(remote_risk) if isinstance(remote_risk, Mapping) else {}
        ),
        "evidence_extraction_diagnostics": (
            dict(diagnostics) if isinstance(diagnostics, Mapping) else {}
        ),
        "unknown_reason": evidence.get("unknown_reason"),
        "action_target_note": evidence.get("action_target_note"),
        "evidence_boundary": evidence.get("evidence_boundary"),
    }


def _compact_kill_chain_event_groups(
    events: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    groups: Dict[tuple[Any, ...], List[Dict[str, Any]]] = {}
    for event in events:
        corroborated = _kill_chain_event_corroborated(event)
        key = (
            str(event.get("host") or ""),
            str(event.get("event_type") or ""),
            str(event.get("source_field") or ""),
            str(event.get("suggested_stage") or "unknown"),
            str(event.get("local_compromise_level") or "unknown"),
            corroborated,
        )
        groups.setdefault(key, []).append(event)

    compacted: List[Dict[str, Any]] = []
    for key, members in groups.items():
        if len(members) == 1:
            compacted.append(dict(members[0]))
            continue

        host, event_type, source_field, suggested_stage, compromise_level, corroborated = key
        representative = max(
            members,
            key=lambda item: (
                _event_int(item.get("confidence_cap")),
                _event_int(item.get("step_idx")),
                -_event_int(item.get("age_steps")),
            ),
        )
        confidence_cap = max(
            _event_int(item.get("confidence_cap")) for item in members
        )
        step_idx = max(_event_int(item.get("step_idx")) for item in members)
        ages = [_event_int(item.get("age_steps")) for item in members]
        if event_type == "suspicious_connection" and corroborated is False:
            evidence_text = (
                f"{len(members)} uncorroborated ordinary connection facts on {host}; "
                "they do not independently support command_and_control"
            )
        else:
            evidence_text = str(representative.get("evidence_text") or "")
        compacted.append(
            {
                "event_type": event_type,
                "host": host,
                "source_field": source_field,
                "evidence_text": evidence_text,
                "suggested_stage": suggested_stage,
                "confidence_cap": confidence_cap,
                "step_idx": step_idx,
                "age_steps": min(ages),
                "max_age_steps": max(ages),
                "local_compromise_level": compromise_level,
                "event_count": len(members),
                "corroborated": corroborated,
            }
        )

    return sorted(
        compacted,
        key=lambda event: (
            str(event.get("suggested_stage") or "unknown") == "unknown",
            -_event_int(event.get("confidence_cap")),
            _event_int(event.get("age_steps")),
            str(event.get("host") or ""),
            str(event.get("event_type") or ""),
            str(event.get("source_field") or ""),
        ),
    )


def _kill_chain_event_corroborated(event: Mapping[str, Any]) -> Optional[bool]:
    if str(event.get("event_type") or "") != "suspicious_connection":
        return None
    return str(event.get("suggested_stage") or "unknown") == "command_and_control"


def _event_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def build_defender_kill_chain_input(
    agent_name: str,
    observation: Any,
    last_action_str: str,
    action_obj: Any,
    max_hosts: int = 5,
) -> Dict[str, Any]:
    """Compatibility helper for scripts that record defender-visible inputs."""
    obs = obs_to_dict(observation)
    key = str(agent_name)
    return {
        "observations": {key: _compact_obs(obs, max_hosts=max_hosts)},
        "last_actions": {key: str(last_action_str)},
        "proposed_actions": {key: str(action_obj)},
        "input_source": "defender_observation_only",
    }


def format_defender_visible_evidence(evidence: Dict[str, Any]) -> str:
    subnets = evidence.get("defended_subnets") or []
    subnet_text = ", ".join(str(item) for item in subnets) if isinstance(subnets, list) else str(subnets)
    lines = [
        "# DEFENDER_VISIBLE_EVIDENCE",
        f"Current agent: {evidence.get('current_agent', 'unknown')} defends {subnet_text or 'unknown'}",
        f"Observation source: {evidence.get('observation_source', 'unknown')}",
        f"Observation tick: {evidence.get('observation_tick_id', 'unknown')}",
        f"Mission phase: {evidence.get('mission_phase', 'unknown')}",
        f"Last action: {evidence.get('last_action', 'unknown')}, status {evidence.get('last_action_status', 'unknown')}",
        f"Original action under review: {evidence.get('original_action', 'unknown')}",
        "Action target note: proposed action target is not attack evidence by itself",
        (
            "Diagnostics: "
            f"visible_hosts={evidence.get('raw_visible_host_count', 0)}, "
            f"local_events={evidence.get('local_event_count', 0)}, "
            f"remote_signals={evidence.get('remote_signal_count', 0)}, "
            f"unknown_reason={evidence.get('unknown_reason')}"
        ),
    ]
    local_events = evidence.get("local_events") or []
    if local_events:
        lines.append("Structured local events:")
        lines.extend(f"- {_format_local_event(item)}" for item in local_events[:12])
    else:
        lines.append("Structured local events: none")
    remote_risk = evidence.get("remote_risk_context") or {}
    lines.append(
        "Remote risk context: "
        f"present={str(bool(remote_risk.get('signal_present'))).lower()}, "
        f"risk={remote_risk.get('risk_level', 'none')}, "
        f"max_reported_compromise={remote_risk.get('max_reported_compromise', 'none')}, "
        f"reporters={remote_risk.get('reporting_agents', [])}, "
        f"signaled_network_agents={remote_risk.get('signaled_network_agents', [])}"
    )
    lines.append(f"Remote limitation: {REMOTE_RISK_LIMITATION}")
    lines.append(f"Evidence boundary: {evidence.get('evidence_boundary', 'unknown')}")
    return "\n".join(lines)


def decode_commvectors_for_agent(agent_name: str, commvectors: Any) -> List[Dict[str, Any]]:
    if not isinstance(commvectors, (list, tuple)):
        commvectors = []
    decoded: List[Dict[str, Any]] = []
    for position, sender_idx in enumerate(_agent_indices_for_messages(agent_name)):
        item = decode_commvector(commvectors[position] if position < len(commvectors) else [])
        if item["has_signal"]:
            item["sender_agent"] = f"blue_agent_{sender_idx}"
            decoded.append(item)
    return decoded


def decode_commvector(raw_vector: Any) -> Dict[str, Any]:
    bits = _normalize_commvector(raw_vector)
    compromise_code = (bits[5] << 1) | bits[6]
    signal_agents = [f"blue_agent_{idx}" for idx in range(5) if bits[idx]]
    compromise_level = COMPROMISE_LEVELS.get(compromise_code, "unknown")
    waiting = bool(bits[7])
    risk_signal = bool(signal_agents or compromise_level != "none")
    return {
        "vector": bits,
        "signal_agents": signal_agents,
        "compromise_level": compromise_level,
        "waiting": waiting,
        "risk_signal": risk_signal,
        "has_signal": bool(risk_signal or waiting),
    }


def _compact_obs(obs: Dict[str, Any], max_hosts: int = 5) -> Dict[str, Any]:
    compact: Dict[str, Any] = {}
    host_count = 0
    for key, value in obs.items():
        if not isinstance(value, dict):
            compact[key] = value
            continue
        lowered = str(value).lower()
        has_anomaly = any(
            marker in lowered
            for marker in ("exploit", "malicious", "unknown", "red", "escalat", "root", "suspicious")
        )
        if has_anomaly or host_count < max_hosts:
            compact[key] = value
            host_count += 1
    return compact


def _format_comm_vector_message(agent_name: str, commvectors: Any) -> List[str]:
    values = commvectors if isinstance(commvectors, (list, tuple)) else []
    lines = []
    for position, idx in enumerate(_agent_indices_for_messages(agent_name)):
        raw = values[position] if position < len(values) else []
        binary = [1 if value else 0 for value in raw] if isinstance(raw, (list, tuple)) else []
        lines.append(f"Commvector Blue Agent {idx} Message: {binary}")
    return lines


def _agent_indices_for_messages(agent_name: str) -> List[int]:
    try:
        agent_number = int(str(agent_name)[-1])
    except Exception:
        agent_number = -1
    return [idx for idx in range(5) if idx != agent_number]


def _normalize_commvector(raw_vector: Any) -> List[int]:
    bits = [1 if value else 0 for value in raw_vector[:8]] if isinstance(raw_vector, (list, tuple)) else []
    return bits + [0] * (8 - len(bits))


def _format_local_event(item: Any) -> str:
    if not isinstance(item, Mapping):
        return str(item)
    return (
        f"type={item.get('event_type', 'unknown')}, host={item.get('host', 'unknown')}, "
        f"source={item.get('source_field', 'unknown')}, "
        f"stage={item.get('suggested_stage', 'unknown')}, "
        f"confidence_cap={item.get('confidence_cap', 0)}, "
        f"age_steps={item.get('age_steps', 0)}, "
        f"evidence={item.get('evidence_text', 'unknown')}"
    )


def _format_suspicious_activity(observation: Dict[str, Any]) -> List[str]:
    return [
        str(item.get("evidence_text"))
        for item in extract_local_events(observation)
        if str(item.get("evidence_text") or "").strip()
    ]


def _unknown_reason(
    local_events: List[Dict[str, Any]],
    remote_risk_context: Mapping[str, Any],
) -> Optional[str]:
    if any(item.get("suggested_stage") != "unknown" for item in local_events):
        return None
    if local_events:
        return "ambiguous_local_evidence"
    if remote_risk_context.get("signal_present"):
        return "remote_signal_only"
    return "no_visible_evidence"


def _raw_visible_host_count(observation: Mapping[str, Any]) -> int:
    ignored = {"success", "action", "phase", "mission_phase", "message"}
    return sum(
        1 for key, value in observation.items() if key not in ignored and isinstance(value, Mapping)
    )


def _visible_host_name(key: str, value: Mapping[str, Any]) -> str:
    system_info = value.get("System info")
    if isinstance(system_info, Mapping):
        hostname = _first_present_value(
            system_info.get("Hostname"),
            system_info.get("hostname"),
        )
        if hostname:
            return str(hostname)
    return key


def _list_of_mappings(value: Any) -> List[Mapping[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _unique_strings(values: Any) -> List[str]:
    output: List[str] = []
    for value in values:
        if value in (None, ""):
            continue
        text = str(value)
        if text not in output:
            output.append(text)
    return output


def _sanitize_for_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer, np.floating, np.bool_)):
            return value.item()
    except Exception:
        pass
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="ignore")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _first_present_value(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return None
