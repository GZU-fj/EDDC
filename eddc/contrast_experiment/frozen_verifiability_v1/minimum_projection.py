"""Versioned CAGE observation adapter; never loads state tensors or a simulator."""
from copy import deepcopy
import re

from .projection import project_observation

VERSION = "native-visible-projection-v2"
HOST = re.compile(r"^[a-z][a-z0-9_]*_(?:host_\d+|router)$")


def last_action(frozen):
    # Observation action is exactly what the agent saw; preserve route text too.
    value = frozen.get("observation", {}).get("action")
    if isinstance(value, str) and value.strip():
        return value, "/observation/action"
    from .projection import parse_action, action_text
    value = frozen.get("last_action")
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    parsed = parse_action(value)
    return (action_text(parsed), "/last_action") if parsed else (None, "UNMAPPABLE")


def project(obs, step):
    if not isinstance(obs, dict):
        return {}, [], [], ["observation_not_object"]
    safe = deepcopy(obs)
    key_hosts = []
    # CAGE observations use hostname keys even in partial observations.
    # Do not infer host identity from an action target or another agent's state.
    for key, value in safe.items():
        if isinstance(value, dict) and HOST.fullmatch(key) and "System info" not in value:
            value["System info"] = {"Hostname": key}
            key_hosts.append(key)
    msg = safe.get("message")
    if isinstance(msg, list) and all(isinstance(bits, list) and len(bits) == 8
            and all(type(b) in (bool, int, float) and b in (0, 1) for b in bits) for bits in msg):
        safe["message"] = [[int(b) for b in bits] for bits in msg]
    clean, facts, refs, dropped = project_observation(safe, step)
    for ref in refs:
        for host in key_hosts:
            if ref["source_pointer"] == f"/observation/{host}/System info/Hostname":
                ref.update(source_pointer=f"/observation/{host}", binding_kind="hostname_object_key")
    for host in key_hosts:
        if host in clean:
            # A key identity is recorded separately; no invented raw field.
            clean[host].pop("System info", None)
    # Preserve formatter-visible connections (not inferred compromise labels).
    for host, value in clean.items():
        if not isinstance(value, dict):
            continue
        source = obs[host]
        for idx, proc in enumerate(source.get("Processes", [])):
            if not isinstance(proc, dict) or not isinstance(proc.get("Connections"), list):
                continue
            # project_observation skips non-object entries; use object index.
            clean_idx = sum(isinstance(x, dict) for x in source["Processes"][:idx])
            connections = []
            for conn in proc["Connections"]:
                if isinstance(conn, dict):
                    connections.append({k: v for k, v in conn.items()
                        if k in {"remote_address", "remote_port", "local_address", "local_port", "Transport Protocol"}
                        and type(v) in (str, int, float)})
            value["Processes"][clean_idx]["Connections"] = connections
    return clean, facts, refs, dropped


def qualification(context):
    """Independent checks: missing evidence, malformed data and unreached are distinct."""
    obs = context.get("observation")
    if not isinstance(obs, dict):
        return {"state": "UNKNOWN", "checks": {"communication": "NOT_REACHED", "files": "NOT_REACHED"}}
    msg = obs.get("message")
    comm = "MISSING" if msg is None else "VALID" if (
        isinstance(msg, list) and len(msg) == 4 and all(isinstance(x, list) and len(x) == 8
        and all(type(b) in (int, bool, float) and b in (0, 1) for b in x) for x in msg)) else "MALFORMED"
    files = "VALID"
    for value in obs.values():
        if not isinstance(value, dict):
            continue
        if "Files" in value and (not isinstance(value["Files"], list) or any(
                not isinstance(f, dict) or not isinstance(f.get("File Name"), str) for f in value["Files"])):
            files = "MISSING_OR_MALFORMED_FILE_NAME"
    return {"state": "APPLICABLE" if comm == files == "VALID" else "UNKNOWN",
            "checks": {"communication": comm, "files": files},
            "reason": None if comm == files == "VALID" else "required_visible_input_not_established"}
