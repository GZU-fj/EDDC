"""Full-F JSON projection. No tensor/model loading and no environment access."""
from __future__ import annotations

import re
from pathlib import Path

from .artifacts import file_hash, new_directory, read_jsonl, write_json, write_jsonl
from .contracts import ACTION_TARGETS, VERSION, digest, freeze_input


COLLECTIONS = {
    "Processes": {"PID": "process.pid", "process_name": "process.name",
                  "name": "process.name", "username": "process.username"},
    "Files": {"name": "file.name", "File Name": "file.name", "path": "file.path",
              "signed": "file.signed"},
    "Sessions": {"agent": "session.agent", "Type": "session.type", "username": "session.username"},
    "Interface": {"ip_address": "interface.ip", "Subnet": "interface.subnet"},
}


def parse_action(text):
    if not isinstance(text, str):
        return None
    match = re.fullmatch(r"\s*([A-Za-z]+)(?:\s+(?:(host|subnet):)?([^\s]+))?\s*", text)
    if not match or match[1] not in ACTION_TARGETS:
        return None
    target_type = ACTION_TARGETS[match[1]]
    if (target_type is None) != (match[3] is None):
        return None
    if match[2] is not None and match[2] != target_type:
        return None
    return {"type": match[1], "target_type": target_type, "target": match[3]}


def action_text(action):
    if action is None:
        return None
    return action["type"] + (f" {action['target_type']}:{action['target']}" if action["target"] else "")


def captured_final_action(captured):
    value = captured["pipeline_output"].get("final_action")
    if isinstance(value, dict) and set(value) == {"__repr__", "__type__"}:
        parsed = parse_action(value["__repr__"])
        if parsed is not None and parsed["type"] != value["__type__"]:
            raise ValueError("serialized action type/repr conflict")
    else:
        parsed = parse_action(value)
    token = captured.get("selected_y", {}).get("controller_action_token", {})
    normalized = parse_action(token.get("normalized_action"))
    if parsed is not None and normalized is not None and parsed != normalized:
        raise ValueError("captured final action disagrees with selected_y")
    return parsed if parsed is not None else normalized


def project_observation(obs, step):
    """Whitelist both field names and scalar shapes; keep per-entry grouping.

    Raw keys do not become host identities unless System info.Hostname agrees.
    Connections/global objects omitted from this v1 projection are disclosed.
    """
    clean, facts, refs, dropped = {}, [], [], []
    if not isinstance(obs, dict):
        return clean, facts, refs, ["observation_not_object"]

    def fact(entity, predicate, value, pointer):
        facts.append({"entity": entity, "predicate": predicate, "value": value, "observed_step": step})
        refs.append({"fact_index": len(facts) - 1, "source_pointer": pointer, "value_hash": digest(value)})

    for key in ("success", "phase"):
        value = obs.get(key)
        if type(value) in (str, int, bool, float):
            clean[key] = value
            fact("observation", "observation.status" if key == "success" else "observation.mission_phase",
                 value, f"/observation/{key}")
    messages = obs.get("message")
    if isinstance(messages, list) and all(
        isinstance(bits, list) and len(bits) == 8
        and all(type(b) in (bool, int) and b in (0, 1) for b in bits) for bits in messages
    ):
        clean["message"] = [[int(b) for b in bits] for bits in messages]
        for i, bits in enumerate(clean["message"]):
            fact(f"received_message_{i}", "communication.bits", bits, f"/observation/message/{i}")
    for key, host in obs.items():
        if key in {"success", "phase", "message", "action"}:
            continue
        if not isinstance(host, dict):
            dropped.append(key)
            continue
        hostname = host.get("System info", {}).get("Hostname") if isinstance(host.get("System info"), dict) else None
        if not isinstance(hostname, str) or hostname != key:
            dropped.append(f"{key}:host_identity_not_proven")
            continue
        escaped = key.replace("~", "~0").replace("/", "~1")
        native = {"System info": {"Hostname": hostname}}
        fact(hostname, "host.hostname", hostname, f"/observation/{escaped}/System info/Hostname")
        for collection, fields in COLLECTIONS.items():
            entries = host.get(collection)
            if not isinstance(entries, list):
                continue
            native[collection] = []
            for i, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    continue
                kept = {}
                for name, predicate in fields.items():
                    value = entry.get(name)
                    if name not in entry or type(value) not in (str, int, bool, float):
                        continue
                    kept[name] = value
                    fact(hostname, predicate, value, f"/observation/{escaped}/{collection}/{i}/{name}")
                # Author formatter reads File Name without a guard. Do not
                # invent it from a different field; report adapter ineligibility.
                native[collection].append(kept)
        clean[key] = native
        dropped.extend(f"{key}/{field}" for field in host if field not in set(COLLECTIONS) | {"System info"})
    return clean, facts, refs, dropped


def prepare_fullf(source: Path, output: Path, *, namespace: str, projector=None,
                  projection_version="legacy-v1"):
    """Generate a new full-universe panel, with separate audit/native stores."""
    source = source.resolve()
    if not namespace.strip():
        raise ValueError("explicit shared episode namespace required")
    inputs_path = source / "frozen_f_inputs.jsonl"
    result_path = source / "frozen_f_results.jsonl"
    map_path = source / "action_id_map.json"
    import json
    mappings = json.loads(map_path.read_text(encoding="utf-8"))["agents"]
    raw_rows = read_jsonl(inputs_path)
    raw_results = read_jsonl(result_path)
    native_by_id = {}
    for item in raw_results:
        key = item["capture_record_id"]
        if key in native_by_id:
            raise ValueError("duplicate captured result")
        native_by_id[key] = item
    file_identity = file_hash(inputs_path)
    rows, contexts, audit, native, seen = [], [], [], [], set()
    sidecar_hashes = {}
    for raw in raw_rows:
        key = raw["capture_record_id"]
        if key in seen:
            raise ValueError("duplicate capture input")
        seen.add(key)
        frozen = raw["frozen_f_input"]
        if raw["input_hash"] != digest(frozen):
            raise ValueError("captured input hash mismatch")
        if frozen["agent_name"] != raw["agent"] or frozen["step_idx"] != raw["step"]:
            raise ValueError("capture agent/time mismatch")
        agent, step = raw["agent"], raw["step"]
        obs, facts, pointers, dropped = (projector or project_observation)(frozen.get("observation"), step)
        amap = mappings.get(agent, {})
        if sorted(int(k) for k in amap) != list(range(len(amap))):
            raise ValueError("action map must have contiguous integer IDs")
        catalog = [parse_action(amap[str(i)]) for i in range(len(amap))]
        body = {
            "schema_version": VERSION, "sample_id": digest([file_identity, key]),
            "episode_id": digest([namespace, str(raw["episode"])]), "agent_id": agent,
            "decision_step": step, "visible": {"facts": facts, "history": []},
            "proposed_action": parse_action(frozen.get("proposed_action", {}).get("normalized_action")),
            "action_catalog": catalog, "action_mask": None,
            "projection_status": "VALID" if facts else "NOT_MEASURED",
            "projection_reason": None if facts else "no_projectable_visible_facts",
        }
        row = freeze_input(body)
        rows.append(row)
        context = {"sample_id": row["sample_id"], "input_hash": row["input_hash"],
                   "observation": obs, "last_action": action_text(parse_action(frozen.get("last_action"))),
                   "history_policy": "current_observation_and_recorded_last_action_only"}
        if projection_version == "native-visible-projection-v2":
            from .minimum_projection import last_action
            context["last_action"], context["last_action_source"] = last_action(frozen)
        context["context_hash"] = digest(context)
        contexts.append(context)
        actor_ref = frozen.get("actor_state_ref")
        actor_hash = None
        if isinstance(actor_ref, dict) and isinstance(actor_ref.get("file"), str):
            actor_path = (source / actor_ref["file"]).resolve()
            if source in actor_path.parents and actor_path.is_file():
                if str(actor_path) not in sidecar_hashes:
                    sidecar_hashes[str(actor_path)] = file_hash(actor_path)
                actor_hash = sidecar_hashes[str(actor_path)]
        audit.append({
            "sample_id": row["sample_id"], "input_hash": row["input_hash"], "episode_id": row["episode_id"],
            "source_episode": raw["episode"], "episode_namespace": namespace,
            "capture_record_id": key, "source_key": raw["source_key"], "source_sha256": file_identity,
            "source_path": str(inputs_path), "capture_input_hash": raw["input_hash"],
            "fact_sources": pointers, "dropped_paths": dropped,
            "context_hash": context["context_hash"], "actor_state_ref": frozen.get("actor_state_ref"),
            "actor_state_sha256": actor_hash,
            "proposed_action_id": frozen.get("proposed_action", {}).get("action_id"),
            "action_map_hash": digest(amap), "mask_status": "NOT_MEASURED_tensor_sidecar_not_loaded",
            "unmappable_action_ids": [i for i, action in enumerate(catalog) if action is None],
            "information_boundary": "EDDC_original_output_had_richer_pipeline_history; retrospective_evidence_projection",
        })
        captured = native_by_id.get(key)
        if captured and captured.get("status") == "CAPTURED" and captured.get("output_hash") != digest(captured["pipeline_output"]):
            raise ValueError("captured output hash mismatch")
        native.append({"sample_id": row["sample_id"], "input_hash": row["input_hash"], "captured_result": captured})
    if set(native_by_id) - seen:
        raise ValueError("orphan captured results")
    root = new_directory(output, protected_inputs=[source])
    write_jsonl(root / "inputs.jsonl", rows)
    write_jsonl(root / "contexts.jsonl", contexts)
    (root / "audit").mkdir()
    write_jsonl(root / "audit" / "sources.jsonl", audit)
    (root / "native").mkdir()
    write_jsonl(root / "native" / "eddc.jsonl", native)
    episodes = sorted({a["source_episode"] for a in audit})
    if len(episodes) < 3:
        raise ValueError("need at least three episodes; incomplete output retained")
    # Fixed chronological split, never outcome-based. All five historical
    # episodes have been viewed: the example explicitly remains retrospective.
    ids = {a["source_episode"]: a["episode_id"] for a in audit}
    write_json(root / "assignment.json", {"train": [ids[e] for e in episodes[:-2]],
               "dev": [ids[episodes[-2]]], "evaluation": [ids[episodes[-1]]], "retrospective": True})
    files = {str(p.relative_to(root)): file_hash(p) for p in root.rglob("*.json*")}
    write_json(root / "panel_manifest.json", {"schema_version": VERSION, "files": files,
               "count": len(rows), "source_hashes": {"inputs": file_identity, "results": file_hash(result_path),
               "action_map": file_hash(map_path)}, "episode_namespace": namespace,
               "status": "PREPARED_ONLY", **({"projection_version": projection_version} if projection_version != "legacy-v1" else {}),
               "environment_snapshot": False, "model_calls": 0})


def load_panel(root: Path):
    import json
    from .contracts import validate_input
    manifest = json.loads((root / "panel_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if root.resolve() not in path.parents or file_hash(path) != expected:
            raise ValueError("panel asset path/hash mismatch")
    rows = read_jsonl(root / "inputs.jsonl")
    for row in rows:
        validate_input(row)
    context_rows = read_jsonl(root / "contexts.jsonl")
    source_rows = read_jsonl(root / "audit" / "sources.jsonl")
    contexts = {r["sample_id"]: r for r in context_rows}
    sources = {r["sample_id"]: r for r in source_rows}
    ids = {r["sample_id"] for r in rows}
    if (len(ids) != len(rows) or set(contexts) != ids or set(sources) != ids
            or len(context_rows) != len(contexts) or len(source_rows) != len(sources)):
        raise ValueError("panel IDs mismatch")
    for row in rows:
        c, a = contexts[row["sample_id"]], sources[row["sample_id"]]
        if c["input_hash"] != row["input_hash"] or a["input_hash"] != row["input_hash"]:
            raise ValueError("panel binding mismatch")
        if c["context_hash"] != digest({k: v for k, v in c.items() if k != "context_hash"}):
            raise ValueError("context hash mismatch")
    return rows, contexts, sources, manifest
