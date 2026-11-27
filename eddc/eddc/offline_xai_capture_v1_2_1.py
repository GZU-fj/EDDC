"""Additive capture support for replayable EDDC v1.2.1 inputs.

The module wraps an existing ``EDDCPipeline`` instance.  It does not change
the pipeline, its prompts, backend, action semantics, or action application.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from types import MethodType
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence


CAPTURE_VERSION = "offline-xai-fullf-capture-v1.0.1"
INPUT_SCHEMA = "offline-xai-fullf-input-v1"
RESULT_SCHEMA = "offline-xai-fullf-result-v1"
MANIFEST_SCHEMA = "offline-xai-fullf-capture-manifest-v1"


def canonical_json(value: Any) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "detach"):
        try:
            value = value.detach().cpu()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _jsonable(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except Exception:
            pass
    return {"__type__": type(value).__name__, "__repr__": str(value)}


def _to_cpu(value: Any) -> Any:
    if hasattr(value, "detach"):
        try:
            return value.detach().cpu()
        except Exception:
            pass
    if isinstance(value, Mapping):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    return value


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical_json(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _normalized_action(pipeline: Any, action: Any) -> str:
    try:
        from .common import action_to_str

        return action_to_str(action)
    except Exception:
        return str(action)


def _action_mask(environment: Any, agent_name: str) -> Any:
    graph = getattr(environment, "graph_wrapper", None)
    if graph is None:
        return None
    method = getattr(graph, "action_mask", None)
    if callable(method):
        try:
            return _to_cpu(method(agent_name))
        except Exception:
            pass
    action_space = getattr(graph, "_action_space", None)
    if isinstance(action_space, Mapping):
        agent_space = action_space.get(agent_name)
        if isinstance(agent_space, Mapping) and "mask" in agent_space:
            return _to_cpu(agent_space["mask"])
    return None


def _action_map(environment: Any, agent_name: str, size: int) -> Dict[str, str]:
    graph = getattr(environment, "graph_wrapper", None)
    translator = getattr(graph, "action_translator", None)
    if not callable(translator):
        return {}
    output: Dict[str, str] = {}
    for action_id in range(max(0, int(size))):
        try:
            output[str(action_id)] = str(translator(agent_name, action_id))
        except Exception as exc:
            output[str(action_id)] = f"ERROR:{type(exc).__name__}:{exc}"
    return output


def selected_y(result: Any, proposed_action_id: Any = None) -> Dict[str, Any]:
    payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
    decision_row = {
        "control_decision": payload.get("control_decision") or payload.get("decision"),
        "execution_disposition": payload.get("execution_disposition"),
        "recommended_action": payload.get("final_action"),
        "proposed_action_id": proposed_action_id,
    }
    try:
        from .offline_xai_v1_2_1 import y_from_decision

        return y_from_decision(decision_row)
    except Exception:
        return decision_row


class FullFCaptureWriter:
    """Append-only writer with one tensor sidecar per episode invocation."""

    def __init__(
        self,
        output_dir: Path,
        identity: Mapping[str, Any],
        *,
        resume: bool = False,
        sidecar_saver: Optional[Callable[[Path, Mapping[str, Any]], None]] = None,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.identity = _jsonable(identity)
        self.identity_hash = canonical_hash(self.identity)
        self.invocation_id = uuid.uuid4().hex
        self.inputs_path = self.output_dir / "frozen_f_inputs.jsonl"
        self.results_path = self.output_dir / "frozen_f_results.jsonl"
        self.events_path = self.output_dir / "capture_events.jsonl"
        self.manifest_path = self.output_dir / "capture_manifest.json"
        self.action_map_path = self.output_dir / "action_id_map.json"
        self.sidecar_dir = self.output_dir / "state_sidecars"
        self.sidecar_dir.mkdir(exist_ok=True)
        self._sidecar_saver = sidecar_saver or self._torch_save
        self._episode_payloads: Dict[int, Dict[str, Any]] = {}
        self._action_maps: Dict[str, Dict[str, str]] = {}
        if self.action_map_path.exists():
            existing_maps = json.loads(self.action_map_path.read_text(encoding="utf-8"))
            self._action_maps = {
                str(agent): {str(key): str(item) for key, item in value.items()}
                for agent, value in (existing_maps.get("agents") or {}).items()
            }
        self._input_ids = self._existing_ids(self.inputs_path)
        self._result_ids = self._existing_ids(self.results_path)

        if self.manifest_path.exists():
            previous = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not resume:
                raise ValueError("capture_manifest.json already exists; use --resume or a new output directory")
            if previous.get("identity_hash") != self.identity_hash:
                raise ValueError("capture identity mismatch; refusing resume")
        elif resume:
            raise ValueError("--resume requires capture_manifest.json")

        self._write_manifest("running")
        self.event("invocation_started", {"resume": bool(resume)})

    @staticmethod
    def _existing_ids(path: Path) -> set[str]:
        output: set[str] = set()
        if not path.exists():
            return output
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if row.get("capture_record_id"):
                        output.add(str(row["capture_record_id"]))
        return output

    @staticmethod
    def _torch_save(path: Path, payload: Mapping[str, Any]) -> None:
        try:
            import torch
        except Exception as exc:
            raise RuntimeError("torch is required to write state_sidecars") from exc
        temporary = path.with_name(path.name + ".tmp")
        torch.save(dict(payload), temporary)
        os.replace(temporary, path)

    def _write_manifest(self, status: str, **extra: Any) -> None:
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "capture_version": CAPTURE_VERSION,
            "status": status,
            "identity": self.identity,
            "identity_hash": self.identity_hash,
            "current_invocation_id": self.invocation_id,
            "files": {
                "inputs": self.inputs_path.name,
                "results": self.results_path.name,
                "events": self.events_path.name,
                "action_map": self.action_map_path.name,
                "state_sidecars": self.sidecar_dir.name,
            },
            **_jsonable(extra),
        }
        _write_json_atomic(self.manifest_path, manifest)

    def event(self, name: str, payload: Optional[Mapping[str, Any]] = None) -> None:
        _append_jsonl(self.events_path, {
            "schema_version": "offline-xai-fullf-capture-event-v1",
            "event": str(name),
            "invocation_id": self.invocation_id,
            "timestamp_unix": time.time(),
            **_jsonable(payload or {}),
        })

    def add_input(self, row: Mapping[str, Any], sidecar: Mapping[str, Any]) -> None:
        record_id = str(row["capture_record_id"])
        if record_id in self._input_ids:
            raise ValueError(f"duplicate capture input id: {record_id}")
        _append_jsonl(self.inputs_path, row)
        self._input_ids.add(record_id)
        episode = int(row["episode"])
        self._episode_payloads.setdefault(episode, {})[record_id] = _to_cpu(sidecar)

    def add_result(self, row: Mapping[str, Any]) -> None:
        record_id = str(row["capture_record_id"])
        if record_id in self._result_ids:
            raise ValueError(f"duplicate capture result id: {record_id}")
        _append_jsonl(self.results_path, row)
        self._result_ids.add(record_id)

    def register_action_map(self, agent_name: str, value: Mapping[str, str]) -> str:
        normalized = {str(key): str(item) for key, item in value.items()}
        previous = self._action_maps.get(str(agent_name))
        if previous is not None and previous != normalized:
            raise ValueError(f"action map changed within run for {agent_name}")
        if previous is not None:
            return canonical_hash(previous)
        self._action_maps[str(agent_name)] = normalized
        _write_json_atomic(self.action_map_path, {
            "schema_version": "offline-xai-action-map-v1",
            "agents": self._action_maps,
        })
        return canonical_hash(normalized)

    def flush_episode(self, episode: int) -> Optional[Path]:
        payload = self._episode_payloads.pop(int(episode), None)
        if payload is None:
            return None
        path = self.sidecar_dir / f"episode_{int(episode):03d}_{self.invocation_id}.pt"
        self._sidecar_saver(path, payload)
        self.event("episode_sidecar_saved", {
            "episode": int(episode),
            "path": path.relative_to(self.output_dir).as_posix(),
            "records": len(payload),
            "sha256": sha256_file(path),
        })
        return path

    def finalize(self, status: str, **extra: Any) -> None:
        if self._episode_payloads:
            self.event("uncommitted_episode_payloads", {
                "episodes": sorted(self._episode_payloads),
                "reason": "episode_not_checkpointed",
            })
        self.event("invocation_finished", {"status": status})
        self._write_manifest(status, **extra)


class FullFCapturePipeline:
    """Transparent pipeline proxy that records the exact pre-call state."""

    def __init__(self, pipeline: Any, writer: FullFCaptureWriter, *, base_seed: int) -> None:
        self._pipeline = pipeline
        self._writer = writer
        self._base_seed = int(base_seed)
        self._external_trace_callback: Optional[Callable[[Dict[str, Any]], None]] = None
        self._current_trace: list[Dict[str, Any]] = []
        self._current_episode: Optional[int] = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pipeline, name)

    def set_trace_callback(self, callback: Optional[Callable[[Dict[str, Any]], None]]) -> None:
        self._external_trace_callback = callback
        self._pipeline.set_trace_callback(self._capture_trace)

    def _capture_trace(self, event: Dict[str, Any]) -> None:
        copied = copy.deepcopy(event)
        self._current_trace.append(copied)
        if self._external_trace_callback is not None:
            self._external_trace_callback(copied)

    def start_episode(self) -> None:
        self._current_episode = None
        self._pipeline.start_episode()

    def record_episode_reward(self, reward: float) -> None:
        if self._current_episode is not None:
            self._writer.flush_episode(self._current_episode)
        self._pipeline.record_episode_reward(reward)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        names = (
            "agent_name", "observation", "last_action_str", "action_obj", "reason",
            "wrapped_cyborg", "actions", "kill_chain_input", "env_for_bg",
            "env_for_names", "submission", "obs_pair", "step_idx", "record_metadata",
        )
        values = dict(zip(names, args))
        values.update(kwargs)
        agent = str(values.get("agent_name"))
        step = int(values.get("step_idx") or 0)
        metadata = copy.deepcopy(values.get("record_metadata") or {})
        episode = int(metadata.get("episode", 0))
        self._current_episode = episode
        source_key = f"episode={episode};step={step};agent={agent}"
        capture_record_id = f"{self._writer.invocation_id}:{source_key}"
        normalized_action = _normalized_action(self._pipeline, values.get("action_obj"))
        proposed_action_id = metadata.get("action_id")
        graph_state = copy.deepcopy(metadata.get("policy_graph_tracker"))
        policy_metadata = {
            key: copy.deepcopy(value)
            for key, value in metadata.items()
            if key != "policy_graph_tracker"
        }
        pipeline_state = {
            "local_evidence_history": copy.deepcopy(
                getattr(self._pipeline, "_local_evidence_history", {})
            ),
            "defender_visible_host_profiles": copy.deepcopy(
                getattr(self._pipeline, "_defender_visible_host_profiles", {})
            ),
        }
        environment = values.get("env_for_bg")
        mask = _action_mask(environment, agent)
        submission = values.get("submission")
        runtime_agent = None
        if submission is not None:
            runtime_agent = getattr(submission, "AGENTS", {}).get(agent)
        actor_capture = copy.deepcopy(
            getattr(runtime_agent, "_offline_xai_actor_capture", {})
        )
        probabilities = actor_capture.get("action_probs")
        action_count = len(_jsonable(probabilities) or []) if probabilities is not None else 0
        if mask is not None:
            action_count = max(action_count, len(_jsonable(mask)))
        action_map = _action_map(environment, agent, action_count)
        action_map_hash = self._writer.register_action_map(agent, action_map)
        try:
            candidate_actions = self._pipeline.action_semantics.alternatives_for_prompt(
                normalized_action
            )
        except Exception:
            candidate_actions = []

        state_ref = {
            "file": f"state_sidecars/episode_{episode:03d}_{self._writer.invocation_id}.pt",
            "key": capture_record_id,
        }
        f_input = {
            "agent_name": agent,
            "observation": copy.deepcopy(values.get("observation")),
            "last_action": values.get("last_action_str"),
            "proposed_action": {
                "action_id": proposed_action_id,
                "action_text": str(values.get("action_obj")),
                "normalized_action": normalized_action,
            },
            "reason": values.get("reason"),
            "step_idx": step,
            "record_metadata": metadata,
            "policy_metadata": policy_metadata,
            "policy_graph_state": graph_state,
            "pipeline_state": pipeline_state,
            "candidate_actions": copy.deepcopy(candidate_actions),
            "actor_state_ref": state_ref,
            "action_map_hash": action_map_hash,
        }
        required = {
            "observation": bool(f_input["observation"]),
            "proposed_action": bool(normalized_action),
            "record_metadata": isinstance(metadata, dict),
            "policy_graph_state": isinstance(graph_state, (dict, list)),
            "pipeline_state": all(
                isinstance(pipeline_state.get(key), dict)
                for key in ("local_evidence_history", "defender_visible_host_profiles")
            ),
            "model_input": bool(actor_capture.get("model_input_available")),
            "action_mask": mask is not None,
            "action_probs": probabilities is not None,
            "action_map": bool(action_map),
        }
        input_row = {
            "schema_version": INPUT_SCHEMA,
            "capture_version": CAPTURE_VERSION,
            "capture_record_id": capture_record_id,
            "source_key": source_key,
            "invocation_id": self._writer.invocation_id,
            "run_identity_hash": self._writer.identity_hash,
            "episode": episode,
            "episode_seed": self._base_seed + episode,
            "step": step,
            "agent": agent,
            "required_field_status": required,
            "input_completeness": "COMPLETE" if all(required.values()) else "PARTIAL",
            "frozen_f_input": f_input,
            "input_hash": canonical_hash(f_input),
        }
        sidecar = {
            "model_input": actor_capture.get("model_input", values.get("obs_pair")),
            "action_space": actor_capture.get("action_space"),
            "action_mask": mask,
            "action_probs": probabilities,
            "selected_action_prob": actor_capture.get("selected_action_prob"),
            "same_forward_capture": actor_capture.get("same_forward_capture", False),
        }
        self._writer.add_input(input_row, sidecar)

        self._current_trace = []
        started = time.perf_counter()
        try:
            result = self._pipeline.run(*args, **kwargs)
        except Exception as exc:
            self._writer.add_result({
                "schema_version": RESULT_SCHEMA,
                "capture_record_id": capture_record_id,
                "source_key": source_key,
                "status": "FAILED_PIPELINE",
                "exception": f"{type(exc).__name__}:{exc}",
                "trace": self._current_trace,
                "latency_sec": time.perf_counter() - started,
            })
            raise

        payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
        result_row = {
            "schema_version": RESULT_SCHEMA,
            "capture_record_id": capture_record_id,
            "source_key": source_key,
            "status": "CAPTURED",
            "selected_y": selected_y(result, proposed_action_id),
            "pipeline_output": payload,
            "trace": self._current_trace,
            "latency_sec": time.perf_counter() - started,
        }
        result_row["output_hash"] = canonical_hash(result_row["pipeline_output"])
        self._writer.add_result(result_row)
        return result


def install_same_forward_actor_capture(base_instrument: Callable[..., bool]) -> Callable[..., bool]:
    """Return an instrumentation wrapper that observes the same actor forward."""

    def instrument(agent: Any, **kwargs: Any) -> bool:
        installed = bool(base_instrument(agent, **kwargs))
        if not installed or getattr(agent, "_offline_xai_capture_instrumented", False):
            return installed
        original_get_action = agent.get_action

        def captured_get_action(self: Any, obs: Any, *args: Any) -> Any:
            captured: Dict[str, Any] = {
                "model_input": _to_cpu(obs),
                "model_input_available": obs is not None,
                "action_space": _to_cpu(args[0]) if args else None,
                "same_forward_capture": False,
            }
            forward_outputs: list[Any] = []
            actor = getattr(self, "actor", None)
            hook = None
            register = getattr(actor, "register_forward_hook", None)
            if callable(register):
                hook = register(lambda _module, _inputs, output: forward_outputs.append(output))
            try:
                action = original_get_action(obs, *args)
            finally:
                if hook is not None:
                    hook.remove()
            if forward_outputs:
                distribution = forward_outputs[-1]
                probs = getattr(distribution, "probs", None)
                captured["action_probs"] = _to_cpu(probs)
                captured["same_forward_capture"] = probs is not None
            metadata = getattr(self, "last_policy_metadata", None)
            if isinstance(metadata, Mapping):
                captured["selected_action_prob"] = metadata.get("selected_action_prob")
                captured["selected_action_id"] = metadata.get("action_id")
            self._offline_xai_actor_capture = captured
            return action

        agent.get_action = MethodType(captured_get_action, agent)
        agent._offline_xai_capture_instrumented = True
        return True

    return instrument


class ScriptedBackend:
    """Offline backend that replays captured raw responses and checks prompts."""

    backend_type = "scripted_replay"
    model_name = "recorded-response"

    def __init__(self, attempts: Sequence[Mapping[str, Any]]) -> None:
        self._attempts = [copy.deepcopy(dict(row)) for row in attempts]
        self._index = 0
        self.last_response_metadata: Dict[str, Any] = {}

    def generate(self, messages: Sequence[Mapping[str, Any]]) -> str:
        if self._index >= len(self._attempts):
            raise RuntimeError("scripted replay exhausted")
        row = self._attempts[self._index]
        self._index += 1
        expected = row.get("messages")
        if expected is not None and canonical_hash(messages) != canonical_hash(expected):
            raise RuntimeError("scripted replay prompt mismatch")
        self.last_response_metadata = copy.deepcopy(row.get("response_metadata") or {})
        raw = row.get("raw_output")
        if not isinstance(raw, str):
            raise RuntimeError("scripted replay raw_output missing")
        return raw

    @property
    def consumed(self) -> int:
        return self._index

    @property
    def total(self) -> int:
        return len(self._attempts)


def restore_pipeline_state(pipeline: Any, state: Mapping[str, Any]) -> None:
    history = copy.deepcopy(state.get("local_evidence_history") or {})
    normalized: Dict[str, Dict[int, Any]] = {}
    for agent, by_step in history.items():
        if isinstance(by_step, Mapping):
            normalized[str(agent)] = {int(step): events for step, events in by_step.items()}
    pipeline._local_evidence_history = normalized
    pipeline._defender_visible_host_profiles = copy.deepcopy(
        state.get("defender_visible_host_profiles") or {}
    )


def replay_record(
    input_row: Mapping[str, Any],
    result_row: Mapping[str, Any],
    pipeline_factory: Callable[[ScriptedBackend], Any],
) -> Dict[str, Any]:
    attempts = [row for row in result_row.get("trace", []) if row.get("raw_output") is not None]
    backend = ScriptedBackend(attempts)
    pipeline = pipeline_factory(backend)
    frozen = copy.deepcopy(input_row["frozen_f_input"])
    restore_pipeline_state(pipeline, frozen.get("pipeline_state") or {})
    proposed = frozen.get("proposed_action") or {}
    metadata = copy.deepcopy(frozen.get("record_metadata") or {})
    result = pipeline.run(
        agent_name=str(input_row["agent"]),
        observation=frozen.get("observation"),
        last_action_str=str(frozen.get("last_action") or "NA"),
        action_obj=proposed.get("normalized_action") or proposed.get("action_text"),
        reason=str(frozen.get("reason") or "NA"),
        step_idx=int(input_row["step"]),
        record_metadata=metadata,
    )
    observed_y = selected_y(result, proposed.get("action_id"))
    expected_y = result_row.get("selected_y")
    passed = observed_y == expected_y and backend.consumed == backend.total
    return {
        "capture_record_id": input_row["capture_record_id"],
        "status": "PASS" if passed else "FAIL",
        "observed_y": observed_y,
        "expected_y": expected_y,
        "scripted_attempts_consumed": backend.consumed,
        "scripted_attempts_total": backend.total,
    }


def read_jsonl(path: Path) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"expected object in {path}:{line_number}")
            rows.append(value)
    return rows


def validate_capture(
    run_dir: Path,
    *,
    expected_episodes: int,
    expected_steps: int,
    base_seed: int,
    replay_rows: Optional[Iterable[Mapping[str, Any]]] = None,
    sidecar_loader: Optional[Callable[[Path], Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    manifest = json.loads((run_dir / "capture_manifest.json").read_text(encoding="utf-8"))
    online_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    inputs = read_jsonl(run_dir / "frozen_f_inputs.jsonl")
    results = read_jsonl(run_dir / "frozen_f_results.jsonl")
    action_trace_path = run_dir / "action_execution_trace.jsonl"
    action_trace = read_jsonl(action_trace_path) if action_trace_path.is_file() else []
    result_by_id = {str(row.get("capture_record_id")): row for row in results}
    duplicate_inputs = len(inputs) - len({str(row.get("capture_record_id")) for row in inputs})
    duplicate_results = len(results) - len(result_by_id)
    canonical_by_source: Dict[str, Mapping[str, Any]] = {}
    missing_source_keys = []
    for row in inputs:
        source_key = str(row.get("source_key") or "")
        if not source_key:
            missing_source_keys.append(str(row.get("capture_record_id")))
            continue
        # Append-only resume may preserve an interrupted invocation.  The last
        # row for a source key is the completed replacement considered here.
        canonical_by_source[source_key] = row
    canonical_inputs = list(canonical_by_source.values())
    missing_results = [
        str(row["capture_record_id"])
        for row in canonical_inputs
        if str(row["capture_record_id"]) not in result_by_id
    ]
    replay_by_id = {
        str(row.get("capture_record_id")): row for row in (replay_rows or [])
    }
    completed = int(online_manifest.get("completed_episodes") or 0)
    episode_seeds = sorted({int(row["episode_seed"]) for row in canonical_inputs})
    complete_inputs = sum(
        1 for row in canonical_inputs if row.get("input_completeness") == "COMPLETE"
    )
    replay_pass = sum(
        1
        for row in canonical_inputs
        if replay_by_id.get(str(row.get("capture_record_id")), {}).get("status") == "PASS"
    )
    missing_sidecars = []
    missing_sidecar_keys = []
    sidecar_validation_error = None
    if sidecar_loader is None:
        try:
            import torch

            def load_torch_sidecar(path: Path) -> Mapping[str, Any]:
                try:
                    return torch.load(path, map_location="cpu", weights_only=False)
                except TypeError:
                    return torch.load(path, map_location="cpu")

            sidecar_loader = load_torch_sidecar
        except Exception as exc:
            sidecar_validation_error = f"{type(exc).__name__}:{exc}"
    sidecar_cache: Dict[str, Mapping[str, Any]] = {}
    for row in canonical_inputs:
        state_ref = (row.get("frozen_f_input") or {}).get("actor_state_ref") or {}
        relative = state_ref.get("file") if isinstance(state_ref, Mapping) else None
        sidecar_path = run_dir / str(relative) if relative else None
        if sidecar_path is None or not sidecar_path.is_file():
            missing_sidecars.append(str(row.get("capture_record_id")))
            continue
        if sidecar_loader is None:
            continue
        relative_text = str(relative)
        try:
            if relative_text not in sidecar_cache:
                loaded = sidecar_loader(sidecar_path)
                if not isinstance(loaded, Mapping):
                    raise TypeError("sidecar root is not a mapping")
                sidecar_cache[relative_text] = loaded
            if str(state_ref.get("key")) not in sidecar_cache[relative_text]:
                missing_sidecar_keys.append(str(row.get("capture_record_id")))
        except Exception as exc:
            sidecar_validation_error = f"{type(exc).__name__}:{exc}"
            missing_sidecar_keys.append(str(row.get("capture_record_id")))
    trace_counts: Dict[str, int] = {}
    for row in action_trace:
        try:
            source_key = (
                f"episode={int(row['episode'])};step={int(row['step'])};"
                f"agent={row['agent']}"
            )
        except (KeyError, TypeError, ValueError):
            continue
        trace_counts[source_key] = trace_counts.get(source_key, 0) + 1
    missing_action_trace = [
        source_key for source_key in canonical_by_source if trace_counts.get(source_key, 0) == 0
    ]
    duplicate_action_trace = {
        source_key: trace_counts[source_key]
        for source_key in canonical_by_source
        if trace_counts.get(source_key, 0) > 1
    }
    gates = {
        "online_run_completed": online_manifest.get("run_status") == "completed",
        "episode_count": completed == int(expected_episodes),
        "seed_set": episode_seeds == list(range(int(base_seed), int(base_seed) + int(expected_episodes))),
        "configured_steps": int(online_manifest.get("steps") or online_manifest.get("max_steps") or -1) == int(expected_steps),
        "unique_capture_ids": duplicate_inputs == 0 and duplicate_results == 0,
        "all_inputs_have_source_keys": not missing_source_keys,
        "all_inputs_have_results": not missing_results,
        "all_inputs_complete": complete_inputs == len(canonical_inputs) and bool(canonical_inputs),
        "all_state_sidecars_present": not missing_sidecars and bool(canonical_inputs),
        "all_state_sidecar_keys_present": (
            sidecar_validation_error is None
            and not missing_sidecar_keys
            and bool(canonical_inputs)
        ),
        "action_trace_one_to_one": (
            bool(canonical_inputs)
            and not missing_action_trace
            and not duplicate_action_trace
        ),
        "scripted_replay_complete": (
            bool(canonical_inputs) and replay_pass == len(canonical_inputs)
        ),
    }
    return {
        "schema_version": "offline-xai-fullf-capture-validation-v1",
        "capture_version": manifest.get("capture_version"),
        "status": "PASS" if all(gates.values()) else "NEEDS_ATTENTION",
        "gates": gates,
        "counts": {
            "inputs": len(inputs),
            "canonical_inputs": len(canonical_inputs),
            "superseded_source_rows": len(inputs) - len(canonical_inputs),
            "results": len(results),
            "complete_inputs": complete_inputs,
            "replay_pass": replay_pass,
            "completed_episodes": completed,
        },
        "episode_seeds": episode_seeds,
        "duplicate_inputs": duplicate_inputs,
        "duplicate_results": duplicate_results,
        "missing_source_key_ids": missing_source_keys,
        "missing_result_ids": missing_results,
        "missing_sidecar_ids": missing_sidecars,
        "missing_sidecar_key_ids": missing_sidecar_keys,
        "sidecar_validation_error": sidecar_validation_error,
        "missing_action_trace_source_keys": missing_action_trace,
        "duplicate_action_trace_source_keys": duplicate_action_trace,
    }
