"""Native author bridge + explicitly identified local action-only adapter."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from .contracts import digest
from .projection import parse_action


def castro_qualification(context):
    obs = context["observation"]
    if len(obs.get("message", [])) != 4:
        return "four_received_messages_not_available"
    for host in obs.values():
        if isinstance(host, dict) and any("File Name" not in f for f in host.get("Files", [])):
            return "author_formatter_requires_File_Name"
    return None


def load_file(path, name):
    import sys
    path = Path(path).resolve()
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != path:
            raise ValueError("module origin conflict")
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class CastroFrozen:
    def __init__(self, repo, backend):
        self.backend = backend
        self.bridge = load_file(repo / "third_party/castro_cai2025/adapter/upstream_bridge.py", "frozen_castro_bridge")
        self.client = self.Client(backend)
        self.runtime = self.bridge.load_runtime(repo / "cage-challenge-4",
                         repo / "third_party/castro_cai2025/upstream", self.client)
        self.policies = self.bridge.create_policies(self.runtime, [f"blue_agent_{i}" for i in range(5)])

    class Client:
        def __init__(self, backend):
            self.backend = backend
            self.context = {}

        def generate(self, messages, context):
            text, meta = self.backend.generate(messages, context)
            return text, meta["status"], meta["call_id"]

    def run(self, row, context):
        obs = context["observation"]
        # Author formatter enumerates four received messages. Missing message
        # provenance must not be replaced by zero vectors or invented senders.
        qualification = castro_qualification(context)
        if qualification:
            return "NOT_MEASURED", qualification, None, None
        policy = self.policies[row["agent_id"]]
        # Author clears conversational history in compute_single_action. Only
        # its last_action is restored from the historical observation context.
        policy.last_action = context["last_action"]
        policy.step = row["decision_step"]
        _, meta = self.bridge.decide(self.runtime, self.client, policy, obs,
                                    {"sample_id": row["sample_id"], "input_hash": row["input_hash"]})
        recorder = getattr(self.backend, "record_parse_status", None)
        if recorder is not None:
            recorder(meta["call_id"], meta["parse_status"])
        native = {"raw_response": self.client.last_raw_response, "parser": meta,
                  "upstream_messages": policy.current_episode_messages,
                  "context_hash": context["context_hash"], "context_mode": "frozen_current_and_last_action"}
        action = parse_action(policy.last_action)
        if meta["parse_status"] != "upstream_parsed":
            return "METHOD_FAILURE", meta["parse_status"], native, action
        if self.client.last_finish_reason != "COMPLETED":
            return "METHOD_FAILURE", "generation_length_limit", native, action
        return "VALID", None, native, action


class HammarActionOnly:
    def __init__(self, repo, backend):
        import yaml
        self.backend = backend
        prompt_path = repo / "eddc/configs/prompts/cage4_llm_action_baseline.yml"
        data = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
        self.prompts = data["prompts"]
        self.prompt_hash = digest(data)

    def run(self, row, context):
        # Same sanitized observation information as Castro, represented as JSON.
        # This is the existing micro-tuned weight + local action-prompt family,
        # with explicit JSON observation serialization adaptation, not NDSS.
        messages = list(self.prompts) + [{"role": "user", "content": json.dumps({
            "agent": row["agent_id"], "observation": context["observation"],
            "last_action": context["last_action"], "action_catalog": row["action_catalog"],
        }, ensure_ascii=False)}]
        text, meta = self.backend.generate(messages, {"sample_id": row["sample_id"], "input_hash": row["input_hash"]})
        native = {"raw_response": text, "prompt_hash": self.prompt_hash,
                  "context_hash": context["context_hash"], "adaptation": "action_only_JSON_observation",
                  "generation_status": meta["status"], "call_id": meta.get("call_id"),
                  "messages_hash": digest(messages)}
        try:
            parsed, action = parse_hammar_response(text)
            native["parsed"] = parsed
        except (ValueError, TypeError):
            recorder = getattr(self.backend, "record_parse_status", None)
            if recorder is not None:
                recorder(meta["call_id"], "action_reason_parse_failure")
            return "METHOD_FAILURE", "action_reason_parse_failure", native, None
        recorder = getattr(self.backend, "record_parse_status", None)
        if recorder is not None:
            recorder(meta["call_id"], "VALID")
        if meta["status"] != "COMPLETED":
            return "METHOD_FAILURE", "generation_length_limit", native, action
        return "VALID", None, native, action

def parse_hammar_response(text):
    """Parse requested JSON or the author's documented capitalized schema."""
    decoder = json.JSONDecoder()
    objects = []
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if isinstance(value, dict):
            objects.append(value)
    for value in reversed(objects):
        raw_action = value.get("action", value.get("Action"))
        reason = value.get("reason", value.get("Explanation"))
        action = parse_action(raw_action)
        if action is not None and isinstance(reason, str):
            source_schema = "lowercase" if "action" in value else "author_capitalized"
            return {"action": raw_action, "reason": reason,
                    "source_schema": source_schema}, action
    raise ValueError("action/reason schema")
