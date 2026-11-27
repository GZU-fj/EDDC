# Paper release, 2026-11-26: English presentation or artifact portability update.
"""Bridge imports, transport and logging to the pinned upstream decision code."""
from __future__ import annotations

import contextlib
import importlib
import importlib.machinery
import io
from pathlib import Path
import sys
import types

PREFIX = "CybORG.Agents.LLMAgents"


class LocalTelemetry:
    """Accept upstream wandb.log events when there is no active run."""
    def __init__(self):
        self.run = types.SimpleNamespace(step=0)
        self.events = []

    def log(self, record, **kwargs):
        self.events.append(dict(record))


def load_runtime(core_root: Path, upstream_root: Path, client, *, all_llm=True):
    """Load the simulator and the pinned LLMAgents package in an isolated process."""
    if any(n == "CybORG" or n.startswith("CybORG.") for n in sys.modules):
        raise RuntimeError("CybORG already imported; use the isolated launcher")
    sys.path.insert(0, str(core_root))
    core = importlib.import_module("CybORG")
    parent = importlib.import_module("CybORG.Agents")
    if not Path(core.__file__).resolve().is_relative_to(core_root):
        raise RuntimeError("CybORG core import escaped the selected checkout")
    if any(n == PREFIX or n.startswith(PREFIX + ".") for n in sys.modules):
        raise RuntimeError("LLMAgents loaded before upstream isolation")

    llm_root = upstream_root / "CybORG/Agents/LLMAgents"
    package = types.ModuleType(PREFIX)
    package.__package__ = PREFIX
    package.__path__ = [str(llm_root)]
    package.__spec__ = importlib.machinery.ModuleSpec(PREFIX, loader=None, is_package=True)
    package.__spec__.submodule_search_locations = package.__path__
    sys.modules[PREFIX] = package
    parent.LLMAgents = package

    # Replace the model transport interface to avoid importing unused upstream backends.
    manager_name = PREFIX + ".llm_adapter.model_manager"
    manager_module = types.ModuleType(manager_name)
    manager_module.__file__ = __file__
    manager_module.__package__ = PREFIX + ".llm_adapter"
    class OpenRouterManager:
        def __init__(self, configuration):
            self.configuration = configuration

        def generate_response(self, messages):
            raw, finish, call_id = client.generate(messages, client.context)
            client.last_finish_reason = finish
            client.last_call_id = call_id
            client.last_raw_response = raw
            return backend.ModelBackend._format_response(client, raw)
    manager_module.ModelManager = OpenRouterManager
    sys.modules[manager_name] = manager_module
    backend = importlib.import_module(PREFIX + ".llm_adapter.backend.model_backend")
    # Use the upstream message formatter.
    client.serialize_messages = types.MethodType(backend.ModelBackend._format_messages_history, client)
    cfg = importlib.import_module(PREFIX + ".config.config_vars")
    cfg.DEBUG_MODE = False
    cfg.ALL_LLM_AGENTS = all_llm
    cfg.NO_LLM_AGENTS = False
    policy = importlib.import_module(PREFIX + ".llm_policy")
    telemetry = LocalTelemetry()
    policy.wandb = telemetry
    communication = importlib.import_module(PREFIX + ".comm_vector.CommVectorGenerator")

    def check_modules():
        records = {}
        for name, module in list(sys.modules.items()):
            if name != "CybORG" and not name.startswith("CybORG."):
                continue
            filename = getattr(module, "__file__", None)
            if filename:
                path = Path(filename).resolve()
                allowed = Path(__file__).resolve() if name == manager_name else (
                    llm_root if name == PREFIX or name.startswith(PREFIX + ".") else core_root)
                if not (path == allowed or path.is_relative_to(allowed)):
                    raise RuntimeError(f"unexpected module origin: {name}")
                records[name] = str(path)
            for entry in getattr(module, "__path__", []):
                path = Path(entry).resolve()
                allowed = llm_root if name == PREFIX or name.startswith(PREFIX + ".") else core_root
                if not path.is_relative_to(allowed):
                    raise RuntimeError(f"unexpected package search path: {name}")
        return records

    check_modules()
    return types.SimpleNamespace(core=core, policy=policy, communication=communication,
                                 telemetry=telemetry, check_modules=check_modules)


def create_policies(runtime, names):
    # The upstream constructor loads the complete prompt and initializes the strategy.
    policies = {}
    for name in names:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            policy = runtime.policy.LLMDefenderPolicy([], None, {"agent_name": name})
        policy.progress_bar.disable = True
        policies[name] = policy
    return policies


def decide(runtime, client, policy, observation, context):
    client.context = context
    client.last_call_id = None
    client.last_finish_reason = None
    runtime.telemetry.events = []
    # Use upstream observation formatting, decision logic and action extraction.
    # Standard output carries upstream debug messages. The client saves request records.
    with contextlib.redirect_stdout(io.StringIO()):
        action, _, _ = policy.compute_single_action(obs=observation)
    events = runtime.telemetry.events
    failed = any(value and (key.endswith("_action_invalid") or key.endswith("_error_action_extraction"))
                 for event in events for key, value in event.items())
    runtime.telemetry.run.step += 1
    return action, {
        **context, "call_id": client.last_call_id, "finish_reason": client.last_finish_reason,
        "upstream_last_action": policy.last_action,
        "parse_status": "parse_failure_sleep" if failed else "upstream_parsed",
        "upstream_parser_events": events,
    }


def generation_failure_sleep(runtime, policy, context, call_id, reason):
    """Advance policy state once and select Sleep after a failed generation."""
    action = runtime.policy.Sleep()
    policy.last_action = "Sleep"
    policy.step += 1
    policy.progress_bar.update(1)
    runtime.telemetry.events = []
    runtime.telemetry.run.step += 1
    return action, {
        **context, "call_id": call_id, "finish_reason": "codex_generation_failure_sleep",
        "upstream_last_action": "Sleep", "parse_status": "generation_failure_sleep",
        "upstream_parser_events": [], "generation_failure_reason": reason,
    }
