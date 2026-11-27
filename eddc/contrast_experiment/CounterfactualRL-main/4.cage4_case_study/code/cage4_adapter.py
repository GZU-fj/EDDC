#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline CAGE4/Cybermonics adapter for CounterfactualRL-style analysis.

This module intentionally performs only file reads and Cybermonics actor
forward passes. It never resets or steps a CAGE4 environment and never trains
or updates a model.
"""
from __future__ import annotations

import importlib
import json
import math
import sys
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[4]
DEFAULT_INPUT = PROJECT_ROOT / "runs" / "cage4-drl-v2-trajectories-20260511-172837"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs" / "baseline" / "xai-cf-cage4-v2-fixed-*"
DEFAULT_CYBORG_PATH = PROJECT_ROOT / "cage-challenge-4"
DEFAULT_WEIGHTS_DIR = (
    DEFAULT_CYBORG_PATH / "CybORG" / "Evaluation" / "Cybermonics" / "weights"
)
DEFAULT_DEVICE = "cpu"


@dataclass
class Runtime:
    np: Any
    torch: Any
    cage4_module: Any
    device: Any


class StateTensorCache:
    """Small LRU cache for episode-level .pt sidecar files."""

    def __init__(self, input_dir: Path, torch: Any, max_size: int) -> None:
        self.input_dir = input_dir
        self.torch = torch
        self.max_size = max(1, int(max_size))
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()

    def get(self, relative_path: str) -> Dict[str, Any]:
        key = normalize_relpath(relative_path)
        if key in self._cache:
            value = self._cache.pop(key)
            self._cache[key] = value
            return value

        path = (self.input_dir / key).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"state tensor file not found: {path}")
        value = torch_load_compat(self.torch, path, map_location="cpu")
        if not isinstance(value, dict):
            raise ValueError(f"state tensor file is not a dict: {path}")

        self._cache[key] = value
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)
        return value


def iter_jsonl(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            yield line_no, json.loads(text)


def iter_trajectory(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    return iter_jsonl(path)


def load_trajectory(path: Path) -> List[Dict[str, Any]]:
    return [record for _line_no, record in iter_trajectory(path)]


def load_step_context(path: Path) -> Dict[str, Dict[str, Any]]:
    contexts: Dict[str, Dict[str, Any]] = {}
    for _line_no, record in iter_jsonl(path):
        context_id = record.get("context_id")
        if context_id is not None:
            contexts[str(context_id)] = record
    return contexts


def preflight(cyborg_path: Path, raw_device: str) -> Runtime:
    missing: List[str] = []
    modules: Dict[str, Any] = {}
    for module_name in ("numpy", "torch", "torch_geometric"):
        try:
            modules[module_name] = importlib.import_module(module_name)
        except Exception as exc:
            missing.append(f"{module_name}: {exc}")

    if str(cyborg_path) not in sys.path:
        sys.path.insert(0, str(cyborg_path))
    try:
        cage4_module = importlib.import_module("CybORG.Agents.CybermonicAgents.cage4")
    except Exception as exc:
        cage4_module = None
        missing.append(f"CybORG.Agents.CybermonicAgents.cage4: {exc}")

    if missing:
        detail = "\n  - ".join(missing)
        raise RuntimeError(
            "Missing runtime dependencies for offline CounterfactualRL-CAGE4 "
            "execution. Install/use an environment with torch, torch_geometric, "
            "numpy, and CAGE4/Cybermonics dependencies before running.\n"
            f"  - {detail}"
        )

    torch = modules["torch"]
    requested = str(raw_device).strip().lower()
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device requested but torch.cuda.is_available() is False: {raw_device}"
        )
    device = torch.device(requested)
    return Runtime(
        np=modules["numpy"],
        torch=torch,
        cage4_module=cage4_module,
        device=device,
    )


def load_agents(runtime: Runtime, weights_dir: Path) -> Dict[str, Any]:
    agents: Dict[str, Any] = {}
    for agent_idx in range(5):
        agent_name = f"blue_agent_{agent_idx}"
        weight_path = require_file(weights_dir / f"gnn_ppo-{agent_idx}.pt")
        data = torch_load_compat(runtime.torch, weight_path, map_location="cpu")
        if (
            not isinstance(data, dict)
            or "agent" not in data
            or "actor" not in data
            or "critic" not in data
        ):
            raise ValueError(f"unexpected Cybermonics checkpoint format: {weight_path}")
        ctor_args, ctor_kwargs = data["agent"]
        agent = runtime.cage4_module.InductiveGraphPPOAgent(*ctor_args, **ctor_kwargs)
        agent.actor.load_state_dict(data["actor"])
        agent.critic.load_state_dict(data["critic"])
        agent.eval()
        agent.actor.to(runtime.device)
        agent.critic.to(runtime.device)
        agents[agent_name] = agent
    return agents


def load_action_maps(path: Path) -> Dict[str, Dict[int, str]]:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if isinstance(raw, dict) and isinstance(raw.get("agents"), dict):
        raw_agents = raw["agents"]
    else:
        raw_agents = {"blue_agent_0": raw}

    maps: Dict[str, Dict[int, str]] = {}
    for agent_name, mapping in raw_agents.items():
        if not isinstance(mapping, dict):
            continue
        parsed: Dict[int, str] = {}
        for key, value in mapping.items():
            try:
                parsed[int(key)] = str(value)
            except Exception:
                continue
        maps[str(agent_name)] = parsed
    return maps


def actor_probs(runtime: Runtime, agent: Any, obs_pair: Tuple[Sequence[Any], Any]) -> Optional[Any]:
    state, is_blocked = obs_pair
    if bool_from_blocked(runtime.torch, is_blocked):
        return None
    moved_state = move_to_device(runtime.torch, state, runtime.device)
    with runtime.torch.no_grad():
        dist = agent.actor(*moved_state)
        probs = dist.probs.detach().cpu().reshape(-1).numpy().astype(runtime.np.float32)
    total = float(probs.sum())
    if not math.isfinite(total) or total <= 0.0:
        return None
    return probs


def action_name(action_maps: Dict[str, Dict[int, str]], agent_name: str, action_id: int) -> str:
    return action_maps.get(agent_name, {}).get(int(action_id), f"action_{int(action_id)}")


def select_selected_action_prob(
    tensor_entry: Dict[str, Any],
    record: Dict[str, Any],
    action_id: int,
) -> Optional[float]:
    for value in (record.get("selected_action_prob"), tensor_entry.get("selected_action_prob")):
        parsed = to_optional_float(value)
        if parsed is not None:
            return parsed
    probs = tensor_entry.get("action_probs")
    prob_list = tensor_to_float_list(probs)
    if 0 <= action_id < len(prob_list):
        return float(prob_list[action_id])
    return None


def missing_required_record_fields(record: Dict[str, Any]) -> List[str]:
    required = ("record_id", "agent", "action_id", "state_tensor_file", "state_tensor_key")
    return [key for key in required if record.get(key) is None or record.get(key) == ""]


def move_to_device(torch: Any, obj: Any, device: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(move_to_device(torch, value, device) for value in obj)
    if isinstance(obj, list):
        return [move_to_device(torch, value, device) for value in obj]
    if isinstance(obj, dict):
        return {key: move_to_device(torch, value, device) for key, value in obj.items()}
    return obj


def bool_from_blocked(torch: Any, value: Any) -> bool:
    if torch.is_tensor(value):
        tensor = value.detach().cpu().reshape(-1)
        return bool(tensor.numel() and tensor.any().item())
    return bool(value)


def is_obs_pair(value: Any) -> bool:
    return isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(value[0], (tuple, list))


def tensor_to_float_list(value: Any) -> List[float]:
    if value is None:
        return []
    try:
        if hasattr(value, "detach"):
            return [float(v) for v in value.detach().cpu().reshape(-1).tolist()]
    except Exception:
        pass
    if isinstance(value, (list, tuple)):
        out: List[float] = []
        for item in value:
            out.extend(tensor_to_float_list(item))
        return out
    try:
        return [float(value)]
    except Exception:
        return []


def to_optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        if hasattr(value, "detach"):
            tensor = value.detach().cpu().reshape(-1)
            if tensor.numel() == 0:
                return None
            return finite_or_none(float(tensor[0].item()))
    except Exception:
        pass
    try:
        if hasattr(value, "reshape"):
            flat = value.reshape(-1)
            if len(flat) == 0:
                return None
            value = flat[0]
    except Exception:
        pass
    try:
        return finite_or_none(float(value))
    except Exception:
        return None


def finite_or_none(value: float) -> Optional[float]:
    return value if math.isfinite(value) else None


def torch_load_compat(torch: Any, path: Path, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def normalize_relpath(raw: str) -> str:
    return str(raw).replace("\\", "/").lstrip("/")


def expand_output_dir(raw: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    expanded = str(raw).replace("*", timestamp)
    path = Path(expanded).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def resolve_existing_dir(raw: str, label: str) -> Path:
    candidates = path_candidates(raw)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    tried = "\n  ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"{label} directory not found: {raw}\n  tried:\n  {tried}")


def path_candidates(raw: str) -> List[Path]:
    normalized = str(raw).replace("\\", "/")
    path = Path(normalized).expanduser()
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [Path.cwd() / path, PROJECT_ROOT / path, SCRIPT_DIR / path]

    unique: List[Path] = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        text = str(resolved)
        if text not in seen:
            unique.append(resolved)
            seen.add(text)
    return unique


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    return path


def require_dir(path: Path) -> Path:
    if not path.is_dir():
        raise FileNotFoundError(f"directory not found: {path}")
    return path


def prepare_output_dir(path: Path) -> None:
    if path.exists():
        if not path.is_dir():
            raise FileExistsError(f"output path exists and is not a directory: {path}")
        existing = [item for item in path.iterdir()]
        if existing:
            raise FileExistsError(f"output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    print(message, flush=True)
