#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Host-tabular binary feature space for CAGE4 counterfactual search."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


HOST_BITS = ("compromised", "scanned")
DEFAULT_MUTABLE_BITS = ("compromised", "scanned")
MAX_SERVERS = 6
MAX_USERS = 10
HOST_SLOTS = MAX_SERVERS + MAX_USERS

MY_SUBNETS = {
    0: ["restricted_zone_a_subnet"],
    1: ["operational_zone_a_subnet"],
    2: ["restricted_zone_b_subnet"],
    3: ["operational_zone_b_subnet"],
    4: [
        "admin_network_subnet",
        "office_network_subnet",
        "public_access_zone_subnet",
    ],
}


@dataclass(frozen=True)
class FeatureUnit:
    feature_index: int
    unit_id: str
    type: str
    name: str
    batch: int
    slot: int
    bit: int
    bit_name: str
    column: int
    real: bool
    node_idx: Optional[int]
    subnet: Optional[str]
    host: Optional[str]


def build_feature_metadata(torch: Any, state: Sequence[Any], agent_name: str) -> List[FeatureUnit]:
    if len(state) != 9:
        raise ValueError(f"unexpected pre_model_obs state length: {len(state)}")

    x, _ei, _global_vec, servers, n_servers, users, n_users, _action_edges, _multi = state
    if not torch.is_tensor(x):
        raise ValueError("state[0] x is not a torch Tensor")
    if x.dim() != 2 or int(x.size(1)) < 5:
        raise ValueError(f"unexpected x shape: {tuple(x.shape)}")

    tab_cols = (int(x.size(1)) - 5, int(x.size(1)) - 4)
    server_counts = tensor_to_int_list(torch, n_servers)
    user_counts = tensor_to_int_list(torch, n_users)
    batch_count = max(len(server_counts), len(user_counts), 1)
    server_counts = pad_counts(server_counts, batch_count)
    user_counts = pad_counts(user_counts, batch_count)

    server_nodes = tensor_to_int_list(torch, servers)
    user_nodes = tensor_to_int_list(torch, users)
    subnets = infer_subnets(agent_name, batch_count)

    units: List[FeatureUnit] = []
    server_offset = 0
    user_offset = 0
    for batch in range(batch_count):
        subnet = subnets[batch] if batch < len(subnets) else f"{agent_name}_subnet_{batch}"
        ns = max(0, min(MAX_SERVERS, int(server_counts[batch])))
        nu = max(0, min(MAX_USERS, int(user_counts[batch])))
        for slot in range(HOST_SLOTS):
            if slot < MAX_SERVERS:
                kind = "server"
                host_idx = slot
                real = host_idx < ns and server_offset + host_idx < len(server_nodes)
                node_idx = server_nodes[server_offset + host_idx] if real else None
            else:
                kind = "user"
                host_idx = slot - MAX_SERVERS
                real = host_idx < nu and user_offset + host_idx < len(user_nodes)
                node_idx = user_nodes[user_offset + host_idx] if real else None

            host = f"{subnet}_{kind}_host_{host_idx}" if real else None
            for bit, bit_name in enumerate(HOST_BITS):
                feature_index = len(units)
                if real:
                    unit_id = f"{agent_name}:{subnet}:{kind}_{host_idx}:{bit_name}"
                    unit_type = "host"
                    name = f"{host}_{bit_name}"
                else:
                    unit_id = f"{agent_name}:batch_{batch}:slot_{slot}:{bit_name}:padding"
                    unit_type = "unknown"
                    name = f"feature_{feature_index}_{bit_name}_padding"
                units.append(
                    FeatureUnit(
                        feature_index=feature_index,
                        unit_id=unit_id,
                        type=unit_type,
                        name=name,
                        batch=batch,
                        slot=slot,
                        bit=bit,
                        bit_name=bit_name,
                        column=tab_cols[bit],
                        real=real,
                        node_idx=node_idx,
                        subnet=subnet if real else None,
                        host=host,
                    )
                )
        server_offset += int(server_counts[batch])
        user_offset += int(user_counts[batch])
    return units


def extract_feature_vector(
    np: Any,
    obs: Sequence[Any],
    metadata: Sequence[FeatureUnit],
) -> Any:
    state = obs[0] if is_obs_pair(obs) else obs
    x = state[0]
    values = np.zeros((len(metadata),), dtype=np.float32)
    for unit in metadata:
        if unit.real and unit.node_idx is not None:
            values[unit.feature_index] = float(x[unit.node_idx, unit.column].detach().cpu().item())
    return values


def replace_feature_vector(
    np: Any,
    obs_pair: Tuple[Sequence[Any], Any],
    metadata: Sequence[FeatureUnit],
    values: Any,
    mutable_bits: Sequence[str] = DEFAULT_MUTABLE_BITS,
) -> Tuple[Tuple[Any, ...], Any]:
    state, is_blocked = obs_pair
    mutable = normalize_mutable_bits(mutable_bits)
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    x_new = state[0].clone()
    for unit in metadata:
        if (
            unit.real
            and unit.node_idx is not None
            and unit.feature_index < flat.shape[0]
            and unit.bit_name in mutable
        ):
            x_new[unit.node_idx, unit.column] = float(np.clip(flat[unit.feature_index], 0.0, 1.0))
    return ((x_new,) + tuple(state[1:]), is_blocked)


def mutable_feature_indices(
    metadata: Sequence[FeatureUnit],
    mutable_bits: Sequence[str] = DEFAULT_MUTABLE_BITS,
) -> List[int]:
    mutable = normalize_mutable_bits(mutable_bits)
    return [
        unit.feature_index
        for unit in metadata
        if unit.real and unit.bit_name in mutable and unit.node_idx is not None
    ]


def build_grounding_refs(
    units: Sequence[Dict[str, Any]],
    metadata: Sequence[FeatureUnit],
    record: Dict[str, Any],
) -> List[Dict[str, Any]]:
    by_id = {unit.unit_id: unit for unit in metadata}
    refs: List[Dict[str, Any]] = []
    for unit in units:
        meta = by_id.get(str(unit.get("unit_id")))
        if meta is None or meta.type == "unknown":
            continue
        refs.append(
            {
                "unit_id": meta.unit_id,
                "source": "state_tensor",
                "file": record.get("state_tensor_file"),
                "key": record.get("state_tensor_key"),
                "field": "pre_model_obs",
                "subnet": meta.subnet,
                "host": meta.host,
                "node_idx": meta.node_idx,
                "feature": meta.bit_name,
            }
        )
    return refs


def normalize_mutable_bits(raw: Sequence[str]) -> Set[str]:
    return {str(bit).strip().lower() for bit in raw if str(bit).strip()}


def is_obs_pair(value: Any) -> bool:
    return isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(value[0], (tuple, list))


def tensor_to_int_list(torch: Any, value: Any) -> List[int]:
    if torch.is_tensor(value):
        return [int(v) for v in value.detach().cpu().reshape(-1).tolist()]
    if isinstance(value, (list, tuple)):
        out: List[int] = []
        for item in value:
            out.extend(tensor_to_int_list(torch, item))
        return out
    if value is None:
        return []
    return [int(value)]


def pad_counts(values: List[int], length: int) -> List[int]:
    if len(values) >= length:
        return values[:length]
    return values + [0] * (length - len(values))


def infer_subnets(agent_name: str, batch_count: int) -> List[str]:
    try:
        agent_idx = int(str(agent_name).rsplit("_", 1)[-1])
    except Exception:
        agent_idx = -1
    known = list(MY_SUBNETS.get(agent_idx, []))
    while len(known) < batch_count:
        known.append(f"{agent_name}_subnet_{len(known)}")
    return known[:batch_count]

