"""Frozen policy bit-flip adapter; no trajectory reward or TD3 training."""
from __future__ import annotations

import sys
from pathlib import Path

from .artifacts import file_hash
from .backends import BudgetStop, directory_identity
from .native_adapters import load_file


class PolicyInputCF:
    def __init__(self, repo, config, *, enabled):
        if not enabled:
            raise ValueError("policy execution requires --allow-model-execution")
        code = repo / "eddc/contrast_experiment/CounterfactualRL-main/4.cage4_case_study/code"
        sys.path.insert(0, str(code))
        for name in ("cage4_adapter", "cage4_feature_space", "cage4_outputs", "cage4_cf_explain"):
            if name in sys.modules and Path(sys.modules[name].__file__).resolve().parent != code.resolve():
                raise ValueError("counterfactual module origin conflict")
        self.adapter = load_file(code / "cage4_adapter.py", "cage4_adapter")
        self.space = load_file(code / "cage4_feature_space.py", "cage4_feature_space")
        self.search = load_file(code / "cage4_cf_explain.py", "cage4_cf_explain")
        self.runtime = self.adapter.preflight(repo / "cage-challenge-4", config.get("device", "cpu"))
        # Do not inherit the old loader's weights_only=False fallback.
        self.adapter.torch_load_compat = lambda torch, path, map_location="cpu": torch.load(
            path, map_location=map_location, weights_only=True)
        self.weights = directory_identity(config["weights_path"])
        self.agents = self.adapter.load_agents(self.runtime, Path(config["weights_path"]))
        self.config = config
        self.forwards = 0
        self.sidecar = None
        self.payload = None
        old_forward = self.search.actor_probs

        def counted(*args, **kwargs):
            if self.forwards >= config["max_policy_forwards"]:
                raise BudgetStop("policy_forward_limit")
            self.forwards += 1
            return old_forward(*args, **kwargs)
        self.search.actor_probs = counted

    def run(self, row, source):
        ref = source.get("actor_state_ref")
        if not isinstance(ref, dict):
            return "NOT_MEASURED", "actor_sidecar_missing", None, None
        source_root = Path(source["source_path"]).parent.resolve()
        path = (source_root / ref["file"]).resolve()
        if source_root not in path.parents or not path.is_file():
            return "NOT_MEASURED", "sidecar_path_not_available", None, None
        if not source.get("actor_state_sha256"):
            return "NOT_MEASURED", "sidecar_not_bound_during_panel_freeze", None, None
        if self.sidecar != path:
            sidecar_hash = file_hash(path)
            if sidecar_hash != source["actor_state_sha256"]:
                raise ValueError("sidecar content changed after panel freeze")
            self.payload = self.runtime.torch.load(path, map_location="cpu", weights_only=True)
            self.sidecar = path
            self.sidecar_hash = sidecar_hash
        if self.sidecar_hash != source["actor_state_sha256"]:
            raise ValueError("sidecar content changed after panel freeze")
        entry = self.payload.get(ref["key"])
        if not isinstance(entry, dict):
            return "NOT_MEASURED", "sidecar_key_missing", None, None
        pair = entry.get("model_input")
        if not self.adapter.is_obs_pair(pair):
            return "NOT_MEASURED", "model_input_shape_not_supported", None, None
        if self.adapter.bool_from_blocked(self.runtime.torch, pair[1]):
            return "N/A", "busy_policy_has_no_new_decision", None, None
        metadata = self.space.build_feature_metadata(self.runtime.torch, pair[0], row["agent_id"])
        vector = self.space.extract_feature_vector(self.runtime.np, pair[0], metadata)
        indices = self.space.mutable_feature_indices(metadata, self.config["mutable_bits"])
        if not indices:
            return "N/A", "no_mutable_visible_host_bits", None, None
        if any(float(vector[i]) not in (0.0, 1.0) for i in indices):
            return "INVALID_INTERVENTION", "non_binary_source_feature", None, None
        aid = source.get("proposed_action_id")
        if type(aid) is not int or not 0 <= aid < len(row["action_catalog"]):
            return "NOT_MEASURED", "proposed_action_id_missing", None, None
        before = self.forwards
        maps = {row["agent_id"]: {i: str(a) for i, a in enumerate(row["action_catalog"])}}
        native = self.search.explain_record(
            self.runtime, self.agents, maps,
            {"record_id": row["sample_id"], "agent": row["agent_id"], "action_id": aid,
             "state_tensor_file": str(path), "state_tensor_key": ref["key"]},
            {"pre_model_obs": pair}, top_k=5, max_changes=self.config["max_changes"],
            target_drop=self.config["target_drop"], candidate_pool=self.config["candidate_pool"],
            mutable_bits=self.config["mutable_bits"])
        cf = native["cf_meta"]
        changed = cf["changed_feature_indices"]
        logical_valid = (len(changed) == len(set(changed)) and set(changed) <= set(indices)
                         and len(changed) <= self.config["max_changes"])
        native["verification_binding"] = {
            "input_hash": row["input_hash"], "weights_hash": self.weights["hash"],
            "sidecar_hash": self.sidecar_hash, "sidecar_key": ref["key"],
            "tensor_field_map": {"adapter.pre_model_obs": "sidecar.model_input"},
            "same_fixed_policy_for_both_inputs": True,
            "historical_policy_identity_proven": False,
            "interpretation": "new_selected_frozen_policy_on_historical_model_input",
            "logical_valid": logical_valid, "environment_reachable": "NOT_MEASURED",
            "policy_forwards": self.forwards - before, "action_map_hash": source["action_map_hash"],
        }
        target = cf["counterfactual_argmax"]
        action = row["action_catalog"][target] if 0 <= target < len(row["action_catalog"]) else None
        return ("VALID", None, native, action) if logical_valid else (
            "INVALID_INTERVENTION", "changed_feature_contract", native, action)
