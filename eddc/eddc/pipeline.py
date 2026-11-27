from __future__ import annotations

import copy
import json
import math
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Union

import yaml

from .action_semantics import ActionSemanticsProvider, load_action_semantics
from .backends import (
    DisabledLLMBackend,
    GenerateResponseBackend,
    LLMBackend,
    OpenAICompatibleBackend,
    describe_backend,
)
from .common import action_to_str, is_low_risk_action
from .metrics import EDDCMetrics
from .observation import (
    build_candidate_host_profile,
    build_defender_visible_evidence,
    build_kill_chain_evidence_payload,
    extract_local_events,
    extract_visible_host_profiles,
    obs_to_dict,
)
from .prompts import build_agent_system_prompt, load_prompt_messages, resolve_config_path
from .remove_shadow import (
    MEDIUM_SIGNAL_TYPES,
    PPO_POLICY_SUPPORT_BASIS,
    TRUSTED_EVIDENCE_BASIS,
    build_remove_policy_supported_candidate_pool,
    build_remove_retarget_candidate_pool,
    build_remove_retarget_context,
)
from .restore_shadow import (
    build_restore_retarget_candidate_pool,
    build_restore_retarget_context,
)
from .schema import (
    E2CPResult,
    EDDCResult,
    build_generator_context,
    normalize_generated_strategy,
    normalize_kill_chain_context,
)


PIPELINE_VERSION = "eddc-canonical-v1"
PIPELINE_VERSION_V1_1 = "eddc-canonical-v1.1"
PIPELINE_VERSION_V1_2 = "eddc-canonical-v1.2"
PIPELINE_VERSION_V1_2_1 = "eddc-canonical-v1.2.1"
SUPPORTED_METHOD_SEMANTICS_VERSIONS = {
    PIPELINE_VERSION,
    PIPELINE_VERSION_V1_1,
    PIPELINE_VERSION_V1_2,
    PIPELINE_VERSION_V1_2_1,
}
STEP_IMPACT = "impact"
STEP_KILL_CHAIN = "kill_chain"
STEP_AUDIT = "audit"
PROMPT_AUDIT_ORIGINAL = "audit_original"
PROMPT_AUDIT_GENERATED = "audit_generated"
STEP_STRATEGY_GENERATION = "strategy_generation"
LLM_DIAGNOSTIC_STAGES = (
    "kill_chain",
    "impact",
    "original_action_audit",
    "strategy_generation",
    "generated_strategy_audit",
)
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
REMOVE_MEDIUM_EVIDENCE_STAGES = {
    "exploitation",
    "installation",
    "command_and_control",
    "actions_on_objectives",
}
REMOVE_DIRECT_COMPROMISE_LEVELS = {"user", "admin"}
RETARGET_RISK_LEVELS = {"none", "low", "medium", "high", "critical"}
RETARGET_BALANCES = {"favorable", "neutral", "unfavorable"}
RETARGET_RECOMMENDATIONS = {"approve", "revise", "reject"}
TRUSTED_REMOVE_BOUND_ACTION_FACT_SOURCE = "cage4_remove_action_code_semantics_v1"
TRUSTED_REMOVE_BOUND_POLICY_SOURCE = "eddc_trusted_remove_medium_ceiling_v1"
TRUSTED_REMOVE_BOUND_SOURCE = (
    f"{TRUSTED_REMOVE_BOUND_ACTION_FACT_SOURCE}+{TRUSTED_REMOVE_BOUND_POLICY_SOURCE}"
)
TRUSTED_REMOVE_BOUND_REASON = (
    "CAGE-4 Remove remediates suspicious user-level processes without isolating, "
    "shutting down, or reimaging the host; EDDC therefore applies a medium ceiling "
    "only to missing downtime/reimage impact."
)
RETARGET_IMPACT_FIELDS = {
    "action_type",
    "hostname",
    "status",
    "availability_impact",
    "mission_risk",
    "operational_risk",
    "risk_balance",
    "recommendation",
    "confidence",
    "reasoning",
}
RETARGET_AUDIT_OUTPUT_FIELDS = (
    "retarget_action_type",
    "retarget_intent_support_level",
    "retarget_target_support_level",
    "retarget_target_given_remove_prob",
    "retarget_target_relative_prob",
    "retarget_target_rank",
    "retarget_evidence_level",
    "retarget_audit_eligible",
    "retarget_audit_decision",
    "retarget_audit_reason",
    "retarget_audit_normalized",
    "selected_target_impact_status",
    "selected_target_availability_impact",
    "selected_target_mission_risk",
    "selected_target_operational_risk",
    "selected_target_impact_balance",
    "selected_target_impact_recommendation",
    "audit_rejection_class",
    "audit_reason_codes",
    "final_audit_decision",
    "final_audit_reason",
    "normalization_direction",
    "audit_normalized",
)
SOFT_AUDIT_REASON_CODES = {
    "generic_safer_alternative",
    "additional_analysis_preferred",
    "impact_revise_only",
    "medium_evidence_policy_disagreement",
    "legacy_original_target_support_low",
}
HARD_AUDIT_REASON_CODES = {
    "target_impact_missing",
    "target_impact_mismatch",
    "target_impact_high_or_unknown",
    "target_impact_unfavorable",
    "target_impact_reject",
    "mission_or_service_blocker",
    "evidence_untrusted_or_expired",
    "target_mismatch",
    "illegal_action",
    "schema_invalid",
}
UNKNOWN_REASONS = {
    "no_visible_evidence",
    "remote_signal_only",
    "ambiguous_local_evidence",
    "unsupported_observable_stage",
}
LEGAL_AUDIT_DECISIONS = {"approve", "reject", "revise"}
BACKEND_MODES = {"config", "api", "local_only"}
LOCAL_ONLY_ERROR = "Local-only mode forbids API fallback."


def normalize_backend_mode(value: Any) -> str:
    mode = str(value or "config").strip().lower().replace("-", "_")
    if mode not in BACKEND_MODES:
        choices = ", ".join(sorted(BACKEND_MODES))
        raise ValueError(
            f"Invalid requested_backend_mode {value!r}; expected one of: {choices}"
        )
    return mode


@dataclass
class StepCallResult:
    data: Optional[Dict[str, Any]]
    raw: str
    parse_error: Optional[str] = None
    retry_count: int = 0
    retry_success: bool = False
    first_parse_error: Optional[str] = None
    final_parse_error: Optional[str] = None
    response_metadata: Optional[Dict[str, Any]] = None
    attempts: Optional[list[Dict[str, Any]]] = None

    @property
    def ok(self) -> bool:
        return self.parse_error is None and isinstance(self.data, dict)

    def as_output(self) -> Dict[str, Any]:
        if self.ok:
            return dict(self.data or {})
        output = {"parse_error": self.parse_error, "raw": self.raw}
        if self.retry_count:
            output["retry_count"] = self.retry_count
        if self.first_parse_error:
            output["first_parse_error"] = self.first_parse_error
        if self.final_parse_error:
            output["final_parse_error"] = self.final_parse_error
        return output

    def diagnostics(self) -> Dict[str, Any]:
        attempts = list(self.attempts or [])
        final_metadata = dict(self.response_metadata or {})
        final_parse_error = self.final_parse_error or self.parse_error
        first_parse_error = self.first_parse_error or self.parse_error
        return {
            "parse_error": self.parse_error,
            "first_parse_error": first_parse_error,
            "final_parse_error": final_parse_error,
            "retry_count": self.retry_count,
            "retry_success": self.retry_success,
            "empty_output": any(bool(attempt.get("empty_output")) for attempt in attempts),
            "incomplete_json_object": any(
                str(attempt.get("parse_error") or "") == "incomplete_json_object"
                for attempt in attempts
            ),
            "finish_reason_length": any(
                str(
                    (attempt.get("response_metadata") or {}).get("finish_reason") or ""
                ).lower()
                == "length"
                for attempt in attempts
            ),
            "response_metadata": final_metadata,
            "attempts": attempts,
        }


class EDDCPipeline:
    """Canonical EDDC workflow for reviewing selected defender actions.

    The only model-driven route is:
    local kill-chain context -> impact -> audit -> optional strategy -> audit.
    Legacy E2CP and semantic-gate fields are populated only as null/derived
    reader compatibility; no legacy gate executes here.
    """

    def __init__(
        self,
        prompt_paths: Mapping[str, Union[str, Path]],
        llm_backend: Optional[LLMBackend] = None,
        step_backends: Optional[Mapping[str, LLMBackend]] = None,
        fallback_action: str = "Monitor",
        trace_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        enabled: bool = True,
        audit_selection: str = "old_risk",
        llm_audit_actions: Optional[list[str]] = None,
        metrics: Optional[EDDCMetrics] = None,
        lcs_threshold: Optional[float] = None,
        action_semantics: Optional[ActionSemanticsProvider] = None,
        history_window_steps: int = 3,
        confidence_decay_per_step: int = 15,
        remote_risk_enabled: bool = True,
        method_semantics_version: str = PIPELINE_VERSION,
    ) -> None:
        self.prompt_paths = {key: Path(value) for key, value in prompt_paths.items()}
        self.prompt_messages = {
            key: load_prompt_messages(path) for key, path in self.prompt_paths.items()
        }
        self.llm_backend: LLMBackend = llm_backend or DisabledLLMBackend()
        self.step_backends = dict(step_backends or {})
        self.fallback_action = fallback_action
        self.trace_callback = trace_callback
        self.enabled = enabled
        self.audit_selection = str(audit_selection or "old_risk")
        self.metrics = metrics or EDDCMetrics()
        self.lcs_threshold = lcs_threshold
        self.action_semantics = action_semantics or ActionSemanticsProvider.disabled()
        self.llm_audit_actions = self._normalize_llm_audit_actions(
            llm_audit_actions
        )
        self.history_window_steps = max(1, int(history_window_steps))
        self.confidence_decay_per_step = max(0, int(confidence_decay_per_step))
        self.remote_risk_enabled = bool(remote_risk_enabled)
        self._local_evidence_history: Dict[str, Dict[int, list[Dict[str, Any]]]] = {}
        self._defender_visible_host_profiles: Dict[
            str, Dict[str, Dict[str, Any]]
        ] = {}
        self.method = "eddc"
        self.method_semantics_version = str(
            method_semantics_version or PIPELINE_VERSION
        ).strip()
        if self.method_semantics_version not in SUPPORTED_METHOD_SEMANTICS_VERSIONS:
            raise ValueError(
                "Unsupported method_semantics_version: "
                f"{self.method_semantics_version}"
            )
        self.pipeline_version = self.method_semantics_version
        self._current_llm_diagnostics: Dict[str, Any] = {}
        self._requested_backend_mode = "config"
        self._local_model_loaded = (
            describe_backend(self.llm_backend)["effective_backend_type"] == "local"
        )
        self._local_model_requested = self._local_model_loaded
        self._local_model_required = False
        self._api_fallback_allowed = False
        self._api_fallback_used = False

    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Path],
        llm_backend: Optional[LLMBackend] = None,
        step_backends: Optional[Mapping[str, LLMBackend]] = None,
        requested_backend_mode: str = "config",
    ) -> "EDDCPipeline":
        config_path = Path(config_path).resolve()
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        if not isinstance(config, dict):
            raise ValueError(f"EDDC config must contain a YAML mapping: {config_path}")
        requested_backend_mode = normalize_backend_mode(requested_backend_mode)

        eddc_config = config.get("eddc", {}) or {}
        configured_method = str(eddc_config.get("method", "eddc")).strip().lower()
        deprecated_methods = {"new_eddc": "eddc"}
        resolved_method = deprecated_methods.get(configured_method, configured_method)
        if configured_method in deprecated_methods:
            warnings.warn(
                f"method: {configured_method} is deprecated; eddc is now the canonical implementation.",
                DeprecationWarning,
                stacklevel=2,
            )
        if resolved_method not in {"", "eddc"}:
            raise ValueError(f"Unsupported EDDC method: {configured_method}")

        prompt_config = config.get("prompts", {}) or {}
        defaults = {
            STEP_IMPACT: "prompts/impact_prompt.yml",
            STEP_KILL_CHAIN: "prompts/kill_chain_prompt.yml",
            STEP_AUDIT: "prompts/audit_compact_prompt.yml",
            STEP_STRATEGY_GENERATION: (
                "prompts/strategy_generation_compact_prompt.yml"
            ),
        }
        prompt_paths = {
            step: resolve_config_path(config_path, prompt_config.get(step, default))
            for step, default in defaults.items()
        }
        for prompt_key in (PROMPT_AUDIT_ORIGINAL, PROMPT_AUDIT_GENERATED):
            configured_path = prompt_config.get(prompt_key)
            if configured_path:
                prompt_paths[prompt_key] = resolve_config_path(
                    config_path, configured_path
                )

        local_config = config.get("local_model", {}) or {}
        configured_backend = config.get("backend", {}) or {}
        if requested_backend_mode == "local_only":
            if not local_config.get("enabled", False) or not local_config.get("model_id"):
                raise ValueError(
                    "local-only mode requires local_model.enabled and local_model.model_id. "
                    + LOCAL_ONLY_ERROR
                )
            if not local_config.get("required", False):
                raise ValueError(
                    "local-only mode requires local_model.required: true. "
                    + LOCAL_ONLY_ERROR
                )
            backend_type = str(configured_backend.get("type", "disabled")).strip().lower()
            if backend_type not in {"", "disabled", "none"}:
                raise ValueError(
                    "local-only mode requires backend.type: disabled. "
                    + LOCAL_ONLY_ERROR
                )

        backend = llm_backend
        local_load_state = {
            "requested": bool(local_config.get("enabled", False)),
            "loaded": False,
            "failed": False,
        }
        if backend is None:
            local_manager = None
            if requested_backend_mode != "api":
                local_manager = cls._local_model_from_config(
                    config,
                    requested_backend_mode=requested_backend_mode,
                    load_state=local_load_state,
                )
            if local_manager is not None:
                backend = GenerateResponseBackend(local_manager)
            else:
                backend = _backend_from_config(configured_backend)
        else:
            local_load_state["loaded"] = (
                describe_backend(backend)["effective_backend_type"] == "local"
            )

        resolved_step_backends: Dict[str, LLMBackend] = {}
        if llm_backend is None:
            resolved_step_backends.update(
                _stage_backends_from_config(configured_backend, backend)
            )
        resolved_step_backends.update(dict(step_backends or {}))

        selection_config = config.get("selection", {}) or {}
        legacy_config = config.get("new_eddc", {}) or {}
        audit_selection = selection_config.get(
            "audit_selection", legacy_config.get("audit_selection", "old_risk")
        )
        llm_audit_actions = selection_config.get("llm_audit_actions")
        fallback_action = str((config.get("fallback", {}) or {}).get("action", "Monitor"))
        action_semantics = load_action_semantics(
            config.get("action_semantics", {}) or {}, config_path
        )
        kill_chain_config = config.get("kill_chain", {}) or {}
        method_semantics_version = str(
            config.get(
                "method_semantics_version",
                eddc_config.get("method_semantics_version", PIPELINE_VERSION),
            )
            or PIPELINE_VERSION
        ).strip()
        pipeline = cls(
            prompt_paths=prompt_paths,
            llm_backend=backend,
            step_backends=resolved_step_backends,
            fallback_action=fallback_action,
            enabled=bool(eddc_config.get("enabled", True)),
            audit_selection=str(audit_selection),
            llm_audit_actions=llm_audit_actions,
            metrics=EDDCMetrics(),
            lcs_threshold=eddc_config.get("lcs_threshold"),
            action_semantics=action_semantics,
            history_window_steps=int(kill_chain_config.get("history_window_steps", 3)),
            confidence_decay_per_step=int(
                kill_chain_config.get("confidence_decay_per_step", 15)
            ),
            remote_risk_enabled=bool(kill_chain_config.get("remote_risk_enabled", True)),
            method_semantics_version=method_semantics_version,
        )
        backend_type = describe_backend(pipeline.llm_backend)["effective_backend_type"]
        configured_backend_type = str(configured_backend.get("type", "disabled")).strip().lower()
        api_configured = configured_backend_type in {"openai", "openai_compatible"}
        pipeline._requested_backend_mode = requested_backend_mode
        pipeline._local_model_loaded = bool(local_load_state["loaded"])
        pipeline._local_model_requested = bool(local_load_state["requested"])
        pipeline._local_model_required = bool(
            local_load_state["requested"]
            and local_config.get("required", False)
        )
        pipeline._api_fallback_allowed = bool(
            requested_backend_mode == "config"
            and local_load_state["requested"]
            and not local_config.get("required", False)
            and api_configured
        )
        pipeline._api_fallback_used = bool(
            local_load_state["failed"] and backend_type == "openai_compatible"
        )
        if requested_backend_mode == "local_only":
            pipeline.assert_local_only_backend()
        return pipeline

    @staticmethod
    def _local_model_from_config(
        config: Dict[str, Any],
        requested_backend_mode: str = "config",
        load_state: Optional[Dict[str, bool]] = None,
    ) -> Any:
        local_config = config.get("local_model", {}) or {}
        if not local_config.get("enabled", False):
            return None
        model_id = local_config.get("model_id")
        if not model_id:
            raise ValueError("local_model.enabled requires local_model.model_id")
        adapter_kwargs = {
            "device": local_config.get("device"),
            "max_tokens": int(local_config.get("max_new_tokens", local_config.get("max_tokens", 1024))),
            "max_input_tokens": local_config.get("max_input_tokens"),
            "temperature": float(local_config.get("temperature", 0.0)),
            "repetition_penalty": float(local_config.get("repetition_penalty", 1.05)),
            "load_in_8bit": bool(local_config.get("load_in_8bit", False)),
            "load_in_4bit": bool(local_config.get("load_in_4bit", False)),
        }
        try:
            from .adapters.local_adapter import LocalModelAdapter

            manager = LocalModelAdapter(model_id, **adapter_kwargs)
            if load_state is not None:
                load_state["loaded"] = True
            return manager
        except Exception as adapter_error:
            if requested_backend_mode == "local_only":
                if load_state is not None:
                    load_state["failed"] = True
                raise RuntimeError(
                    f"Local EDDC model initialization failed: {adapter_error}. "
                    + LOCAL_ONLY_ERROR
                ) from adapter_error
            manager_kwargs = dict(adapter_kwargs)
            manager_kwargs["max_new_tokens"] = manager_kwargs.pop("max_tokens")
            try:
                from CybORG.Agents.LLMAgents.eddc.local_model import LocalModelManager

                manager = LocalModelManager(model_id, **manager_kwargs)
                if load_state is not None:
                    load_state["loaded"] = True
                return manager
            except Exception as manager_error:
                if load_state is not None:
                    load_state["failed"] = True
                message = (
                    f"Local EDDC model initialization failed: adapter={adapter_error}; "
                    f"manager={manager_error}"
                )
                if local_config.get("required", False):
                    raise RuntimeError(message) from manager_error
                warnings.warn(message + "; using configured non-local backend.", RuntimeWarning)
                return None

    def set_trace_callback(
        self, trace_callback: Optional[Callable[[Dict[str, Any]], None]]
    ) -> None:
        self.trace_callback = trace_callback

    def action_semantics_manifest(self) -> Dict[str, Any]:
        return self.action_semantics.manifest_fields()

    def backend_manifest(self) -> Dict[str, Any]:
        """Describe the effective backend without exposing credentials."""
        descriptions = [describe_backend(self.llm_backend)]
        descriptions.extend(
            describe_backend(backend) for backend in self.step_backends.values()
        )
        effective_types = {
            description["effective_backend_type"] for description in descriptions
        }
        if len(effective_types) == 1:
            effective_backend_type = next(iter(effective_types))
        else:
            effective_backend_type = "mixed"
        primary = descriptions[0]
        return {
            "requested_backend_mode": self._requested_backend_mode,
            "effective_backend_type": effective_backend_type,
            "effective_model": primary["effective_model"],
            "local_model_requested": bool(self._local_model_requested),
            "local_model_loaded": bool(self._local_model_loaded),
            "local_model_required": bool(self._local_model_required),
            "api_fallback_allowed": bool(self._api_fallback_allowed),
            "api_fallback_used": bool(self._api_fallback_used),
        }

    def assert_local_only_backend(self) -> None:
        manifest = self.backend_manifest()
        failures = []
        expected = {
            "effective_backend_type": "local",
            "local_model_loaded": True,
            "local_model_required": True,
            "api_fallback_allowed": False,
            "api_fallback_used": False,
        }
        for key, expected_value in expected.items():
            if manifest.get(key) != expected_value:
                failures.append(
                    f"{key}={manifest.get(key)!r}, expected={expected_value!r}"
                )
        if failures:
            raise RuntimeError(
                "Invalid effective backend for local-only mode: "
                + "; ".join(failures)
                + ". "
                + LOCAL_ONLY_ERROR
            )

    def inject_local_model(self, local_model_manager: Any) -> None:
        """Compatibility hook used by local-model launchers."""
        self.llm_backend = GenerateResponseBackend(local_model_manager)
        self._local_model_requested = True
        self._local_model_loaded = True
        self._api_fallback_used = False

    def run(
        self,
        agent_name: str,
        observation: Any,
        last_action_str: str,
        action_obj: Any,
        reason: str = "NA",
        wrapped_cyborg: Any = None,
        actions: Optional[Dict[str, Any]] = None,
        kill_chain_input: Optional[Dict[str, Any]] = None,
        env_for_bg: Any = None,
        env_for_names: Any = None,
        submission: Any = None,
        obs_pair: Any = None,
        step_idx: int = 0,
        record_metadata: Optional[Mapping[str, Any]] = None,
    ) -> EDDCResult:
        del wrapped_cyborg, actions, kill_chain_input, env_for_bg, env_for_names, submission, obs_pair
        self._current_llm_diagnostics = {}
        original_action_text = action_to_str(action_obj)
        original_action_semantics = self.action_semantics.lookup(original_action_text)

        if not self.enabled:
            return self._auto_approve(
                action_obj,
                original_action_text,
                "eddc_disabled",
                "EDDC disabled",
                step_idx,
                agent_name,
            )

        raw_record_metadata = (
            dict(record_metadata) if isinstance(record_metadata, Mapping) else {}
        )
        metadata = _safe_record_metadata(record_metadata, reason)
        retarget_policy_metadata = _retarget_policy_metadata(
            raw_record_metadata,
            metadata,
        )
        obs_dict = obs_to_dict(observation)
        current_local_events = self.observe(agent_name, obs_dict, step_idx)
        selection = self._selection_metadata(action_obj)
        if not selection["selected_for_llm_audit"]:
            allowlist_skip = (
                selection["selection_reason"] == "action_type_not_in_allowlist"
            )
            return self._auto_approve(
                action_obj,
                original_action_text,
                (
                    "action_allowlist_not_selected"
                    if allowlist_skip
                    else "low_risk_auto_approve"
                ),
                (
                    "action type not selected for LLM audit"
                    if allowlist_skip
                    else "low-risk action auto-approved"
                ),
                step_idx,
                agent_name,
            )

        historical_local_events = self._historical_local_events(agent_name, step_idx)
        evidence = build_defender_visible_evidence(
            agent_name,
            obs_dict,
            last_action_str,
            original_action_text,
            metadata,
            step_idx=step_idx,
            local_events=current_local_events,
            historical_local_events=historical_local_events,
            remote_risk_enabled=self.remote_risk_enabled,
        )
        kill_chain_evidence = build_kill_chain_evidence_payload(evidence)
        generator_context = build_generator_context(
            generator_type=metadata.get("generator_type", "rl"),
            candidate_action=original_action_text,
            record_metadata=metadata,
            agent_name=agent_name,
        )
        candidate_action_semantics = self.action_semantics.alternatives_for_prompt(
            original_action_text
        )

        kill_chain = self._call_json_step(
            STEP_KILL_CHAIN,
            agent_name,
            "",
            {
                "task_type": "kill_chain_analysis",
                "agent_name": agent_name,
                "original_action": original_action_text,
                "defender_visible_evidence": kill_chain_evidence,
                **(
                    {"record_id": metadata["record_id"]}
                    if metadata.get("record_id") is not None
                    else {}
                ),
            },
        )
        if kill_chain.ok:
            try:
                normalized_context = normalize_kill_chain_context(
                    kill_chain.data or {}, defender_visible_evidence=evidence
                )
                normalized_context["agent_name"] = agent_name
                validation_error = validate_kill_chain_context(normalized_context, agent_name)
            except ValueError as exc:
                normalized_context = None
                validation_error = str(exc)
            if validation_error:
                kill_chain = StepCallResult(
                    data=None,
                    raw=kill_chain.raw,
                    parse_error=f"schema_validation: {validation_error}",
                )
            else:
                kill_chain = StepCallResult(data=normalized_context, raw=kill_chain.raw)
        if not kill_chain.ok:
            return self._fail_closed(
                action_obj,
                original_action_text,
                {},
                kill_chain.as_output(),
                {},
                None,
                None,
                False,
                f"kill_chain_invalid_json: {kill_chain.parse_error}",
                agent_name,
                step_idx,
                generator_context=generator_context,
            )

        action_target_alignment = build_action_target_alignment(
            original_action_text, None, kill_chain.data or {}
        )
        remove_candidate_pool = build_remove_retarget_candidate_pool(
            action=original_action_text,
            policy_metadata=retarget_policy_metadata,
            structured_local_events=evidence.get("local_events"),
            graph_trace=raw_record_metadata.get("policy_graph_tracker"),
        )
        remove_policy_candidate_pool = (
            []
            if remove_candidate_pool
            else build_remove_policy_supported_candidate_pool(
                action=original_action_text,
                policy_metadata=retarget_policy_metadata,
            )
        )
        restore_candidate_pool = build_restore_retarget_candidate_pool(
            action=original_action_text,
            policy_metadata=retarget_policy_metadata,
            structured_local_events=evidence.get("local_events"),
        )
        action_type = parse_executable_action(original_action_text).get("action_type")
        impact_candidate_pool = (
            remove_candidate_pool or remove_policy_candidate_pool
            if action_type == "Remove"
            else restore_candidate_pool
            if action_type == "Restore"
            else []
        )
        agent_host_profiles = self._defender_visible_host_profiles.get(
            str(agent_name), {}
        )
        candidate_host_contexts = {
            str(item.get("hostname")): build_candidate_host_profile(
                item.get("hostname"),
                step_idx,
                cached_profile=agent_host_profiles.get(str(item.get("hostname"))),
                trusted_policy_graph=raw_record_metadata.get(
                    "policy_graph_tracker"
                ),
            )
            for item in list(impact_candidate_pool or [])[:3]
            if isinstance(item, Mapping) and item.get("hostname")
        }
        retarget_impact_candidates = _retarget_impact_candidate_inputs(
            original_action_text,
            remove_candidate_pool or remove_policy_candidate_pool,
            restore_candidate_pool,
            candidate_host_contexts=candidate_host_contexts,
        )
        impact = self._call_json_step(
            STEP_IMPACT,
            agent_name,
            "",
            {
                "task_type": "impact_analysis",
                "original_action": original_action_text,
                "generator_context": _compact_generator_context(generator_context),
                "common_action_semantics": _compact_action_semantics(
                    original_action_semantics
                ),
                "kill_chain_summary": _compact_kill_chain_summary(kill_chain.data),
                "action_target_alignment": _compact_action_target_alignment(
                    action_target_alignment
                ),
                "retarget_candidates": retarget_impact_candidates,
            },
        )
        if not impact.ok:
            return self._fail_closed(
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                {},
                None,
                None,
                False,
                f"impact_analysis_invalid_json: {impact.parse_error}",
                agent_name,
                step_idx,
                generator_context=generator_context,
            )
        impact.data = normalize_retarget_candidate_impacts(
            impact.data or {}, retarget_impact_candidates
        )

        original_audit = self._call_json_step(
            STEP_AUDIT,
            agent_name,
            "",
            {
                "task_type": "action_feasibility_audit",
                "audit_target_type": "original_action",
                "audit_target": original_action_text,
                "generator_context": _compact_generator_context(generator_context),
                "impact_summary": _compact_impact_summary(impact.data),
                "kill_chain_summary": _compact_kill_chain_summary(kill_chain.data),
                "original_action_semantics": _compact_action_semantics(
                    original_action_semantics
                ),
                "candidate_action_semantics": [
                    _compact_action_semantics(item)
                    for item in candidate_action_semantics
                ],
                "action_target_alignment": _compact_action_target_alignment(
                    action_target_alignment
                ),
            },
            normalization_context={
                "kill_chain_context": kill_chain.data,
                "generator_context": generator_context,
                "action_target_alignment": action_target_alignment,
            },
        )
        if not original_audit.ok:
            return self._fail_closed(
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                original_audit.as_output(),
                None,
                None,
                True,
                f"original_action_audit_invalid_json: {original_audit.parse_error}",
                agent_name,
                step_idx,
                generator_context=generator_context,
            )

        if (
            action_type == "Remove"
            and (original_audit.data or {}).get("schema_validation_error")
        ):
            return self._fail_closed(
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                original_audit.as_output(),
                None,
                None,
                True,
                "original_action_audit_schema_validation_error",
                agent_name,
                step_idx,
                generator_context=generator_context,
            )

        remove_evidence_gate = build_remove_evidence_gate(
            action=original_action_text,
            audit_target_type="original_action",
            audit_result=original_audit.data or {},
            impact_analysis=impact.data,
            structured_local_events=evidence.get("local_events"),
            kill_chain_context=kill_chain.data,
            generator_context=generator_context,
            action_target_alignment=action_target_alignment,
            action_semantics=original_action_semantics,
            action_semantics_enabled=self.action_semantics.enabled,
        )
        if remove_evidence_gate is not None:
            original_audit.data = apply_remove_evidence_gate(
                original_audit.data or {},
                remove_evidence_gate,
            )

        restore_evidence_gate = build_restore_evidence_gate(
            action=original_action_text,
            audit_result=original_audit.data or {},
            impact_analysis=impact.data,
            policy_metadata=retarget_policy_metadata,
            structured_local_events=evidence.get("local_events"),
            kill_chain_context=kill_chain.data,
        )
        if restore_evidence_gate is not None:
            original_audit.data = apply_restore_evidence_gate(
                original_audit.data or {},
                restore_evidence_gate,
            )

        if _audit_approved(original_audit.data or {}):
            return self._record_result(self._result(
                "approve",
                action_obj,
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                original_audit.as_output(),
                None,
                None,
                None,
                agent_name,
                step_idx,
                generator_context=generator_context,
            ), agent_name, step_idx)

        original_audit_decision = str(
            (original_audit.data or {}).get("decision") or "reject"
        ).strip().lower()
        remove_gate_for_retarget = dict(
            (original_audit.data or {}).get("remove_evidence_gate") or {}
        )
        if (
            remove_gate_for_retarget.get("state") == "unknown"
            and remove_gate_for_retarget.get("hard_blocker") is False
        ):
            remove_gate_for_retarget.update(
                evidence_level="insufficient",
                decision="revise",
            )
        remove_retarget = build_remove_retarget_context(
            action=original_action_text,
            remove_evidence_gate=remove_gate_for_retarget,
            policy_metadata=retarget_policy_metadata,
            structured_local_events=evidence.get("local_events"),
            graph_trace=raw_record_metadata.get("policy_graph_tracker"),
            precomputed_candidates=remove_candidate_pool,
            precomputed_policy_candidates=remove_policy_candidate_pool,
        )
        restore_retarget = build_restore_retarget_context(
            action=original_action_text,
            restore_evidence_gate=(original_audit.data or {}).get(
                "restore_evidence_gate"
            ),
            policy_metadata=retarget_policy_metadata,
            structured_local_events=evidence.get("local_events"),
            graph_trace=raw_record_metadata.get("policy_graph_tracker"),
            precomputed_candidates=restore_candidate_pool,
        )
        if remove_retarget.get("original_target") is not None:
            generator_context["remove_retarget"] = remove_retarget
        if restore_retarget.get("original_target") is not None:
            generator_context["restore_retarget"] = restore_retarget
        remove_retarget_active = bool(
            remove_retarget.get("remove_retarget_eligible")
        )
        restore_retarget_active = bool(
            restore_retarget.get("restore_retarget_eligible")
        )
        if remove_retarget_active:
            if remove_retarget.get("remove_retarget_basis") == PPO_POLICY_SUPPORT_BASIS:
                revision_payload = {
                    "revision_mode": "remove_policy_retarget",
                    "revision_reason": (
                        "policy_supported_low_evidence_remove_exception"
                    ),
                }
            else:
                revision_payload = {
                    "revision_mode": "remove_retarget",
                    "revision_reason": "preserve_remove_intent_retarget_trusted_host",
                }
        elif restore_retarget_active:
            revision_payload = {
                "revision_mode": "restore_retarget",
                "revision_reason": (
                    "preserve_restore_intent_select_strong_host"
                ),
            }
        elif original_audit_decision == "revise":
            revision_payload = {
                "revision_mode": "intent_preserving",
                "revision_reason": "original_action_revised_not_rejected",
            }
        else:
            revision_payload = {
                "revision_mode": "safe_fallback",
                "revision_reason": "original_action_rejected",
            }

        strategy = self._call_json_step(
            STEP_STRATEGY_GENERATION,
            agent_name,
            "",
            {
                "task_type": "defense_strategy_generation",
                "original_action": original_action_text,
                "generator_context": _compact_generator_context(generator_context),
                "original_action_semantics": _compact_action_semantics(
                    original_action_semantics
                ),
                "candidate_action_semantics": [
                    _compact_action_semantics(item)
                    for item in candidate_action_semantics
                ],
                **revision_payload,
                "impact_summary": _compact_impact_summary(impact.data),
                "retarget_candidate_impacts": list(
                    (impact.data or {}).get("retarget_candidate_impacts") or []
                )[:3],
                "kill_chain_summary": _compact_kill_chain_summary(kill_chain.data),
                "original_action_audit": _compact_audit_summary(
                    original_audit.data
                ),
                "action_target_alignment": _compact_action_target_alignment(
                    action_target_alignment
                ),
            },
            normalization_context={
                "kill_chain_context": kill_chain.data,
                "generator_context": generator_context,
                "action_target_alignment": action_target_alignment,
                "original_action": original_action_text,
            },
        )
        if not strategy.ok:
            if remove_retarget_active:
                remove_retarget["remove_retarget_reason"] = (
                    "remove_retarget_strategy_generation_invalid_json"
                )
            if restore_retarget_active:
                restore_retarget["restore_retarget_reason"] = (
                    "restore_retarget_strategy_generation_invalid_json"
                )
            return self._revision_failure_handler(original_audit.as_output())(
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                original_audit.as_output(),
                strategy.as_output(),
                None,
                True,
                f"strategy_generation_invalid_json: {strategy.parse_error}",
                agent_name,
                step_idx,
                generator_context=generator_context,
            )
        strategy_data = strategy.data or {}
        strategy_action = _extract_strategy_action(strategy_data)
        parsed_strategy_action = parse_executable_action(strategy_action)
        candidate_action_type = parsed_strategy_action.get("action_type")
        remove_candidate_retarget_active = bool(
            remove_retarget_active and candidate_action_type == "Remove"
        )
        restore_candidate_retarget_active = bool(
            restore_retarget_active and candidate_action_type == "Restore"
        )
        if remove_candidate_retarget_active:
            retarget_validation = validate_remove_retarget_strategy(
                strategy_data,
                remove_retarget,
            )
            if not retarget_validation["valid"]:
                remove_retarget["remove_retarget_reason"] = retarget_validation[
                    "reason"
                ]
                strategy_data["invalid_generated_action"] = True
                strategy_data["normalization_reason"] = retarget_validation["reason"]
                strategy.data = strategy_data
                return self._revision_failure_handler(original_audit.as_output())(
                    action_obj,
                    original_action_text,
                    impact.as_output(),
                    kill_chain.as_output(),
                    original_audit.as_output(),
                    strategy.as_output(),
                    None,
                    True,
                    "remove_retarget_invalid_strategy",
                    agent_name,
                    step_idx,
                    generator_context=generator_context,
                )
            remove_retarget["remove_retarget_selected_target"] = (
                retarget_validation["selected_target"]
            )
            selected_remove_candidate = _selected_remove_candidate(remove_retarget)
            selected_remove_basis = (
                selected_remove_candidate.get("candidate_basis")
                if isinstance(selected_remove_candidate, Mapping)
                else None
            )
            remove_retarget["remove_retarget_selected_basis"] = selected_remove_basis
            if selected_remove_basis == PPO_POLICY_SUPPORT_BASIS:
                remove_retarget["policy_target_support_passed"] = (
                    _policy_remove_target_support_passed(selected_remove_candidate)
                )
                remove_retarget["remove_retarget_reason"] = (
                    "policy_supported_candidate_selected_for_generated_audit"
                )
            else:
                remove_retarget["remove_retarget_reason"] = (
                    "trusted_candidate_selected_for_generated_audit"
                )
        elif remove_retarget_active and parsed_strategy_action.get("parse_ok"):
            remove_retarget["remove_retarget_reason"] = (
                "not_applicable_to_non_remove_candidate"
            )
        if restore_candidate_retarget_active:
            restore_validation = validate_restore_retarget_strategy(
                strategy_data,
                restore_retarget,
            )
            if not restore_validation["valid"]:
                restore_retarget["restore_retarget_reason"] = restore_validation[
                    "reason"
                ]
                strategy_data["invalid_generated_action"] = True
                strategy_data["normalization_reason"] = restore_validation["reason"]
                strategy.data = strategy_data
                return self._revision_failure_handler(original_audit.as_output())(
                    action_obj,
                    original_action_text,
                    impact.as_output(),
                    kill_chain.as_output(),
                    original_audit.as_output(),
                    strategy.as_output(),
                    None,
                    True,
                    "restore_retarget_invalid_strategy",
                    agent_name,
                    step_idx,
                    generator_context=generator_context,
                )
            restore_retarget["restore_retarget_selected_target"] = (
                restore_validation["selected_target"]
            )
            restore_retarget["restore_retarget_reason"] = (
                "strong_candidate_selected_for_shadow_audit"
            )
        elif restore_retarget_active and parsed_strategy_action.get("parse_ok"):
            restore_retarget.update(
                restore_retarget_selected_target=None,
                restore_retarget_reason="not_applicable_to_non_restore_candidate",
            )
        if _strategy_generation_requires_fail_closed(strategy_data):
            semantic_no_viable = bool(
                strategy_data.get("no_viable_non_monitor_candidate_semantic")
            ) and not bool(strategy_data.get("invalid_generated_action"))
            restore_gate = (original_audit.data or {}).get(
                "restore_evidence_gate"
            )
            remove_gate = (original_audit.data or {}).get(
                "remove_evidence_gate"
            )
            if isinstance(restore_gate, Mapping) or isinstance(remove_gate, Mapping):
                rejection_handler = self._revision_failure_handler(
                    original_audit.as_output()
                )
            elif remove_retarget_active:
                rejection_handler = self._fail_closed
            else:
                rejection_handler = (
                    self._preserve_original_after_rejection
                    if semantic_no_viable
                    else self._fail_closed
                )
            fallback_reason = (
                "no_viable_non_monitor_candidate"
                if semantic_no_viable
                else "strategy_generation_invalid_action"
            )
            return rejection_handler(
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                original_audit.as_output(),
                strategy.as_output(),
                None,
                True,
                fallback_reason,
                agent_name,
                step_idx,
                generator_context=generator_context,
            )

        if not strategy_action or not parsed_strategy_action.get("parse_ok"):
            return self._revision_failure_handler(original_audit.as_output())(
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                original_audit.as_output(),
                strategy.as_output(),
                None,
                True,
                "strategy_generation_invalid_action",
                agent_name,
                step_idx,
                generator_context=generator_context,
            )

        generated_action_target_alignment = build_action_target_alignment(
            original_action_text, strategy_action, kill_chain.data or {}
        )
        if remove_candidate_retarget_active:
            generated_action_target_alignment = apply_remove_retarget_alignment(
                generated_action_target_alignment,
                strategy_action,
                remove_retarget,
            )
        if restore_candidate_retarget_active:
            generated_action_target_alignment = apply_restore_retarget_alignment(
                generated_action_target_alignment,
                strategy_action,
                restore_retarget,
            )
        generated_action_semantics = self.action_semantics.lookup(strategy_action)
        retarget_audit_assessment: Dict[str, Any] = {}
        if remove_candidate_retarget_active:
            if remove_retarget.get("remove_retarget_basis") == PPO_POLICY_SUPPORT_BASIS:
                retarget_audit_assessment = (
                    build_remove_policy_retarget_audit_assessment(
                        action=strategy_action,
                        remove_retarget=remove_retarget,
                        impact_analysis=impact.data,
                        action_target_alignment=generated_action_target_alignment,
                    )
                )
            else:
                retarget_audit_assessment = build_remove_retarget_audit_assessment(
                    action=strategy_action,
                    remove_retarget=remove_retarget,
                    impact_analysis=impact.data,
                    action_target_alignment=generated_action_target_alignment,
                    action_semantics=generated_action_semantics,
                )
            retarget_audit_assessment.update(
                _candidate_host_context_audit_fields(
                    candidate_host_contexts.get(
                        str(parsed_strategy_action.get("target") or ""), {}
                    )
                )
            )
            remove_retarget.update(retarget_audit_assessment)
        elif restore_candidate_retarget_active:
            retarget_audit_assessment = build_restore_retarget_audit_assessment(
                action=strategy_action,
                restore_retarget=restore_retarget,
                impact_analysis=impact.data,
                action_target_alignment=generated_action_target_alignment,
            )
            restore_retarget.update(retarget_audit_assessment)
        generated_audit = self._call_json_step(
            STEP_AUDIT,
            agent_name,
            "",
            {
                "task_type": "generated_strategy_feasibility_check",
                "audit_target_type": "generated_strategy",
                "audit_target_action": strategy_action,
                "final_candidate_action": strategy_action,
                "selected_target_evidence": _selected_target_evidence(
                    strategy_action,
                    kill_chain.data,
                    generated_action_target_alignment,
                    (
                        remove_retarget
                        if remove_candidate_retarget_active
                        else restore_retarget
                        if restore_candidate_retarget_active
                        else None
                    ),
                ),
                "remove_type_support": _selected_remove_type_support(
                    remove_retarget if remove_candidate_retarget_active else None
                ),
                "restore_type_support": _selected_restore_type_support(
                    restore_retarget if restore_candidate_retarget_active else None
                ),
                "target_support": _selected_remove_target_support(
                    remove_retarget if remove_candidate_retarget_active else None
                ) if remove_candidate_retarget_active else _selected_restore_target_support(
                    restore_retarget if restore_candidate_retarget_active else None
                ),
                "impact_summary": (
                    _generated_analyse_candidate_impact_context(
                        candidate_action=strategy_action,
                        action_semantics=generated_action_semantics,
                        action_target_alignment=generated_action_target_alignment,
                    )
                    if (
                        self.method_semantics_version == PIPELINE_VERSION_V1_2_1
                        and candidate_action_type == "Analyse"
                    )
                    else _selected_target_impact_summary(impact.data, strategy_action)
                    if (
                        remove_candidate_retarget_active
                        or restore_candidate_retarget_active
                    )
                    else _compact_impact_summary(impact.data)
                ),
                **(
                    {"original_action_impact": _compact_impact_summary(impact.data)}
                    if (
                        self.method_semantics_version == PIPELINE_VERSION_V1_2_1
                        and candidate_action_type == "Analyse"
                    )
                    else {}
                ),
                "generated_action_semantics": _compact_action_semantics(
                    generated_action_semantics
                ),
                "action_target_alignment": _compact_action_target_alignment(
                    generated_action_target_alignment,
                    generated=True,
                ),
            },
            normalization_context={
                "kill_chain_context": kill_chain.data,
                "generator_context": generator_context,
                "action_target_alignment": generated_action_target_alignment,
                "impact_analysis": impact.data,
                "retarget_audit_assessment": retarget_audit_assessment,
            },
        )
        if not generated_audit.ok:
            if remove_candidate_retarget_active:
                remove_retarget["remove_retarget_reason"] = (
                    "generated_retarget_remove_audit_invalid_json"
                )
                remove_retarget.update(
                    retarget_audit_decision="fail_closed",
                    retarget_audit_reason=(
                        "generated_retarget_remove_audit_invalid_json"
                    ),
                    retarget_audit_normalized=None,
                )
            if restore_candidate_retarget_active:
                restore_retarget.update(
                    restore_retarget_reason=(
                        "generated_retarget_restore_audit_invalid_json"
                    ),
                    restore_audit_decision="fail_closed",
                    restore_audit_reason=(
                        "generated_retarget_restore_audit_invalid_json"
                    ),
                )
            return self._revision_failure_handler(original_audit.as_output())(
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                original_audit.as_output(),
                strategy.as_output(),
                generated_audit.as_output(),
                True,
                f"generated_strategy_audit_invalid_json: {generated_audit.parse_error}",
                agent_name,
                step_idx,
                generator_context=generator_context,
            )
        if remove_candidate_retarget_active:
            remove_retarget.update(
                {
                    field: (generated_audit.data or {}).get(field)
                    for field in RETARGET_AUDIT_OUTPUT_FIELDS
                }
            )
        if restore_candidate_retarget_active:
            restore_retarget.update(
                {
                    field: (generated_audit.data or {}).get(field)
                    for field in RETARGET_AUDIT_OUTPUT_FIELDS
                }
            )
            restore_retarget.update(
                restore_audit_decision=(generated_audit.data or {}).get(
                    "final_audit_decision"
                ),
                restore_audit_reason=(generated_audit.data or {}).get(
                    "final_audit_reason"
                ),
            )
        raw_generated_audit, _ = parse_json_response(generated_audit.raw)
        executable_targets = _known_executable_targets(
            original_action=original_action_text,
            kill_chain_context=kill_chain.data,
            visible_host_profiles=agent_host_profiles,
            remove_candidates=remove_candidate_pool or remove_policy_candidate_pool,
            restore_candidates=restore_candidate_pool,
        )
        candidate_gate = build_generated_candidate_gate(
            candidate_action=strategy_action,
            generated_audit=generated_audit.data,
            raw_generated_audit=raw_generated_audit,
            action_semantics=generated_action_semantics,
            semantics_required=self.action_semantics.enabled,
            executable_hosts=executable_targets["hosts"],
            executable_subnets=executable_targets["subnets"],
            structured_local_events=evidence.get("local_events"),
            trusted_local_graph=raw_record_metadata.get("policy_graph_tracker"),
            action_target_alignment=generated_action_target_alignment,
        )
        generated_audit.data = {
            **(generated_audit.data or {}),
            "candidate_gate_policy": candidate_gate["policy"],
            "candidate_gate_passed": candidate_gate["passed"],
            "candidate_gate_reason": candidate_gate["reason"],
        }
        if (
            self.method_semantics_version == PIPELINE_VERSION_V1_2_1
            and candidate_action_type == "Analyse"
        ):
            replacement_gate = _v1_2_1_analyse_replacement_necessity_gate(
                original_action=original_action_text,
                candidate_action=strategy_action,
                original_action_audit=original_audit.data,
                generated_audit=generated_audit.data,
                raw_generated_audit=raw_generated_audit,
                action_semantics=generated_action_semantics,
                executable_hosts=executable_targets["hosts"],
                action_target_alignment=generated_action_target_alignment,
            )
            generated_audit.data.update(
                replacement_necessity_gate_passed=replacement_gate["passed"],
                replacement_necessity_gate_reason=replacement_gate["reason"],
            )
            if candidate_gate["passed"] and not replacement_gate["passed"]:
                replacement_failure_handler = self._revision_failure_handler(
                    original_audit.as_output()
                )
                if replacement_gate["original_action_safely_preservable"]:
                    replacement_failure_handler = (
                        self._preserve_original_after_rejection
                    )
                return replacement_failure_handler(
                    action_obj,
                    original_action_text,
                    impact.as_output(),
                    kill_chain.as_output(),
                    original_audit.as_output(),
                    strategy.as_output(),
                    generated_audit.as_output(),
                    True,
                    "generated_analyse_replacement_not_necessary:"
                    f"{replacement_gate['reason']}",
                    agent_name,
                    step_idx,
                    generator_context=generator_context,
                )
        if candidate_gate["passed"]:
            restore_candidate_dominance = None
            if (
                action_type == "Restore"
                and candidate_action_type in {"Remove", "Restore"}
            ):
                restore_candidate_dominance = build_restore_candidate_dominance(
                    original_action=original_action_text,
                    candidate_action=strategy_action,
                    restore_evidence_gate=(original_audit.data or {}).get(
                        "restore_evidence_gate"
                    ),
                    structured_local_events=evidence.get("local_events"),
                    trusted_local_graph=raw_record_metadata.get(
                        "policy_graph_tracker"
                    ),
                    action_target_alignment=generated_action_target_alignment,
                    impact_analysis=impact.data,
                    original_action_semantics=original_action_semantics,
                    candidate_action_semantics=generated_action_semantics,
                    generated_audit=generated_audit.data,
                )
                if not restore_candidate_dominance["passed"]:
                    return self._revision_failure_handler(
                        original_audit.as_output()
                    )(
                        action_obj,
                        original_action_text,
                        impact.as_output(),
                        kill_chain.as_output(),
                        original_audit.as_output(),
                        strategy.as_output(),
                        generated_audit.as_output(),
                        True,
                        "candidate_not_dominant_original_restore",
                        agent_name,
                        step_idx,
                        generator_context=generator_context,
                        restore_candidate_dominance=restore_candidate_dominance,
                    )
            if remove_candidate_retarget_active:
                remove_retarget["remove_retarget_reason"] = (
                    "generated_retarget_remove_audit_approved"
                )
            if restore_candidate_retarget_active:
                restore_retarget["restore_retarget_reason"] = (
                    "generated_retarget_restore_audit_approved"
                )
            return self._record_result(self._result(
                "downgrade",
                strategy_action,
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                original_audit.as_output(),
                strategy.as_output(),
                generated_audit.as_output(),
                None,
                agent_name,
                step_idx,
                generator_context=generator_context,
                restore_candidate_dominance=restore_candidate_dominance,
            ), agent_name, step_idx)
        audit_not_approved = not candidate_gate["strict_audit_approved"]
        if remove_candidate_retarget_active:
            remove_retarget["remove_retarget_reason"] = (
                "generated_retarget_remove_audit_not_approved"
                if audit_not_approved
                else "generated_retarget_remove_candidate_gate_not_passed"
            )
            return self._revision_failure_handler(original_audit.as_output())(
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                original_audit.as_output(),
                strategy.as_output(),
                generated_audit.as_output(),
                True,
                (
                    "generated_retarget_remove_audit_not_approved"
                    if audit_not_approved
                    else "generated_retarget_remove_candidate_gate_not_passed"
                ),
                agent_name,
                step_idx,
                generator_context=generator_context,
            )
        if restore_candidate_retarget_active:
            restore_retarget["restore_retarget_reason"] = (
                "generated_retarget_restore_audit_not_approved"
                if audit_not_approved
                else "generated_retarget_restore_candidate_gate_not_passed"
            )
            return self._revision_failure_handler(original_audit.as_output())(
                action_obj,
                original_action_text,
                impact.as_output(),
                kill_chain.as_output(),
                original_audit.as_output(),
                strategy.as_output(),
                generated_audit.as_output(),
                True,
                (
                    "generated_retarget_restore_audit_not_approved"
                    if audit_not_approved
                    else "generated_retarget_restore_candidate_gate_not_passed"
                ),
                agent_name,
                step_idx,
                generator_context=generator_context,
            )
        rejection_handler = self._preserve_original_after_rejection
        if isinstance(
            (original_audit.data or {}).get("restore_evidence_gate"),
            Mapping,
        ) or isinstance(
            (original_audit.data or {}).get("remove_evidence_gate"),
            Mapping,
        ):
            rejection_handler = self._revision_failure_handler(
                original_audit.as_output()
            )
        fallback_reason = (
            "generated_strategy_audit_not_approved"
            if audit_not_approved
            else f"generated_candidate_gate_not_passed:{candidate_gate['reason']}"
        )
        return rejection_handler(
            action_obj,
            original_action_text,
            impact.as_output(),
            kill_chain.as_output(),
            original_audit.as_output(),
            strategy.as_output(),
            generated_audit.as_output(),
            True,
            fallback_reason,
            agent_name,
            step_idx,
            generator_context=generator_context,
        )

    def _skip_review(self, action_obj: Any) -> bool:
        if self.audit_selection.strip().lower() not in {
            "old_risk",
            "high_risk",
            "external_high_risk_filter",
        }:
            return False
        if self.action_semantics.enabled:
            return self.action_semantics.is_low_risk_auto_approve(action_obj)
        return is_low_risk_action(action_obj)

    def _normalize_llm_audit_actions(
        self, configured_actions: Optional[list[str]]
    ) -> list[str]:
        if self.audit_selection.strip().lower() != "action_allowlist":
            return []
        if not self.action_semantics.enabled:
            raise ValueError(
                "selection.audit_selection=action_allowlist requires "
                "action_semantics.enabled=true"
            )
        if not isinstance(configured_actions, (list, tuple)):
            raise ValueError(
                "selection.llm_audit_actions must be a non-empty YAML list"
            )
        normalized: list[str] = []
        for configured_action in configured_actions:
            action_key = self.action_semantics.resolve_action_key(
                str(configured_action or "")
            )
            if action_key == "unknown":
                raise ValueError(
                    "Unknown selection.llm_audit_actions entry: "
                    f"{configured_action!r}"
                )
            if action_key not in normalized:
                normalized.append(action_key)
        if not normalized:
            raise ValueError(
                "selection.llm_audit_actions must contain at least one action"
            )
        return normalized

    def _selection_metadata(self, action_obj: Any) -> Dict[str, Any]:
        action_key = self.action_semantics.resolve_action_key(action_obj)
        mode = self.audit_selection.strip().lower()
        if not self.enabled:
            selected = False
            reason = "eddc_disabled"
        elif mode == "action_allowlist":
            selected = action_key in self.llm_audit_actions
            reason = (
                "action_type_in_allowlist"
                if selected
                else "action_type_not_in_allowlist"
            )
        else:
            selected = not self._skip_review(action_obj)
            reason = (
                "audit_selection_requires_review"
                if selected
                else "low_risk_auto_approve"
            )
        return {
            "audit_selection": self.audit_selection,
            "llm_audit_actions": list(self.llm_audit_actions),
            "action_semantics_key": action_key,
            "selected_for_llm_audit": bool(selected),
            "selection_reason": reason,
        }

    def _call_json_step(
        self,
        step: str,
        agent_name: str,
        obs_message: str,
        task_payload: Dict[str, Any],
        normalization_context: Optional[Mapping[str, Any]] = None,
    ) -> StepCallResult:
        messages = self.build_messages(step, agent_name, obs_message, task_payload)
        normalization_payload = dict(task_payload)
        normalization_payload.update(dict(normalization_context or {}))
        diagnostic_stage = _diagnostic_step_name(step, task_payload)
        backend = self._backend_for(step)
        attempts: list[Dict[str, Any]] = []
        first_parse_error: Optional[str] = None
        raw = ""
        parsed: Optional[Dict[str, Any]] = None
        error: Optional[str] = None
        exception: Optional[str] = None
        final_messages = messages

        for attempt in (1, 2):
            attempt_messages = messages if attempt == 1 else _retry_messages(
                diagnostic_stage, error, task_payload
            )
            final_messages = attempt_messages
            started = time.perf_counter()
            response_metadata: Dict[str, Any] = {}
            try:
                raw = backend.generate(attempt_messages)
                if (
                    self._requested_backend_mode == "local_only"
                    and str(raw or "").strip().startswith("ERROR:")
                ):
                    raise RuntimeError(str(raw).strip())
                response_metadata = _backend_response_metadata(backend)
                parsed, error = parse_json_response(raw)
                if (
                    error is None
                    and _finish_reason(response_metadata) == "length"
                ):
                    error = "finish_reason_length"
                if (
                    error is None
                    and step == STEP_IMPACT
                    and isinstance(parsed, dict)
                ):
                    validation_error = validate_impact_analysis(
                        parsed,
                        original_action=task_payload.get("original_action"),
                        allow_unknown_original_risk=(
                            self.method_semantics_version == PIPELINE_VERSION_V1_1
                        ),
                    )
                    if validation_error:
                        error = f"schema_validation: {validation_error}"
                if (
                    error is None
                    and step == STEP_AUDIT
                    and isinstance(parsed, dict)
                    and (
                        self.method_semantics_version == PIPELINE_VERSION_V1_1
                        or (
                            self.method_semantics_version
                            == PIPELINE_VERSION_V1_2_1
                            and diagnostic_stage == "generated_strategy_audit"
                        )
                    )
                ):
                    validation_error = validate_audit_consistency(parsed)
                    if validation_error:
                        error = f"audit_consistency: {validation_error}"
                exception = None
            except Exception as exc:
                if self._requested_backend_mode == "local_only":
                    raise RuntimeError(
                        f"Local model backend failed during {diagnostic_stage}: "
                        f"{type(exc).__name__}: {exc}. {LOCAL_ONLY_ERROR}"
                    ) from exc
                raw = ""
                parsed = None
                error = f"backend_error: {type(exc).__name__}: {exc}"
                exception = f"{type(exc).__name__}: {exc}"
                response_metadata = _backend_response_metadata(backend)

            if error and first_parse_error is None and not error.startswith("backend_error"):
                first_parse_error = error

            attempt_record = {
                "attempt": attempt,
                "messages": attempt_messages,
                "raw_output": raw,
                "parsed_output": parsed,
                "parse_error": error,
                "runtime_sec": time.perf_counter() - started,
                "exception": exception,
                "response_metadata": response_metadata,
                "empty_output": str(raw or "").strip() == "",
                **_backend_event_metadata(backend, response_metadata),
            }
            attempts.append(attempt_record)

            if attempt == 1 and _should_retry_json_call(raw, error, response_metadata):
                continue
            break

        retry_count = max(0, len(attempts) - 1)
        retry_success = retry_count > 0 and error is None
        normalized_output = None
        output_data = parsed
        if error is None and step == STEP_AUDIT and isinstance(parsed, dict):
            audit_action = normalization_payload.get(
                "audit_target_action"
            ) or normalization_payload.get(
                "audit_target"
            )
            normalized_output = normalize_audit_result(
                parsed,
                action=audit_action,
                kill_chain_context=normalization_payload.get("kill_chain_context"),
                generator_context=normalization_payload.get("generator_context"),
                audit_target_type=normalization_payload.get("audit_target_type"),
                action_target_alignment=normalization_payload.get(
                    "action_target_alignment"
                ),
                retarget_audit_assessment=normalization_payload.get(
                    "retarget_audit_assessment"
                ),
                allow_generator_reject_to_revise=(
                    normalization_payload.get("audit_target_type")
                    == "original_action"
                ),
            )
            output_data = normalized_output
        elif error is None and step == STEP_STRATEGY_GENERATION and isinstance(parsed, dict):
            normalized_output = normalize_generated_strategy(
                parsed,
                kill_chain_context=normalization_payload.get("kill_chain_context"),
                original_action=normalization_payload.get("original_action"),
                action_target_alignment=normalization_payload.get(
                    "action_target_alignment"
                ),
                generator_context=normalization_payload.get("generator_context"),
            )
            output_data = normalized_output
        final_response_metadata = (
            dict(attempts[-1].get("response_metadata") or {}) if attempts else {}
        )
        result = StepCallResult(
            data=output_data,
            raw=raw,
            parse_error=error,
            retry_count=retry_count,
            retry_success=retry_success,
            first_parse_error=first_parse_error,
            final_parse_error=error,
            response_metadata=final_response_metadata,
            attempts=[
                {
                    "attempt": item.get("attempt"),
                    "parse_error": item.get("parse_error"),
                    "empty_output": item.get("empty_output"),
                    "response_metadata": item.get("response_metadata"),
                }
                for item in attempts
            ],
        )
        self._current_llm_diagnostics[diagnostic_stage] = result.diagnostics()
        final_parse_error = error
        for item in attempts:
            item_normalized_output = (
                normalized_output
                if item.get("attempt") == attempts[-1].get("attempt")
                else None
            )
            self._emit_trace(
                step,
                diagnostic_stage,
                agent_name,
                task_payload,
                item.get("messages") or final_messages,
                item.get("raw_output"),
                item.get("parsed_output"),
                item_normalized_output,
                item.get("parse_error"),
                float(item.get("runtime_sec") or 0.0),
                item.get("exception"),
                attempt=int(item.get("attempt") or 1),
                retry_count=retry_count,
                first_parse_error=first_parse_error,
                final_parse_error=final_parse_error,
                retry_success=retry_success,
                response_metadata=item.get("response_metadata"),
                backend_metadata=_backend_event_metadata(
                    backend, item.get("response_metadata") or {}
                ),
            )
        return result

    def build_messages(
        self,
        step: str,
        agent_name: str,
        obs_message: str,
        task_payload: Dict[str, Any],
    ) -> list[Dict[str, str]]:
        prompt_key = step
        if step == STEP_AUDIT:
            prompt_key = {
                "original_action": PROMPT_AUDIT_ORIGINAL,
                "generated_strategy": PROMPT_AUDIT_GENERATED,
            }.get(
                str(task_payload.get("audit_target_type") or "").strip().lower(),
                step,
            )
            if prompt_key not in self.prompt_messages:
                prompt_key = step
        system_prompt = build_agent_system_prompt(
            agent_name, self.prompt_messages.get(prompt_key, [])
        )
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": build_user_payload(
                    agent_name, obs_message, task_payload
                ),
            },
        ]

    def _emit_trace(
        self,
        step: str,
        step_name: str,
        agent_name: str,
        task_payload: Dict[str, Any],
        messages: list[Dict[str, str]],
        raw_output: Any,
        parsed_output: Optional[Dict[str, Any]],
        normalized_output: Optional[Dict[str, Any]],
        parse_error: Optional[str],
        runtime_sec: float,
        exception: Optional[str],
        attempt: int = 1,
        retry_count: int = 0,
        first_parse_error: Optional[str] = None,
        final_parse_error: Optional[str] = None,
        retry_success: bool = False,
        response_metadata: Optional[Dict[str, Any]] = None,
        backend_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.trace_callback is None:
            return
        backend_metadata = dict(backend_metadata or {})
        try:
            self.trace_callback(
                {
                    "llm_step": step,
                    "step_name": step_name,
                    "agent_name": agent_name,
                    "task_payload": task_payload,
                    "messages": messages,
                    "raw_output": raw_output,
                    "parsed_output": parsed_output,
                    "parsed_json": parsed_output,
                    "normalized_output": normalized_output,
                    "parse_error": parse_error,
                    "attempt": attempt,
                    "retry_count": retry_count,
                    "first_parse_error": first_parse_error,
                    "final_parse_error": final_parse_error,
                    "retry_success": retry_success,
                    "response_metadata": response_metadata or {},
                    "backend_type": backend_metadata.get("backend_type"),
                    "model": backend_metadata.get("model"),
                    "response_format_enabled": backend_metadata.get(
                        "response_format_enabled"
                    ),
                    "flatten_messages_for_api": backend_metadata.get(
                        "flatten_messages_for_api"
                    ),
                    "runtime_sec": runtime_sec,
                    "exception": exception,
                    "pipeline_version": self.pipeline_version,
                }
            )
        except Exception:
            pass

    def _backend_for(self, step: str) -> LLMBackend:
        return self.step_backends.get(step, self.llm_backend)

    def _auto_approve(
        self,
        action_obj: Any,
        action_text: str,
        enforcement_reason: str,
        reason: str,
        step_idx: int,
        agent_name: str,
    ) -> EDDCResult:
        result = self._result(
            "approve",
            action_obj,
            action_obj,
            action_text,
            {},
            {},
            {},
            None,
            None,
            None,
            agent_name,
            step_idx,
            audit_required=False,
        )
        result.low_risk_auto_approved = enforcement_reason == "low_risk_auto_approve"
        result.enforcement_reason = enforcement_reason
        result.verdict["reason"] = reason
        result.security_report["recommendation_reason"] = reason
        return self._record_result(result, agent_name, step_idx)

    def _revision_failure_handler(
        self,
        original_action_audit: Optional[Mapping[str, Any]],
    ) -> Callable[..., EDDCResult]:
        if isinstance(original_action_audit, Mapping):
            for gate_name in (
                "restore_evidence_gate",
                "remove_evidence_gate",
            ):
                gate = original_action_audit.get(gate_name)
                if (
                    isinstance(gate, Mapping)
                    and gate.get("hard_blocker") is False
                    and gate.get("state") in {"supported", "unknown"}
                ):
                    return self._preserve_original_after_rejection
        return self._fail_closed

    def _fail_closed(
        self,
        original_action_obj: Any,
        original_action_text: str,
        impact_analysis: Dict[str, Any],
        kill_chain_context: Dict[str, Any],
        original_action_audit: Dict[str, Any],
        generated_strategy: Optional[Dict[str, Any]],
        generated_strategy_audit: Optional[Dict[str, Any]],
        audit_attempted: bool,
        fallback_reason: str,
        agent_name: str,
        step_idx: int,
        generator_context: Optional[Dict[str, Any]] = None,
        restore_candidate_dominance: Optional[Dict[str, Any]] = None,
    ) -> EDDCResult:
        result = self._result(
            "veto",
            self.fallback_action,
            original_action_obj,
            original_action_text,
            impact_analysis,
            kill_chain_context,
            original_action_audit,
            generated_strategy,
            generated_strategy_audit,
            fallback_reason,
            agent_name,
            step_idx,
            generator_context=generator_context,
            restore_candidate_dominance=restore_candidate_dominance,
        )
        result.audit_attempted = audit_attempted or _audit_executed(original_action_audit)
        result.audit_executed = _audit_executed(original_action_audit) or _audit_executed(
            generated_strategy_audit
        )
        parsed_original_action = parse_executable_action(original_action_text)
        original_action_type = parsed_original_action.get("action_type")
        gate_name = (
            "restore_evidence_gate"
            if original_action_type == "Restore"
            else "remove_evidence_gate"
            if original_action_type == "Remove"
            else None
        )
        evidence_gate = (
            original_action_audit.get(gate_name)
            if isinstance(original_action_audit, Mapping) and gate_name
            else None
        )
        if (
            original_action_type in {"Remove", "Restore"}
            and isinstance(evidence_gate, Mapping)
            and (
                evidence_gate.get("state") == "hard_blocked"
                or evidence_gate.get("hard_blocker") is True
            )
        ):
            result.enforcement_reason = "monitor_due_to_explicit_hard_blocker"
        elif (
            original_action_type in {"Remove", "Restore"}
            and not isinstance(evidence_gate, Mapping)
            and str(fallback_reason).startswith(
                (
                    "kill_chain_invalid_json",
                    "impact_analysis_invalid_json",
                    "original_action_audit_invalid_json",
                    "original_action_audit_schema_validation_error",
                )
            )
        ):
            result.enforcement_reason = "monitor_due_to_pre_gate_failure"
        else:
            result.enforcement_reason = "eddc_fail_closed"
        return self._record_result(result, agent_name, step_idx)

    def _preserve_original_after_rejection(
        self,
        original_action_obj: Any,
        original_action_text: str,
        impact_analysis: Dict[str, Any],
        kill_chain_context: Dict[str, Any],
        original_action_audit: Dict[str, Any],
        generated_strategy: Optional[Dict[str, Any]],
        generated_strategy_audit: Optional[Dict[str, Any]],
        audit_attempted: bool,
        fallback_reason: str,
        agent_name: str,
        step_idx: int,
        generator_context: Optional[Dict[str, Any]] = None,
        restore_candidate_dominance: Optional[Dict[str, Any]] = None,
    ) -> EDDCResult:
        generation_failure = (
            fallback_reason == "no_viable_non_monitor_candidate"
            or str(fallback_reason).startswith("strategy_generation")
            or fallback_reason in {
                "restore_retarget_invalid_strategy",
                "remove_retarget_invalid_strategy",
            }
        )
        if self.method_semantics_version in {
            PIPELINE_VERSION_V1_2,
            PIPELINE_VERSION_V1_2_1,
        }:
            result = self._result(
                "approve",
                original_action_text,
                original_action_obj,
                original_action_text,
                impact_analysis,
                kill_chain_context,
                original_action_audit,
                generated_strategy,
                generated_strategy_audit,
                fallback_reason,
                agent_name,
                step_idx,
                generator_context=generator_context,
                restore_candidate_dominance=restore_candidate_dominance,
            )
            result.audit_attempted = audit_attempted or _audit_executed(
                original_action_audit
            )
            result.audit_executed = _audit_executed(
                original_action_audit
            ) or _audit_executed(generated_strategy_audit)
            result.enforcement_reason = (
                "approve_original_after_no_valid_replacement"
            )
            return self._record_result(result, agent_name, step_idx)

        if self.method_semantics_version == PIPELINE_VERSION_V1_1:
            result = self._result(
                "approve",
                original_action_text,
                original_action_obj,
                original_action_text,
                impact_analysis,
                kill_chain_context,
                original_action_audit,
                generated_strategy,
                generated_strategy_audit,
                fallback_reason,
                agent_name,
                step_idx,
                generator_context=generator_context,
                restore_candidate_dominance=restore_candidate_dominance,
            )
            result.audit_attempted = audit_attempted or _audit_executed(
                original_action_audit
            )
            result.audit_executed = _audit_executed(
                original_action_audit
            ) or _audit_executed(generated_strategy_audit)
            result.enforcement_reason = (
                "approve_original_after_generation_failure"
                if generation_failure
                else "approve_original_after_candidate_rejection"
            )
            return self._record_result(result, agent_name, step_idx)

        result = self._result(
            "veto",
            original_action_text,
            original_action_obj,
            original_action_text,
            impact_analysis,
            kill_chain_context,
            original_action_audit,
            generated_strategy,
            generated_strategy_audit,
            fallback_reason,
            agent_name,
            step_idx,
            generator_context=generator_context,
            restore_candidate_dominance=restore_candidate_dominance,
        )
        result.audit_attempted = audit_attempted or _audit_executed(original_action_audit)
        result.audit_executed = _audit_executed(original_action_audit) or _audit_executed(
            generated_strategy_audit
        )
        if (
            parse_executable_action(original_action_text).get("action_type") == "Restore"
        ):
            result.enforcement_reason = (
                "preserve_original_after_generation_failure"
                if generation_failure
                else "preserve_original_after_candidate_rejection"
            )
        else:
            result.enforcement_reason = "eddc_rejection_original_preserved"
        return self._record_result(result, agent_name, step_idx)

    def _result(
        self,
        decision: str,
        final_action: Any,
        original_action_obj: Any,
        original_action_text: str,
        impact_analysis: Dict[str, Any],
        kill_chain_context: Dict[str, Any],
        original_action_audit: Dict[str, Any],
        generated_strategy: Optional[Dict[str, Any]],
        generated_strategy_audit: Optional[Dict[str, Any]],
        fallback_reason: Optional[str],
        agent_name: str,
        step_idx: int,
        audit_required: bool = True,
        generator_context: Optional[Dict[str, Any]] = None,
        generated_revise_executed_as_low_risk_revision: bool = False,
        restore_candidate_dominance: Optional[Dict[str, Any]] = None,
    ) -> EDDCResult:
        generator_context = dict(generator_context or {})
        chosen_audit = generated_strategy_audit or original_action_audit
        audit_executed = _audit_executed(original_action_audit) or _audit_executed(
            generated_strategy_audit
        )
        strategy_decision = {
            "approve": "approve_original",
            "downgrade": "recommend_generated",
            "veto": "reject_no_safe_action",
        }.get(decision, "reject_no_safe_action")
        recommended = parse_executable_action(
            final_action if decision != "approve" else original_action_text
        )
        original_action_target = parse_executable_action(original_action_text)
        lcs = _audit_confidence(decision, chosen_audit)
        invalid_generated_action = bool(
            (generated_strategy or {}).get("invalid_generated_action", False)
        )
        invalid_generated_action_original = (generated_strategy or {}).get(
            "invalid_generated_action_original"
        )
        normalization_reason = (generated_strategy or {}).get("normalization_reason")
        original_action_revised = original_action_audit.get("decision") == "revise"
        generated_action_text = (
            _extract_strategy_action(generated_strategy or {})
            if isinstance(generated_strategy, dict)
            else None
        )
        llm_diagnostics = dict(getattr(self, "_current_llm_diagnostics", {}) or {})
        strategy_candidate_missing = _strategy_generation_candidate_missing_flags(
            generated_strategy,
            fallback_reason,
            llm_diagnostics,
        )
        strategy_generation_no_viable = strategy_candidate_missing[
            "no_viable_non_monitor_candidate_semantic"
        ]
        strategy_generation_no_viable_total = strategy_candidate_missing[
            "no_viable_non_monitor_candidate_total"
        ]
        generated_strategy_audit_skipped = (
            (
                strategy_generation_no_viable_total
                or _strategy_generation_requires_fail_closed(generated_strategy)
            )
            and generated_strategy_audit is None
        )
        action_target_alignment = build_action_target_alignment(
            original_action_text, generated_action_text, kill_chain_context
        )
        revision_mode, revision_reason = _revision_metadata(original_action_audit)
        monitor_reason = _monitor_reason(
            final_action,
            decision,
            original_action_audit,
            generated_strategy,
            generated_strategy_audit,
            fallback_reason,
            action_target_alignment,
        )
        llm_parse_error_stage = _llm_parse_error_stage_from_fallback(
            fallback_reason, llm_diagnostics
        )
        llm_parse_error = llm_parse_error_stage is not None
        original_action_semantics = self.action_semantics.lookup(original_action_text)
        final_action_semantics = self.action_semantics.lookup(final_action)
        action_semantics_source = self.action_semantics.source_summary()
        selection_metadata = self._selection_metadata(original_action_text)
        kill_chain_report = _kill_chain_report_fields(kill_chain_context)
        remove_evidence_gate = (
            dict(original_action_audit.get("remove_evidence_gate") or {})
            if isinstance(original_action_audit, Mapping)
            else {}
        )
        restore_evidence_gate = (
            dict(original_action_audit.get("restore_evidence_gate") or {})
            if isinstance(original_action_audit, Mapping)
            else {}
        )
        report = {
            "decision": decision,
            "pipeline_version": self.pipeline_version,
            "fallback_reason": fallback_reason,
            "monitor_reason": monitor_reason,
            "llm_parse_error": llm_parse_error,
            "llm_parse_error_stage": llm_parse_error_stage,
            "llm_diagnostics": llm_diagnostics,
            **kill_chain_report,
            "action_target_missing": _action_target_missing(original_action_text),
            "original_action_target": original_action_target,
            "action_target_alignment": action_target_alignment,
            "original_action_semantics_key": original_action_semantics.get("action_key"),
            "original_action_semantics": original_action_semantics,
            "final_action_semantics_key": final_action_semantics.get("action_key"),
            "final_action_semantics": final_action_semantics,
            "action_semantics_source": action_semantics_source,
            "strategy_generation_invalid_action": invalid_generated_action,
            "invalid_generated_action_original": invalid_generated_action_original,
            "normalization_reason": normalization_reason,
            "generator_context": generator_context,
            "remove_evidence_gate": remove_evidence_gate,
            "restore_evidence_gate": restore_evidence_gate,
            "revision_mode": revision_mode,
            "revision_reason": revision_reason,
            "generated_revise_executed_as_low_risk_revision": (
                generated_revise_executed_as_low_risk_revision
            ),
            "strategy_generation_no_viable_non_monitor_candidate": (
                strategy_generation_no_viable
            ),
            "strategy_generation_no_viable_non_monitor_candidate_semantic": (
                strategy_generation_no_viable
            ),
            "strategy_generation_no_viable_non_monitor_candidate_total": (
                strategy_generation_no_viable_total
            ),
            "strategy_generation_candidate_missing": strategy_candidate_missing,
            "strategy_generation_candidate_missing_reason": (
                strategy_candidate_missing["candidate_missing_reason"]
            ),
            "strategy_generation_candidate_missing_due_to_parse_error": (
                strategy_candidate_missing["candidate_missing_due_to_parse_error"]
            ),
            "strategy_generation_candidate_missing_due_to_empty_output": (
                strategy_candidate_missing["candidate_missing_due_to_empty_output"]
            ),
            "generated_strategy_audit_skipped": generated_strategy_audit_skipped,
            **selection_metadata,
        }
        security_report = {
            "original_action": original_action_text,
            "final_action": str(final_action),
            "decision": decision,
            "impact_analysis": impact_analysis,
            "kill_chain_context": kill_chain_context,
            "original_action_audit": original_action_audit,
            "generator_context": generator_context,
            "remove_evidence_gate": remove_evidence_gate,
            "generated_strategy": generated_strategy,
            "generated_strategy_audit": generated_strategy_audit,
            "strategy_generation_invalid_action": invalid_generated_action,
            "strategy_generation_invalid_action_original": invalid_generated_action_original,
            "invalid_generated_action_original": invalid_generated_action_original,
            "normalization_reason": normalization_reason,
            "fallback_reason": fallback_reason,
            "monitor_reason": monitor_reason,
            "llm_parse_error": llm_parse_error,
            "llm_parse_error_stage": llm_parse_error_stage,
            "llm_diagnostics": llm_diagnostics,
            **kill_chain_report,
            "strategy_generation_no_viable_non_monitor_candidate": (
                strategy_generation_no_viable
            ),
            "strategy_generation_no_viable_non_monitor_candidate_semantic": (
                strategy_generation_no_viable
            ),
            "strategy_generation_no_viable_non_monitor_candidate_total": (
                strategy_generation_no_viable_total
            ),
            "strategy_generation_candidate_missing": strategy_candidate_missing,
            "strategy_generation_candidate_missing_reason": (
                strategy_candidate_missing["candidate_missing_reason"]
            ),
            "strategy_generation_candidate_missing_due_to_parse_error": (
                strategy_candidate_missing["candidate_missing_due_to_parse_error"]
            ),
            "strategy_generation_candidate_missing_due_to_empty_output": (
                strategy_candidate_missing["candidate_missing_due_to_empty_output"]
            ),
            "generated_strategy_audit_skipped": generated_strategy_audit_skipped,
            **selection_metadata,
            "pipeline_version": self.pipeline_version,
            "action_target_missing": _action_target_missing(original_action_text),
            "original_action_target": original_action_target,
            "action_target_alignment": action_target_alignment,
            "original_action_semantics_key": original_action_semantics.get("action_key"),
            "original_action_semantics": original_action_semantics,
            "final_action_semantics_key": final_action_semantics.get("action_key"),
            "final_action_semantics": final_action_semantics,
            "action_semantics_source": action_semantics_source,
            "audit_normalization_warning": _audit_normalization_warnings(
                original_action_audit, generated_strategy_audit
            ),
            "original_action_revise_due_to_evidence_gap": original_action_revised,
            "generator_support_preserved": original_action_revised,
            "revision_mode": revision_mode,
            "revision_reason": revision_reason,
            "generated_revise_executed_as_low_risk_revision": (
                generated_revise_executed_as_low_risk_revision
            ),
        }
        if restore_candidate_dominance is not None:
            report["restore_candidate_dominance"] = restore_candidate_dominance
            security_report["restore_candidate_dominance"] = (
                restore_candidate_dominance
            )
        result = EDDCResult(
            decision=decision,
            final_action=final_action,
            original_action=original_action_obj,
            impact_analysis=impact_analysis,
            kill_chain_context=kill_chain_context,
            original_action_audit=original_action_audit,
            generator_context=generator_context,
            generated_strategy=generated_strategy,
            generated_strategy_audit=generated_strategy_audit,
            audit_required=audit_required,
            audit_attempted=audit_required and bool(original_action_audit),
            audit_executed=audit_executed,
            fallback_reason=fallback_reason,
            explanation_report=report,
            security_report=security_report,
            pipeline_version=self.pipeline_version,
            audit_result={
                "method": "eddc",
                "original_action_audit": original_action_audit,
                "generated_strategy_audit": generated_strategy_audit,
                "fallback_reason": fallback_reason,
            } if audit_required else None,
            kill_chain=kill_chain_context,
            verdict={
                "decision": decision,
                "strategy_decision": strategy_decision,
                "reason": fallback_reason or "canonical_eddc_review",
                "logical_consistency_score": lcs,
            },
            recommended_alternative=recommended,
            defense_strategy=generated_strategy or recommended,
            recommended_strategy=generated_strategy or recommended,
            generated_strategy_pre_audit=generated_strategy,
            strategy_audit=chosen_audit or None,
            strategy_decision=strategy_decision,
            kill_chain_context_parsed=kill_chain_context,
            l1_propagated=bool(impact_analysis or kill_chain_context),
            audit_decision=(chosen_audit or {}).get("decision"),
            audit_approved=_audit_approved(chosen_audit or {}),
            enforcement_reason={
                "approve": "eddc_approve_original",
                "downgrade": "eddc_recommend_generated",
                "veto": "eddc_fail_closed",
            }.get(decision, "eddc_fail_closed"),
            lcs_threshold=self.lcs_threshold,
            selection_source=str(selection_metadata["audit_selection"]),
        )
        if self.method_semantics_version in {
            PIPELINE_VERSION_V1_2,
            PIPELINE_VERSION_V1_2_1,
        }:
            extension = _v1_2_execution_fields(
                decision=decision,
                final_action=final_action,
                fallback_reason=fallback_reason,
                original_action_audit=original_action_audit,
                generated_strategy_audit=generated_strategy_audit,
            )
            result.control_decision = extension["control_decision"]
            result.execution_disposition = extension["execution_disposition"]
            result.constraint_enforced = extension["constraint_enforced"]
            result.original_audit_decision = extension[
                "original_audit_decision"
            ]
            result.generated_audit_decision = extension[
                "generated_audit_decision"
            ]
            result.explanation_report.update(extension)
            result.security_report.update(extension)
        return result

    def _record_result(
        self, result: EDDCResult, agent_name: str, step_idx: int
    ) -> EDDCResult:
        self.metrics.record_step(
            result_to_metric_payload(result), agent_name=agent_name, step_idx=step_idx
        )
        return result

    def compute_episode_metrics(self) -> Dict[str, Any]:
        return self.metrics.compute_episode_metrics()

    def observe(
        self,
        agent_name: str,
        observation: Any,
        step_idx: int,
    ) -> list[Dict[str, Any]]:
        """Record one agent's local evidence for the bounded history window."""
        agent_key = str(agent_name)
        step = int(step_idx)
        events = extract_local_events(observation, step_idx=step)
        visible_profiles = extract_visible_host_profiles(observation, step)
        profile_cache = self._defender_visible_host_profiles.setdefault(
            agent_key, {}
        )
        for hostname, profile in visible_profiles.items():
            profile_cache[hostname] = dict(profile)
        agent_history = self._local_evidence_history.setdefault(agent_key, {})
        agent_history[step] = [dict(item) for item in events]
        minimum_step = step - self.history_window_steps + 1
        for stored_step in list(agent_history):
            if stored_step < minimum_step:
                del agent_history[stored_step]
        return [dict(item) for item in events]

    def _historical_local_events(
        self,
        agent_name: str,
        step_idx: int,
    ) -> list[Dict[str, Any]]:
        history = self._local_evidence_history.get(str(agent_name), {})
        current_step = int(step_idx)
        output: list[Dict[str, Any]] = []
        for event_step in sorted(history, reverse=True):
            age_steps = current_step - int(event_step)
            if age_steps <= 0 or age_steps >= self.history_window_steps:
                continue
            for item in history[event_step]:
                event = dict(item)
                event["age_steps"] = age_steps
                event["confidence_cap"] = max(
                    0,
                    int(event.get("confidence_cap") or 0)
                    - age_steps * self.confidence_decay_per_step,
                )
                output.append(event)
        return output

    def start_episode(self) -> None:
        self._local_evidence_history.clear()
        self._defender_visible_host_profiles.clear()
        self.metrics.clear_episode()

    def record_episode_reward(self, reward: float) -> None:
        self.metrics.set_episode_reward(float(reward))

    def reset_episode(self) -> None:
        self._local_evidence_history.clear()
        self._defender_visible_host_profiles.clear()
        self.metrics.reset_episode()

    def compute_aggregate_metrics(self) -> Dict[str, Any]:
        return self.metrics.compute_aggregate_metrics()

    def export_metrics(self, path: str) -> None:
        self.metrics.export_json(path)


def _compact_action_semantics(value: Any) -> Dict[str, Any]:
    source = dict(value) if isinstance(value, Mapping) else {}
    fields = (
        "action_key",
        "action_text",
        "category",
        "target_scope",
        "disruptiveness",
        "reversibility",
        "collateral_risk",
        "evidence_requirement",
        "default_risk_tier",
        "safer_alternatives",
    )
    output = {key: source.get(key) for key in fields if key in source}
    environment_effect = source.get("environment_effect")
    if isinstance(environment_effect, Mapping):
        output["environment_effect"] = {
            key: environment_effect.get(key)
            for key in (
                "mechanism",
                "host_isolation",
                "host_reimage",
                "host_shutdown",
                "duration_ticks",
                "direct_cost",
            )
            if key in environment_effect
        }
    return output


def _compact_generator_context(value: Any) -> Dict[str, Any]:
    source = dict(value) if isinstance(value, Mapping) else {}
    support = source.get("support_evidence")
    support_data = dict(support) if isinstance(support, Mapping) else {}
    support_fields = (
        "selected_action_prob",
        "top1_action_prob",
        "relative_action_prob",
        "policy_entropy",
        "top_k_rank",
        "reward",
    )
    output = {
        key: source.get(key)
        for key in (
            "generator_type",
            "generator_name",
            "candidate_action",
            "support_score",
            "support_level",
        )
        if key in source
    }
    output["support_evidence"] = {
        key: support_data.get(key)
        for key in support_fields
        if key in support_data and support_data.get(key) is not None
    }
    remove_retarget = source.get("remove_retarget")
    if isinstance(remove_retarget, Mapping):
        prompt_context = dict(remove_retarget)
        if prompt_context.get("remove_retarget_basis") != PPO_POLICY_SUPPORT_BASIS:
            for field in (
                "remove_retarget_basis",
                "policy_supported_candidate_count",
                "remove_retarget_selected_basis",
                "policy_target_support_passed",
            ):
                prompt_context.pop(field, None)
            prompt_context["remove_retarget_candidates"] = [
                {
                    key: value
                    for key, value in dict(candidate).items()
                    if key != "candidate_basis"
                }
                for candidate in prompt_context.get("remove_retarget_candidates") or []
                if isinstance(candidate, Mapping)
            ]
        output["remove_retarget"] = prompt_context
    restore_retarget = source.get("restore_retarget")
    if isinstance(restore_retarget, Mapping):
        output["restore_retarget"] = dict(restore_retarget)
    return output


def _compact_kill_chain_summary(value: Any) -> Dict[str, Any]:
    source = dict(value) if isinstance(value, Mapping) else {}
    nested = source.get("kill_chain")
    nested_data = dict(nested) if isinstance(nested, Mapping) else {}
    remote = source.get("remote_risk_context")
    remote_data = dict(remote) if isinstance(remote, Mapping) else {}
    return {
        "kill_chain": {
            "scope": nested_data.get("scope", source.get("scope")),
            "stage": nested_data.get(
                "stage", source.get("local_kill_chain_stage")
            ),
            "confidence": nested_data.get(
                "confidence", source.get("confidence", 0)
            ),
            "evidence": list(nested_data.get("evidence") or [])[:3],
        },
        "local_kill_chain_stage": source.get("local_kill_chain_stage"),
        "affected_hosts": list(source.get("affected_hosts") or []),
        "affected_hosts_source": source.get("affected_hosts_source"),
        "affected_subnets": list(source.get("affected_subnets") or []),
        "local_compromise_level": source.get("local_compromise_level"),
        "active_attack_vectors": list(source.get("active_attack_vectors") or [])[:3],
        "unknown_reason": source.get("unknown_reason"),
        "evidence_summary": source.get("evidence_summary"),
        "uncertainty": source.get("uncertainty"),
        "remote_risk_context": {
            key: remote_data.get(key)
            for key in (
                "signal_present",
                "risk_level",
                "max_reported_compromise",
                "signal_count",
                "limitations",
            )
            if key in remote_data
        },
    }


def _compact_action_target_alignment(
    value: Any,
    *,
    generated: bool = False,
) -> Dict[str, Any]:
    source = dict(value) if isinstance(value, Mapping) else {}
    if generated:
        fields = (
            "generated_action_target",
            "generated_target_alignment",
            "generated_target_in_affected_hosts",
            "generated_target_in_retarget_candidates",
            "generated_target_grounding_source",
        )
    else:
        fields = (
            "original_action_target",
            "affected_hosts",
            "original_target_alignment",
            "original_target_in_affected_hosts",
        )
    return {key: source.get(key) for key in fields if key in source}


def _generated_analyse_candidate_impact_context(
    *,
    candidate_action: Any,
    action_semantics: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    semantics = dict(action_semantics or {})
    alignment = dict(action_target_alignment or {})
    parsed = parse_executable_action(candidate_action)
    return {
        "scope": "generated_candidate",
        "candidate_action": str(candidate_action),
        "candidate_action_type": parsed.get("action_type"),
        "source": "action_semantics_and_target_alignment",
        "disruptiveness": semantics.get("disruptiveness", "unknown"),
        "collateral_risk": semantics.get("collateral_risk", "unknown"),
        "reversibility": semantics.get("reversibility", "unknown"),
        "evidence_requirement": semantics.get("evidence_requirement", "unknown"),
        "target_alignment": alignment.get("generated_target_alignment", "unknown"),
        "original_action_impact_applicable": False,
    }


def _compact_impact_summary(value: Any) -> Dict[str, Any]:
    source = dict(value) if isinstance(value, Mapping) else {}
    fields = (
        "action_analysis",
        "generator_support_assessment",
        "evidence_support_assessment",
        "utility_risk_balance",
        "recommendation",
        "reasoning",
    )
    return {key: source.get(key) for key in fields if key in source}


def _retarget_impact_candidate_inputs(
    original_action: Any,
    remove_candidates: Any,
    restore_candidates: Any,
    *,
    candidate_host_contexts: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> list[Dict[str, Any]]:
    action_type = parse_executable_action(original_action).get("action_type")
    candidates = (
        remove_candidates
        if action_type == "Remove"
        else restore_candidates
        if action_type == "Restore"
        else []
    )
    output = []
    for item in list(candidates or [])[:3]:
        if not isinstance(item, Mapping):
            continue
        candidate_input = {
            "action_type": action_type,
            "hostname": item.get("hostname"),
            "evidence_level": item.get("evidence_level"),
            "evidence_reason": item.get("evidence_reason"),
            "source": item.get("source"),
            "age": item.get("age"),
            "host_context": dict(
                (candidate_host_contexts or {}).get(str(item.get("hostname")), {})
            ),
        }
        if item.get("candidate_basis") == PPO_POLICY_SUPPORT_BASIS:
            candidate_input["candidate_basis"] = PPO_POLICY_SUPPORT_BASIS
        output.append(candidate_input)
    return output


def normalize_retarget_candidate_impacts(
    impact_analysis: Mapping[str, Any],
    supplied_candidates: Any,
) -> Dict[str, Any]:
    """Normalize impact output to one fail-closed record per supplied candidate."""
    raw_impact = copy.deepcopy(dict(impact_analysis or {}))
    expected = []
    for candidate in list(supplied_candidates or []):
        if not isinstance(candidate, Mapping):
            continue
        expected.append(
            (
                str(candidate.get("action_type") or ""),
                str(candidate.get("hostname") or ""),
            )
        )
    raw_values = raw_impact.get("retarget_candidate_impacts")
    raw_items = raw_values if isinstance(raw_values, list) else []
    actual_keys = [
        (
            str(item.get("action_type") or ""),
            str(item.get("hostname") or ""),
        )
        for item in raw_items
        if isinstance(item, Mapping)
    ]

    global_reasons = []
    if not isinstance(raw_values, list):
        global_reasons.append("retarget_candidate_impacts_not_list")
    if len(expected) != len(set(expected)):
        global_reasons.append("supplied_candidate_keys_not_unique")
    if len(raw_items) != len(actual_keys):
        global_reasons.append("impact_candidate_not_object")
    if len(actual_keys) != len(set(actual_keys)):
        global_reasons.append("duplicate_impact_candidate")
    if len(raw_items) != len(expected):
        global_reasons.append("impact_candidate_count_mismatch")
    if set(actual_keys) != set(expected):
        global_reasons.append("impact_candidate_key_mismatch")

    normalized_items = []
    by_key = {
        key: item
        for key, item in zip(actual_keys, raw_items)
        if isinstance(item, Mapping)
    }
    item_reasons = []
    for action_type, hostname in expected:
        if global_reasons:
            reasons = list(global_reasons)
            normalized = _unavailable_impact_placeholder(
                action_type, hostname, reasons
            )
        else:
            raw_item = by_key.get((action_type, hostname))
            reasons = _retarget_impact_schema_errors(raw_item)
            if reasons:
                normalized = _unavailable_impact_placeholder(
                    action_type, hostname, reasons
                )
            else:
                normalized = dict(raw_item or {})
        item_reasons.extend(reasons)
        normalized_items.append(normalized)

    normalized_impact = copy.deepcopy(raw_impact)
    normalized_impact["raw_impact_analysis"] = raw_impact
    normalized_impact["retarget_candidate_impacts"] = normalized_items
    reason_codes = sorted(set(global_reasons + item_reasons))
    normalized_impact["impact_normalization"] = {
        "status": (
            "not_applicable"
            if not expected and not reason_codes
            else "unavailable"
            if reason_codes
            else "available"
        ),
        "expected_candidate_count": len(expected),
        "raw_candidate_count": len(raw_items),
        "normalized_candidate_count": len(normalized_items),
        "reason_codes": reason_codes,
    }
    return normalized_impact


def _retarget_impact_schema_errors(value: Any) -> list[str]:
    if not isinstance(value, Mapping):
        return ["impact_candidate_not_object"]
    errors = []
    if set(value) != RETARGET_IMPACT_FIELDS:
        errors.append("impact_candidate_schema_invalid")
    status = value.get("status")
    if status not in {"available", "unavailable"}:
        errors.append("impact_status_invalid")
    if status != "available":
        errors.append("impact_candidate_unavailable")
        return errors
    for field in ("availability_impact", "mission_risk", "operational_risk"):
        if value.get(field) not in RETARGET_RISK_LEVELS:
            errors.append(f"{field}_invalid_or_unknown")
    if value.get("risk_balance") not in RETARGET_BALANCES:
        errors.append("risk_balance_invalid_or_unknown")
    if value.get("recommendation") not in RETARGET_RECOMMENDATIONS:
        errors.append("impact_recommendation_invalid")
    confidence = value.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(float(confidence))
        or not 0 <= float(confidence) <= 100
    ):
        errors.append("impact_confidence_invalid")
    if not isinstance(value.get("reasoning"), str) or not value.get(
        "reasoning", ""
    ).strip():
        errors.append("impact_reasoning_invalid")
    return errors


def _unavailable_impact_placeholder(
    action_type: str, hostname: str, reasons: list[str]
) -> Dict[str, Any]:
    reason_codes = sorted(set(str(reason) for reason in reasons if reason))
    return {
        "action_type": action_type,
        "hostname": hostname,
        "status": "unavailable",
        "availability_impact": "unknown",
        "mission_risk": "unknown",
        "operational_risk": "unknown",
        "risk_balance": "unknown",
        "recommendation": "reject",
        "confidence": 0,
        "reasoning": "Target-specific impact is unavailable; fail closed.",
        "normalization_reason_codes": reason_codes,
    }


def _selected_target_impact_summary(
    impact_analysis: Optional[Mapping[str, Any]],
    action: Any,
) -> Dict[str, Any]:
    parsed = parse_executable_action(action)
    action_type = parsed.get("action_type")
    target = parsed.get("target")
    impacts = (
        impact_analysis.get("retarget_candidate_impacts")
        if isinstance(impact_analysis, Mapping)
        else None
    )
    for item in impacts or []:
        if not isinstance(item, Mapping):
            continue
        if (
            str(item.get("action_type") or "") == str(action_type or "")
            and str(item.get("hostname") or "") == str(target or "")
        ):
            return dict(item)
    return {
        "action_type": action_type,
        "hostname": target,
        "status": "unavailable",
        "reason": "selected_target_impact_missing",
    }


def _compact_audit_summary(value: Any) -> Dict[str, Any]:
    source = dict(value) if isinstance(value, Mapping) else {}
    output = {
        key: source.get(key)
        for key in (
            "approved",
            "decision",
            "rationale",
            "evidence_supported",
            "business_risk_acceptable",
            "operationally_safe",
            "legal_action",
            "confidence",
            "generator_support_assessment",
            "evidence_gap",
        )
        if key in source
    }
    for key in ("required_changes", "safety_concerns", "decision_basis"):
        if isinstance(source.get(key), list):
            output[key] = list(source[key])[:3]
    return output


def _selected_remove_candidate(
    remove_retarget: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(remove_retarget, Mapping):
        return None
    selected_target = remove_retarget.get("remove_retarget_selected_target")
    for candidate in remove_retarget.get("remove_retarget_candidates") or []:
        if (
            isinstance(candidate, Mapping)
            and candidate.get("hostname") == selected_target
        ):
            return dict(candidate)
    return None


def _selected_restore_candidate(
    restore_retarget: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(restore_retarget, Mapping):
        return None
    selected_target = restore_retarget.get("restore_retarget_selected_target")
    for candidate in restore_retarget.get("restore_retarget_candidates") or []:
        if (
            isinstance(candidate, Mapping)
            and candidate.get("hostname") == selected_target
        ):
            return dict(candidate)
    return None


def _selected_target_evidence(
    action: Any,
    kill_chain_context: Any,
    alignment: Any,
    retarget_context: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    parsed = parse_executable_action(action)
    kill_summary = _compact_kill_chain_summary(kill_chain_context)
    nested = kill_summary.get("kill_chain") or {}
    alignment_summary = _compact_action_target_alignment(
        alignment, generated=True
    )
    selected = _selected_remove_candidate(retarget_context)
    if selected is None:
        selected = _selected_restore_candidate(retarget_context)
    output = {
        "action_type": parsed.get("action_type"),
        "target": parsed.get("target"),
        "target_type": parsed.get("target_type"),
        "grammar_legal": parsed.get("grammar_legal"),
        "stage": nested.get("stage"),
        "confidence": nested.get("confidence"),
        "local_compromise_level": kill_summary.get("local_compromise_level"),
        "affected_hosts_source": kill_summary.get("affected_hosts_source"),
        **alignment_summary,
    }
    if selected is not None:
        output.update(
            {
                "evidence_level": selected.get("evidence_level"),
                "evidence_reason": selected.get("evidence_reason"),
                "evidence_source": selected.get("source"),
                "evidence_age": selected.get("age"),
                "evidence_details": list(
                    selected.get("evidence_details") or []
                )[:3],
            }
        )
        if selected.get("candidate_basis") == PPO_POLICY_SUPPORT_BASIS:
            output["candidate_basis"] = PPO_POLICY_SUPPORT_BASIS
    else:
        output["evidence"] = list(nested.get("evidence") or [])[:3]
    return output


def _selected_remove_type_support(
    remove_retarget: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(remove_retarget, Mapping):
        return {"applicable": False}
    fields = (
        "remove_type_prob",
        "top1_host_action_type_prob",
        "remove_type_relative_prob",
        "remove_type_rank",
        "remove_type_support_available",
        "remove_type_support_passed",
    )
    return {
        "applicable": True,
        "support_level": remove_retarget.get(
            "retarget_intent_support_level"
        ),
        **{key: remove_retarget.get(key) for key in fields},
    }


def _selected_remove_target_support(
    remove_retarget: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    selected = _selected_remove_candidate(remove_retarget)
    if selected is None:
        return {"applicable": False}
    fields = [
        "hostname",
        "target_given_remove_prob",
        "relative_remove_target_prob",
        "remove_target_rank",
    ]
    if selected.get("candidate_basis") == PPO_POLICY_SUPPORT_BASIS:
        fields.append("candidate_basis")
    return {
        "applicable": True,
        "support_level": remove_retarget.get(
            "retarget_target_support_level"
        ),
        **{key: selected.get(key) for key in fields},
    }


def _selected_restore_type_support(
    restore_retarget: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(restore_retarget, Mapping):
        return {"applicable": False}
    fields = (
        "restore_type_prob",
        "top1_host_action_type_prob",
        "restore_type_relative_prob",
        "restore_type_rank",
        "restore_type_support_available",
        "restore_type_support_passed",
    )
    return {
        "applicable": True,
        "support_level": (
            "high"
            if restore_retarget.get("restore_type_support_passed") is True
            else "low"
        ),
        **{key: restore_retarget.get(key) for key in fields},
    }


def _selected_restore_target_support(
    restore_retarget: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    selected = _selected_restore_candidate(restore_retarget)
    if selected is None:
        return {"applicable": False}
    fields = (
        "hostname",
        "target_given_restore_prob",
        "relative_restore_target_prob",
        "restore_target_rank",
    )
    relative = _finite_probability(
        selected.get("relative_restore_target_prob")
    )
    rank = _positive_rank(selected.get("restore_target_rank"))
    support_level = (
        "high"
        if relative is not None
        and relative >= 0.70
        and rank is not None
        and rank <= 10
        else "low"
    )
    return {
        "applicable": True,
        "support_level": support_level,
        **{key: selected.get(key) for key in fields},
    }


def build_remove_retarget_audit_assessment(
    *,
    action: Any,
    remove_retarget: Optional[Mapping[str, Any]],
    impact_analysis: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]],
    action_semantics: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the deterministic support and evidence gate for retarget audit."""
    context = remove_retarget if isinstance(remove_retarget, Mapping) else {}
    selected = _selected_remove_candidate(context)
    intent_level = _retarget_intent_support_level(context)
    target_level = _retarget_target_support_level(selected)
    evidence_level = (
        str(selected.get("evidence_level") or "unknown").strip().lower()
        if isinstance(selected, Mapping)
        else "unknown"
    )
    assessment = {
        "candidate_basis": (
            selected.get("candidate_basis", TRUSTED_EVIDENCE_BASIS)
            if isinstance(selected, Mapping)
            else TRUSTED_EVIDENCE_BASIS
        ),
        "retarget_action_type": "Remove",
        "retarget_intent_support_level": intent_level,
        "retarget_target_support_level": target_level,
        "retarget_target_given_remove_prob": (
            selected.get("target_given_remove_prob")
            if isinstance(selected, Mapping)
            else None
        ),
        "retarget_target_relative_prob": (
            selected.get("relative_remove_target_prob")
            if isinstance(selected, Mapping)
            else None
        ),
        "retarget_target_rank": (
            selected.get("remove_target_rank")
            if isinstance(selected, Mapping)
            else None
        ),
        "retarget_evidence_level": evidence_level,
        "retarget_audit_eligible": False,
        "retarget_audit_decision": None,
        "retarget_audit_reason": "remove_retarget_not_active",
        "retarget_audit_normalized": None,
        "retarget_target_valid": False,
        "retarget_evidence_valid": False,
        "retarget_impact_acceptable": False,
        **_empty_selected_target_impact_fields(),
        **_empty_semantic_risk_bound_fields(),
    }
    if context.get("remove_retarget_eligible") is not True:
        return assessment

    parsed = parse_executable_action(action)
    target = parsed.get("target")
    alignment = (
        action_target_alignment
        if isinstance(action_target_alignment, Mapping)
        else {}
    )
    if (
        parsed.get("grammar_legal") is not True
        or parsed.get("action_type") != "Remove"
        or not target
    ):
        assessment["retarget_audit_reason"] = "retarget_remove_action_invalid"
        return assessment
    if (
        target != context.get("remove_retarget_selected_target")
        or not isinstance(selected, Mapping)
        or selected.get("hostname") != target
        or alignment.get("generated_target_in_retarget_candidates") is not True
        or alignment.get("generated_target_grounding_source")
        != "remove_retarget_candidates"
    ):
        assessment["retarget_audit_reason"] = "retarget_target_not_selected_candidate"
        return assessment
    assessment["retarget_target_valid"] = True
    if intent_level != "high":
        assessment["retarget_audit_reason"] = "retarget_intent_support_not_high"
        return assessment
    if target_level == "unknown":
        assessment["retarget_audit_reason"] = "retarget_target_support_invalid"
        return assessment

    if selected.get("candidate_basis") != TRUSTED_EVIDENCE_BASIS:
        assessment["retarget_audit_reason"] = "retarget_evidence_not_trusted"
        return assessment

    evidence_kind = _retarget_candidate_evidence_kind(selected)
    if evidence_kind == "invalid":
        assessment["retarget_audit_reason"] = "retarget_evidence_not_trusted"
        return assessment
    assessment["retarget_evidence_valid"] = True
    if evidence_kind == "medium" and target_level != "high":
        assessment["retarget_audit_reason"] = "retarget_medium_evidence_target_support_low"
        return assessment

    impact_result = _selected_target_impact_assessment(
        impact_analysis,
        action_type="Remove",
        target=str(target),
        allow_high=evidence_kind == "strong",
    )
    assessment.update(impact_result)
    assessment.update(
        _selected_target_impact_audit_fields(
            impact_analysis,
            action_type="Remove",
            target=str(target),
        )
    )
    if impact_result["retarget_impact_acceptable"] is not True:
        semantic_bound = build_trusted_remove_semantic_risk_bound(
            action=action,
            selected_candidate=selected,
            impact_analysis=impact_analysis,
            action_target_alignment=action_target_alignment,
            action_semantics=action_semantics,
        )
        assessment.update(semantic_bound)
        if semantic_bound["semantic_risk_bound_applied"] is True:
            assessment.update(
                retarget_audit_eligible=True,
                retarget_audit_reason="retarget_target_impact_semantically_bounded",
            )
            return assessment
        assessment["retarget_audit_reason"] = impact_result["impact_reason"]
        return assessment

    assessment.update(
        retarget_audit_eligible=True,
        retarget_audit_reason=(
            "retarget_structured_strong_eligible"
            if evidence_kind == "strong"
            else "retarget_medium_evidence_eligible"
        ),
    )
    return assessment


def build_trusted_remove_semantic_risk_bound(
    *,
    action: Any,
    selected_candidate: Optional[Mapping[str, Any]],
    impact_analysis: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]],
    action_semantics: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Bound only trusted Remove uncertainty resolved by exact CAGE-4 semantics."""
    parsed = parse_executable_action(action)
    target = str(parsed.get("target") or "")
    records = _selected_target_impact_records(
        impact_analysis,
        action_type="Remove",
        target=target,
    )
    output = {
        **_empty_semantic_risk_bound_fields(),
        "raw_selected_target_impact": records["raw"],
        "effective_selected_target_impact": records["normalized"],
        "raw_selected_target_impact_status": records["raw_status"],
        "effective_selected_target_impact_status": records["normalized_status"],
    }
    alignment = (
        action_target_alignment
        if isinstance(action_target_alignment, Mapping)
        else {}
    )
    if (
        not isinstance(selected_candidate, Mapping)
        or selected_candidate.get("candidate_basis") != TRUSTED_EVIDENCE_BASIS
    ):
        output["semantic_risk_bound_reason"] = "candidate_basis_not_trusted_evidence"
        return output
    if (
        parsed.get("grammar_legal") is not True
        or parsed.get("action_type") != "Remove"
        or not target
        or selected_candidate.get("hostname") != target
        or alignment.get("generated_target_in_retarget_candidates") is not True
        or alignment.get("generated_target_grounding_source")
        != "remove_retarget_candidates"
    ):
        output["semantic_risk_bound_reason"] = "trusted_remove_target_mismatch"
        return output
    if _retarget_candidate_evidence_kind(selected_candidate) not in {
        "strong",
        "medium",
    }:
        output["semantic_risk_bound_reason"] = "trusted_evidence_invalid_or_expired"
        return output
    if not _structured_cage4_remove_semantics_match(action_semantics):
        output["semantic_risk_bound_reason"] = "remove_structured_semantics_mismatch"
        return output
    if records["raw_match_count"] != 1 or records["mapping_mismatch"]:
        output["semantic_risk_bound_reason"] = "raw_selected_target_impact_mismatch"
        return output

    raw = records["raw"]
    if not isinstance(raw, Mapping) or set(raw) != RETARGET_IMPACT_FIELDS:
        output["semantic_risk_bound_reason"] = "raw_selected_target_impact_schema_invalid"
        return output
    normalization = (
        impact_analysis.get("impact_normalization")
        if isinstance(impact_analysis, Mapping)
        else None
    )
    normalization_codes = set(
        normalization.get("reason_codes") or []
        if isinstance(normalization, Mapping)
        else []
    )
    allowed_unknown_codes = {
        "impact_candidate_unavailable",
        "availability_impact_invalid_or_unknown",
        "mission_risk_invalid_or_unknown",
        "operational_risk_invalid_or_unknown",
        "risk_balance_invalid_or_unknown",
    }
    if normalization_codes - allowed_unknown_codes:
        output["semantic_risk_bound_reason"] = "impact_normalization_has_hard_blocker"
        return output

    status = str(raw.get("status") or "").strip().lower()
    risks = [
        str(raw.get(field) or "").strip().lower()
        for field in ("availability_impact", "mission_risk", "operational_risk")
    ]
    balance = str(raw.get("risk_balance") or "").strip().lower()
    recommendation = str(raw.get("recommendation") or "").strip().lower()
    confidence = raw.get("confidence")
    reasoning = str(raw.get("reasoning") or "").strip()
    raw_schema_valid = bool(
        status in {"available", "unavailable"}
        and all(value in RETARGET_RISK_LEVELS | {"unknown"} for value in risks)
        and balance in RETARGET_BALANCES | {"unknown"}
        and recommendation in RETARGET_RECOMMENDATIONS
        and not isinstance(confidence, bool)
        and isinstance(confidence, (int, float))
        and math.isfinite(float(confidence))
        and 0 <= float(confidence) <= 100
        and reasoning
    )
    if not raw_schema_valid:
        output["semantic_risk_bound_reason"] = "raw_selected_target_impact_schema_invalid"
        return output
    schema_errors = set(_retarget_impact_schema_errors(raw))
    if schema_errors - allowed_unknown_codes:
        output["semantic_risk_bound_reason"] = "raw_selected_target_impact_schema_invalid"
        return output
    if "unknown" not in risks:
        output["semantic_risk_bound_reason"] = "no_semantic_unknown_to_bound"
        return output
    if any(value in {"high", "critical"} for value in risks):
        output["semantic_risk_bound_reason"] = "explicit_high_or_critical_impact"
        return output
    if balance == "unfavorable":
        output["semantic_risk_bound_reason"] = "explicit_unfavorable_impact"
        return output
    raw_reasoning = str(raw.get("reasoning") or "").strip().lower()
    if any(
        marker in raw_reasoning
        for marker in (
            "mission_or_service_blocker",
            "mission blocker",
            "service blocker",
        )
    ):
        output["semantic_risk_bound_reason"] = "explicit_mission_or_service_blocker"
        return output
    if not (
        any(term in raw_reasoning for term in ("downtime", "reimage"))
        and any(
            term in raw_reasoning
            for term in ("unknown", "unavailable", "missing", "insufficient")
        )
    ):
        output["semantic_risk_bound_reason"] = (
            "unknown_not_attributed_to_downtime_or_reimage"
        )
        return output

    effective = {
        "action_type": "Remove",
        "hostname": target,
        "status": "bounded",
        "availability_impact": (
            "medium" if risks[0] in {"", "unknown"} else risks[0]
        ),
        "mission_risk": "medium" if risks[1] in {"", "unknown"} else risks[1],
        "operational_risk": (
            "medium" if risks[2] in {"", "unknown"} else risks[2]
        ),
        "risk_balance": "neutral" if balance in {"", "unknown"} else balance,
        "recommendation": "revise",
        "confidence": raw.get("confidence"),
        "reasoning": TRUSTED_REMOVE_BOUND_REASON,
        "action_fact_source": TRUSTED_REMOVE_BOUND_ACTION_FACT_SOURCE,
        "medium_ceiling_policy_source": TRUSTED_REMOVE_BOUND_POLICY_SOURCE,
    }
    output.update(
        semantic_risk_bound_applied=True,
        semantic_risk_bound_source=TRUSTED_REMOVE_BOUND_SOURCE,
        semantic_risk_bound_action_fact_source=(
            TRUSTED_REMOVE_BOUND_ACTION_FACT_SOURCE
        ),
        semantic_risk_bound_policy_source=TRUSTED_REMOVE_BOUND_POLICY_SOURCE,
        semantic_risk_bound_reason=TRUSTED_REMOVE_BOUND_REASON,
        effective_selected_target_impact=effective,
        effective_selected_target_impact_status="bounded",
        selected_target_impact_status="bounded",
        selected_target_availability_impact=effective["availability_impact"],
        selected_target_mission_risk=effective["mission_risk"],
        selected_target_operational_risk=effective["operational_risk"],
        selected_target_impact_balance=effective["risk_balance"],
        selected_target_impact_recommendation=effective["recommendation"],
        retarget_impact_acceptable=True,
        impact_reason="retarget_target_impact_semantically_bounded",
    )
    return output


def build_remove_policy_retarget_audit_assessment(
    *,
    action: Any,
    remove_retarget: Optional[Mapping[str, Any]],
    impact_analysis: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Build the strict gate for the PPO-supported low-evidence exception."""
    context = remove_retarget if isinstance(remove_retarget, Mapping) else {}
    selected = _selected_remove_candidate(context)
    intent_level = _retarget_intent_support_level(context)
    target_support_passed = _policy_remove_target_support_passed(selected)
    assessment = {
        "candidate_basis": PPO_POLICY_SUPPORT_BASIS,
        "policy_target_support_passed": target_support_passed,
        "retarget_action_type": "Remove",
        "retarget_intent_support_level": intent_level,
        "retarget_target_support_level": (
            "high" if target_support_passed else "low"
        ),
        "retarget_target_given_remove_prob": (
            selected.get("target_given_remove_prob")
            if isinstance(selected, Mapping)
            else None
        ),
        "retarget_target_relative_prob": (
            selected.get("relative_remove_target_prob")
            if isinstance(selected, Mapping)
            else None
        ),
        "retarget_target_rank": (
            selected.get("remove_target_rank")
            if isinstance(selected, Mapping)
            else None
        ),
        "retarget_evidence_level": "low",
        "retarget_audit_eligible": False,
        "retarget_audit_decision": None,
        "retarget_audit_reason": "remove_policy_retarget_not_active",
        "retarget_audit_normalized": None,
        "retarget_target_valid": False,
        "retarget_evidence_valid": False,
        "retarget_impact_acceptable": False,
        **_empty_selected_target_impact_fields(),
    }
    if (
        context.get("remove_retarget_eligible") is not True
        or context.get("mode") != "remove_policy_retarget"
        or context.get("remove_retarget_basis") != PPO_POLICY_SUPPORT_BASIS
    ):
        return assessment

    parsed = parse_executable_action(action)
    target = parsed.get("target")
    alignment = (
        action_target_alignment
        if isinstance(action_target_alignment, Mapping)
        else {}
    )
    if (
        parsed.get("grammar_legal") is not True
        or parsed.get("action_type") != "Remove"
        or not target
    ):
        assessment["retarget_audit_reason"] = "retarget_remove_action_invalid"
        return assessment
    if (
        target != context.get("remove_retarget_selected_target")
        or not isinstance(selected, Mapping)
        or selected.get("hostname") != target
        or selected.get("candidate_basis") != PPO_POLICY_SUPPORT_BASIS
        or alignment.get("generated_target_in_retarget_candidates") is not True
        or alignment.get("generated_target_grounding_source")
        != "remove_retarget_candidates"
    ):
        assessment["retarget_audit_reason"] = "retarget_target_not_selected_candidate"
        return assessment
    assessment["retarget_target_valid"] = True
    if intent_level != "high":
        assessment["retarget_audit_reason"] = "retarget_intent_support_not_high"
        return assessment
    if not target_support_passed:
        assessment["retarget_audit_reason"] = "retarget_target_support_invalid"
        return assessment
    if (
        selected.get("evidence_level") != "low"
        or selected.get("evidence_reason") != "policy_supported_low_evidence"
        or selected.get("source") != "ppo_remove_target_distribution"
    ):
        assessment["retarget_audit_reason"] = "retarget_policy_candidate_invalid"
        return assessment
    assessment["retarget_evidence_valid"] = True

    impact_result = _selected_target_impact_assessment(
        impact_analysis,
        action_type="Remove",
        target=str(target),
        allow_high=False,
    )
    assessment.update(impact_result)
    if impact_result["retarget_impact_acceptable"] is not True:
        assessment["retarget_audit_reason"] = impact_result["impact_reason"]
        return assessment
    if impact_result["selected_target_impact_recommendation"] != "approve":
        assessment.update(
            retarget_impact_acceptable=False,
            retarget_audit_reason="retarget_target_impact_reject",
        )
        return assessment

    assessment.update(
        retarget_audit_eligible=True,
        retarget_audit_reason=(
            "policy_supported_low_evidence_strict_impact_eligible"
        ),
    )
    return assessment


def build_restore_retarget_audit_assessment(
    *,
    action: Any,
    restore_retarget: Optional[Mapping[str, Any]],
    impact_analysis: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Build the strict, non-promoting Restore retarget audit gate."""
    context = restore_retarget if isinstance(restore_retarget, Mapping) else {}
    selected = _selected_restore_candidate(context)
    intent_level = (
        "high" if context.get("restore_type_support_passed") is True else "low"
    )
    target_support = _selected_restore_target_support(context)
    target_level = str(target_support.get("support_level") or "unknown")
    evidence_level = (
        str(selected.get("evidence_level") or "unknown").strip().lower()
        if isinstance(selected, Mapping)
        else "unknown"
    )
    assessment = {
        "retarget_action_type": "Restore",
        "retarget_intent_support_level": intent_level,
        "retarget_target_support_level": target_level,
        "retarget_target_given_remove_prob": target_support.get(
            "target_given_restore_prob"
        ),
        "retarget_target_relative_prob": target_support.get(
            "relative_restore_target_prob"
        ),
        "retarget_target_rank": target_support.get("restore_target_rank"),
        "retarget_evidence_level": evidence_level,
        "retarget_audit_eligible": False,
        "retarget_audit_decision": None,
        "retarget_audit_reason": "restore_retarget_not_active",
        "retarget_audit_normalized": None,
        "retarget_target_valid": False,
        "retarget_evidence_valid": False,
        "retarget_impact_acceptable": False,
        **_empty_selected_target_impact_fields(),
    }
    if context.get("restore_retarget_eligible") is not True:
        return assessment
    parsed = parse_executable_action(action)
    target = parsed.get("target")
    alignment = (
        action_target_alignment
        if isinstance(action_target_alignment, Mapping)
        else {}
    )
    if (
        parsed.get("grammar_legal") is not True
        or parsed.get("action_type") != "Restore"
        or not target
    ):
        assessment["retarget_audit_reason"] = "restore_retarget_action_invalid"
        return assessment
    if (
        target != context.get("restore_retarget_selected_target")
        or not isinstance(selected, Mapping)
        or selected.get("hostname") != target
        or alignment.get("generated_target_in_retarget_candidates") is not True
        or alignment.get("generated_target_grounding_source")
        != "restore_retarget_candidates"
    ):
        assessment["retarget_audit_reason"] = "restore_retarget_target_mismatch"
        return assessment
    assessment["retarget_target_valid"] = True
    if intent_level != "high" or target_level != "high":
        assessment["retarget_audit_reason"] = "restore_retarget_support_not_high"
        return assessment
    if _retarget_candidate_evidence_kind(selected) != "strong":
        assessment["retarget_audit_reason"] = (
            "restore_target_requires_structured_strong_evidence"
        )
        return assessment
    assessment["retarget_evidence_valid"] = True
    impact_result = _selected_target_impact_assessment(
        impact_analysis,
        action_type="Restore",
        target=str(target),
        allow_high=False,
    )
    assessment.update(impact_result)
    if impact_result["retarget_impact_acceptable"] is not True:
        assessment["retarget_audit_reason"] = impact_result["impact_reason"]
        return assessment
    assessment.update(
        retarget_audit_eligible=True,
        retarget_audit_reason="restore_strong_evidence_and_impact_eligible",
    )
    return assessment


def _retarget_intent_support_level(context: Mapping[str, Any]) -> str:
    if context.get("remove_type_support_available") is not True:
        return "unknown"
    probability = _finite_probability(context.get("remove_type_prob"), positive=True)
    relative = _finite_probability(context.get("remove_type_relative_prob"))
    rank = _positive_rank(context.get("remove_type_rank"))
    if probability is None or relative is None or rank is None:
        return "unknown"
    if rank <= 2 and relative >= 0.70:
        return "high"
    return "low"


def _retarget_target_support_level(
    selected: Optional[Mapping[str, Any]],
) -> str:
    if not isinstance(selected, Mapping):
        return "unknown"
    conditional = _finite_probability(
        selected.get("target_given_remove_prob"), positive=True
    )
    relative = _finite_probability(selected.get("relative_remove_target_prob"))
    rank = _positive_rank(selected.get("remove_target_rank"))
    if conditional is None or relative is None or rank is None:
        return "unknown"
    if relative >= 0.70 and rank <= 10:
        return "high"
    return "low"


def _policy_remove_target_support_passed(
    selected: Optional[Mapping[str, Any]],
) -> bool:
    if not isinstance(selected, Mapping):
        return False
    conditional = _finite_probability(
        selected.get("target_given_remove_prob"), positive=True
    )
    relative = _finite_probability(selected.get("relative_remove_target_prob"))
    rank = _positive_rank(selected.get("remove_target_rank"))
    return bool(
        conditional is not None
        and relative is not None
        and relative >= 0.60
        and rank is not None
        and rank <= 5
    )


def _retarget_candidate_evidence_kind(candidate: Mapping[str, Any]) -> str:
    level = str(candidate.get("evidence_level") or "").strip().lower()
    source = str(candidate.get("source") or "").strip()
    reason = str(candidate.get("evidence_reason") or "").strip()
    age = _positive_rank(candidate.get("age"), allow_zero=True)
    details = candidate.get("evidence_details")
    if not isinstance(details, list) or not details:
        return "invalid"

    if (
        level == "strong"
        and source.startswith("structured_local_events")
        and reason == "direct_local_compromise_evidence"
        and any(
            isinstance(item, Mapping)
            and str(item.get("local_compromise_level") or "").lower()
            in REMOVE_DIRECT_COMPROMISE_LEVELS
            and _safe_int(item.get("confidence")) >= 50
            for item in details
        )
    ):
        return "strong"

    if level != "medium" or age is None or age > 10:
        return "invalid"
    if source.startswith("structured_local_events"):
        if reason != "structured_local_stage_evidence":
            return "invalid"
        return "medium" if any(
            isinstance(item, Mapping)
            and str(item.get("suggested_stage") or "").lower()
            in REMOVE_MEDIUM_EVIDENCE_STAGES
            and _safe_int(item.get("confidence")) >= 50
            and str(item.get("local_compromise_level") or "unknown").lower()
            not in REMOVE_DIRECT_COMPROMISE_LEVELS
            for item in details
        ) else "invalid"
    if source != "trusted_policy_graph" or reason != "trusted_local_exact_target_graph_signal":
        return "invalid"
    return "medium" if all(
        isinstance(item, Mapping)
        and item.get("provenance") == "trusted_local"
        and item.get("signal_type") in MEDIUM_SIGNAL_TYPES
        and _positive_rank(item.get("age"), allow_zero=True) is not None
        and _safe_int(item.get("age")) <= 10
        for item in details
    ) else "invalid"


def _candidate_host_context_audit_fields(value: Any) -> Dict[str, Any]:
    context = dict(value) if isinstance(value, Mapping) else {}
    sources = context.get("provenance")
    return {
        "candidate_host_context_status": context.get("status"),
        "candidate_host_context_sources": (
            list(sources) if isinstance(sources, list) else None
        ),
        "candidate_host_context_age": context.get("age_steps"),
    }


def _empty_semantic_risk_bound_fields() -> Dict[str, Any]:
    return {
        "semantic_risk_bound_applied": False,
        "semantic_risk_bound_source": None,
        "semantic_risk_bound_action_fact_source": None,
        "semantic_risk_bound_policy_source": None,
        "semantic_risk_bound_reason": None,
        "raw_selected_target_impact": None,
        "effective_selected_target_impact": None,
        "raw_selected_target_impact_status": "unavailable",
        "effective_selected_target_impact_status": "unavailable",
    }


def _structured_cage4_remove_semantics_match(value: Any) -> bool:
    semantics = value if isinstance(value, Mapping) else {}
    effect = semantics.get("environment_effect")
    if not isinstance(effect, Mapping):
        return False
    return bool(
        semantics.get("matched") is True
        and semantics.get("action_key") == "Remove"
        and semantics.get("environment") == "CAGE-4"
        and effect.get("mechanism") == "suspicious_process_remediation"
        and effect.get("host_isolation") is False
        and effect.get("host_reimage") is False
        and effect.get("host_shutdown") is False
        and effect.get("duration_ticks") == 3
        and effect.get("direct_cost") == 0
    )


def _selected_target_impact_records(
    impact_analysis: Optional[Mapping[str, Any]],
    *,
    action_type: str,
    target: str,
) -> Dict[str, Any]:
    normalized_source = impact_analysis if isinstance(impact_analysis, Mapping) else {}
    raw_source = normalized_source.get("raw_impact_analysis")
    if not isinstance(raw_source, Mapping):
        raw_source = normalized_source

    def matching(source: Mapping[str, Any]) -> tuple[list[Dict[str, Any]], bool]:
        values = source.get("retarget_candidate_impacts")
        if not isinstance(values, list):
            return [], False
        exact = []
        mismatch = False
        for item in values:
            if not isinstance(item, Mapping):
                mismatch = True
                continue
            same_action = str(item.get("action_type") or "") == action_type
            same_target = str(item.get("hostname") or "") == target
            if same_action and same_target:
                exact.append(dict(item))
        return exact, mismatch

    raw_matches, raw_mismatch = matching(raw_source)
    normalized_matches, normalized_mismatch = matching(normalized_source)
    raw = raw_matches[0] if len(raw_matches) == 1 else None
    normalized = (
        normalized_matches[0] if len(normalized_matches) == 1 else None
    )
    return {
        "raw": raw,
        "normalized": normalized,
        "raw_status": (
            str(raw.get("status") or "unavailable")
            if isinstance(raw, Mapping)
            else "unavailable"
        ),
        "normalized_status": (
            str(normalized.get("status") or "unavailable")
            if isinstance(normalized, Mapping)
            else "unavailable"
        ),
        "raw_match_count": len(raw_matches),
        "mapping_mismatch": bool(
            raw_mismatch
            or normalized_mismatch
            or len(raw_matches) != 1
            or len(normalized_matches) != 1
        ),
    }


def _selected_target_impact_audit_fields(
    impact_analysis: Optional[Mapping[str, Any]],
    *,
    action_type: str,
    target: str,
) -> Dict[str, Any]:
    records = _selected_target_impact_records(
        impact_analysis,
        action_type=action_type,
        target=target,
    )
    return {
        "raw_selected_target_impact": records["raw"],
        "effective_selected_target_impact": records["normalized"],
        "raw_selected_target_impact_status": records["raw_status"],
        "effective_selected_target_impact_status": records["normalized_status"],
    }


def _empty_selected_target_impact_fields() -> Dict[str, Any]:
    return {
        "selected_target_impact_status": "unavailable",
        "selected_target_availability_impact": None,
        "selected_target_mission_risk": None,
        "selected_target_operational_risk": None,
        "selected_target_impact_balance": None,
        "selected_target_impact_recommendation": None,
    }


def _selected_target_impact_assessment(
    impact_analysis: Optional[Mapping[str, Any]],
    *,
    action_type: str,
    target: str,
    allow_high: bool,
) -> Dict[str, Any]:
    output = {
        "retarget_impact_acceptable": False,
        "impact_reason": "retarget_target_impact_missing",
        **_empty_selected_target_impact_fields(),
    }
    impacts = (
        impact_analysis.get("retarget_candidate_impacts")
        if isinstance(impact_analysis, Mapping)
        else None
    )
    if not isinstance(impacts, list):
        return output
    if len(impacts) > 3:
        output["impact_reason"] = "retarget_target_impact_mismatch"
        return output
    exact_matches = []
    mismatch = False
    for item in impacts:
        if not isinstance(item, Mapping):
            continue
        same_action = str(item.get("action_type") or "") == action_type
        same_target = str(item.get("hostname") or "") == target
        if same_action and same_target:
            exact_matches.append(item)
            continue
        if same_action or same_target:
            mismatch = True
    if len(exact_matches) != 1:
        if len(exact_matches) > 1:
            mismatch = True
        if mismatch:
            output["impact_reason"] = "retarget_target_impact_mismatch"
        return output
    exact = exact_matches[0]

    status = str(exact.get("status") or "").strip().lower()
    availability = str(exact.get("availability_impact") or "").strip().lower()
    mission = str(exact.get("mission_risk") or "").strip().lower()
    operational = str(exact.get("operational_risk") or "").strip().lower()
    balance = str(exact.get("risk_balance") or "").strip().lower()
    recommendation = str(exact.get("recommendation") or "").strip().lower()
    reasoning = str(exact.get("reasoning") or "").strip()
    confidence = exact.get("confidence")
    try:
        confidence_value = float(confidence)
    except (TypeError, ValueError):
        confidence_value = math.nan
    output.update(
        selected_target_impact_status=status or "unavailable",
        selected_target_availability_impact=availability or None,
        selected_target_mission_risk=mission or None,
        selected_target_operational_risk=operational or None,
        selected_target_impact_balance=balance or None,
        selected_target_impact_recommendation=recommendation or None,
    )
    if status != "available":
        return output
    if any(
        value not in RETARGET_RISK_LEVELS
        for value in (availability, mission, operational)
    ):
        output["impact_reason"] = "retarget_target_impact_high_or_unknown"
        return output
    if (
        balance not in {"favorable", "neutral", "unfavorable"}
        or recommendation not in LEGAL_AUDIT_DECISIONS
        or not reasoning
        or not math.isfinite(confidence_value)
        or not 0.0 <= confidence_value <= 100.0
    ):
        return output
    disallowed = {"critical"} if allow_high else {"high", "critical"}
    if any(value in disallowed for value in (availability, mission, operational)):
        output["impact_reason"] = "retarget_target_impact_high_or_unknown"
        return output
    if balance == "unfavorable":
        output["impact_reason"] = "retarget_target_impact_unfavorable"
        return output
    if recommendation == "reject":
        output["impact_reason"] = "retarget_target_impact_reject"
        return output
    output.update(
        retarget_impact_acceptable=True,
        impact_reason="retarget_target_impact_acceptable",
    )
    return output


def _finite_probability(value: Any, *, positive: bool = False) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0.0 or number > 1.0:
        return None
    if positive and number <= 0.0:
        return None
    return number


def _positive_rank(value: Any, *, allow_zero: bool = False) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    minimum = 0 if allow_zero else 1
    return number if number >= minimum else None


def build_user_payload(
    agent_name: str,
    obs_message: str,
    task_payload: Dict[str, Any],
    defender_visible_evidence: Optional[str] = None,
) -> str:
    sections = [f"AGENT_NAME: {agent_name}"]
    if str(obs_message or "").strip():
        sections.append(str(obs_message).strip())
    if str(defender_visible_evidence or "").strip():
        sections.append(str(defender_visible_evidence).strip())
    sections.append(
        "# TASK_PAYLOAD\n"
        + json.dumps(task_payload, ensure_ascii=True, sort_keys=True, default=str)
    )
    return "\n\n".join(sections)


def _diagnostic_step_name(step: str, task_payload: Mapping[str, Any]) -> str:
    if step == STEP_AUDIT:
        audit_target_type = str(task_payload.get("audit_target_type") or "").strip()
        if audit_target_type == "generated_strategy":
            return "generated_strategy_audit"
        return "original_action_audit"
    if step == STEP_IMPACT:
        return "impact"
    if step == STEP_KILL_CHAIN:
        return "kill_chain"
    if step == STEP_STRATEGY_GENERATION:
        return "strategy_generation"
    return step


_AUDIT_RECOVERY_SCHEMA = """Return exactly these fields and enums:
{
  "approved": <boolean>,
  "decision": "approve|revise|reject",
  "rationale": "<one short sentence>",
  "rejection_class": "none|soft|hard",
  "reason_codes": [],
  "evidence_supported": <boolean>,
  "business_risk_acceptable": <boolean>,
  "operationally_safe": <boolean>,
  "feasible": <boolean>,
  "reasonable": <boolean>,
  "legal_action": <boolean>,
  "confidence": <number 0-100>,
  "required_changes": [],
  "safety_concerns": [],
  "generator_support_used": <boolean>,
  "generator_support_assessment": "high|medium|low|unknown",
  "evidence_gap": "none|minor|major",
  "decision_basis": []
}
Allowed reason_codes are generic_safer_alternative,
additional_analysis_preferred, impact_revise_only,
medium_evidence_policy_disagreement, legacy_original_target_support_low,
target_impact_missing, target_impact_mismatch,
target_impact_high_or_unknown, target_impact_unfavorable,
target_impact_reject, mission_or_service_blocker,
evidence_untrusted_or_expired, target_mismatch, illegal_action, and
schema_invalid. Keep rationale to one short sentence and each list to at most
three required items. For approve, use approved=true, rejection_class=none, and
reason_codes=[]."""


_RECOVERY_STAGE_CONTRACTS = {
    "kill_chain": """Stage contract: kill_chain.
Use only defender_visible_evidence.local_events. Remote risk cannot prove local
compromise. affected_hosts and kill_chain.evidence must come from structured local
events, never an action target or remote reporter. Never exceed an event's
confidence_cap. With insufficient local evidence, use the unknown stage and a
valid unknown_reason.
Return exactly:
{
  "kill_chain": {
    "scope": "local_agent",
    "stage": "reconnaissance|weaponization|delivery|exploitation|installation|command_and_control|actions_on_objectives|unknown",
    "confidence": <integer 0-100>,
    "evidence": []
  },
  "agent_name": "<exact supplied agent_name>",
  "local_kill_chain_stage": "reconnaissance|weaponization|delivery|exploitation|installation|command_and_control|actions_on_objectives|unknown",
  "affected_hosts": [],
  "affected_subnets": [],
  "local_compromise_level": "none|user|admin|unknown",
  "active_attack_vectors": [],
  "unknown_reason": "<no_visible_evidence|remote_signal_only|ambiguous_local_evidence|unsupported_observable_stage>",
  "evidence_summary": "<short string>",
  "uncertainty": "<short string>",
  "recommended_priority": "<short string>",
  "predicted_next_attack_step": "<short string>"
}
kill_chain.stage and local_kill_chain_stage must be identical. Use null for
unknown_reason when the stage is known.""",
    "impact": """Stage contract: impact.
Use the supplied action semantics, kill-chain summary, target alignment, and
candidates. Generator support is not attack evidence. Return exactly one impact
for every supplied candidate, in supplied order, and no additional candidate;
use [] when none are supplied. If necessary information is missing, use
conservative risk and reject. Every reasoning value is at most one short sentence.
Return exactly:
{
  "action_analysis": {
    "action": "<exact supplied original_action>",
    "predicted_impacts": {
      "availability_impact": "none|low|medium|high|critical",
      "mission_risk": "none|low|medium|high|critical"
    }
  },
  "utility_risk_balance": {
    "expected_operational_risk": "low|medium|high|critical",
    "balance": "favorable|unfavorable|uncertain_but_generator_supported"
  },
  "retarget_candidate_impacts": [
    {
      "action_type": "Remove|Restore",
      "hostname": "<exact supplied hostname>",
      "status": "available|unavailable",
      "availability_impact": "none|low|medium|high|critical|unknown",
      "mission_risk": "none|low|medium|high|critical|unknown",
      "operational_risk": "none|low|medium|high|critical|unknown",
      "risk_balance": "favorable|neutral|unfavorable|unknown",
      "recommendation": "approve|revise|reject",
      "confidence": <number 0-100>,
      "reasoning": "<one short sentence>"
    }
  ],
  "recommendation": "approve|revise|reject",
  "reasoning": "<one short sentence>"
}
For an unavailable candidate, all three risks and risk_balance are unknown,
recommendation is reject, and confidence is 0.""",
    "original_action_audit": """Stage contract: original_action_audit.
audit_target_type must be original_action. Audit only the supplied original action
using its semantics, evidence, impact, and alignment. approve means the unchanged
action is legal, evidence requirements are met, risk is acceptable, and execution
is safe and feasible. If uncertain or any constraint is unmet, use revise or
reject without changing their existing meanings.
"""
    + _AUDIT_RECOVERY_SCHEMA,
    "generated_strategy_audit": """Stage contract: generated_strategy_audit.
audit_target_type must be generated_strategy. Audit only the supplied final
candidate using generated semantics, selected-target evidence, alignment, and
applicable impact. A generated candidate must not be Monitor. If uncertain or any
constraint is unmet, use revise or reject without changing their existing meanings.
"""
    + _AUDIT_RECOVERY_SCHEMA,
    "strategy_generation": """Stage contract: strategy_generation.
Return legal, grounded, executable candidates and do not invent a target. A
generated strategy must never be Monitor. Produce 1 to 3 candidates with the exact
candidate fields below, or the exact no-viable form.
Allowed action grammar is Analyse host:<hostname>, Remove host:<hostname>,
Restore host:<hostname>, DeployDecoy host:<hostname>,
BlockTrafficZone subnet:<subnet_id>, or AllowTrafficZone subnet:<subnet_id>.
Success form:
{
  "generation_status": "ok",
  "candidates": [
    {
      "action": "<grounded non-Monitor action>",
      "action_type": "Analyse|Remove|Restore|DeployDecoy|BlockTrafficZone|AllowTrafficZone",
      "risk_level": "very_low|low|medium|high|critical",
      "target_alignment": "matched|mismatch|unknown|not_applicable",
      "evidence_support": "none|low|medium|high",
      "selection_score": <number 0-1>,
      "rationale": "<short string>"
    }
  ],
  "selected_action": "<selected non-Monitor action>",
  "strategy": "<same action>",
  "action": "<same action>",
  "fallback_recommended": false,
  "selection_reason": "<one short sentence>"
}
No-viable form:
{
  "generation_status": "no_viable_non_monitor_candidate",
  "candidates": [],
  "selected_action": null,
  "strategy": null,
  "action": null,
  "fallback_recommended": true,
  "selection_reason": "No safe grounded non-Monitor candidate is available."
}
selected_action, strategy, and action must be identical and the selected action
must occur in candidates. Do not add top-level or candidate fields.""",
}


def _retry_messages(
    diagnostic_stage: str,
    parse_error: Optional[str],
    task_payload: Mapping[str, Any],
) -> list[Dict[str, str]]:
    error_label = str(parse_error or "invalid_json").split(":", 1)[0]
    if error_label == "audit_consistency":
        system_content = (
            "Your previous JSON was structurally parseable but violated the "
            "audit consistency contract.\n\n"
            "Return the complete JSON object again.\n\n"
            "Valid decision pairs:\n"
            "- decision=\"approve\" requires approved=true.\n"
            "- decision=\"revise\" requires approved=false.\n"
            "- decision=\"reject\" requires approved=false.\n\n"
            "For decision=\"approve\", rejection_class must be \"none\" and "
            "reason_codes must be [].\n"
            "Do not change the substantive judgment merely to satisfy formatting.\n"
            "Return JSON only, with exactly the required fields."
        )
        user_content = "# TASK_PAYLOAD\n" + json.dumps(
            task_payload, ensure_ascii=True, sort_keys=True, default=str
        )
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
    error_hint = {
        "empty_output": "Return the shortest complete JSON immediately.",
        "finish_reason_length": "Return the shortest complete JSON immediately.",
        "incomplete_json_object": (
            "Re-output the complete object from the beginning; do not continue "
            "the previous text."
        ),
        "schema_validation": "Use the exact required fields, types, and enums.",
    }.get(error_label, "Return valid JSON only.")
    stage_contract = _RECOVERY_STAGE_CONTRACTS.get(
        diagnostic_stage,
        "Return the exact schema and enums required by the supplied task.",
    )
    system_content = (
        f"JSON recovery for {diagnostic_stage}. Error type: {error_label}.\n"
        f"{error_hint}\n"
        "Immediately return one complete JSON object. Use only the supplied task "
        "payload. Do not output Markdown, code fences, a preface, or a suffix. Do "
        "not output reasoning steps. Do not invent evidence, targets, candidates, "
        "or fields. Use only required fields and the given enums. Use the shortest "
        "legal string values and keep every array to required items only. When "
        "uncertain, choose the "
        "conservative result. The first character must be { and the last character "
        "must be }.\n"
        f"{stage_contract}"
    )
    user_content = "# TASK_PAYLOAD\n" + json.dumps(
        task_payload, ensure_ascii=True, sort_keys=True, default=str
    )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


def _backend_response_metadata(backend: Any) -> Dict[str, Any]:
    metadata = getattr(backend, "last_response_metadata", None)
    if isinstance(metadata, Mapping):
        return dict(metadata)
    return {}


def _backend_event_metadata(
    backend: Any, response_metadata: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    response_metadata = dict(response_metadata or {})
    backend_type = response_metadata.get("backend_type") or getattr(
        backend, "backend_type", backend.__class__.__name__
    )
    model = response_metadata.get("model") or getattr(backend, "model_name", None)
    return {
        "backend_type": backend_type,
        "model": model,
        "response_format_enabled": response_metadata.get("response_format_enabled"),
        "flatten_messages_for_api": response_metadata.get("flatten_messages_for_api"),
    }


def _finish_reason(response_metadata: Mapping[str, Any]) -> str:
    return str(response_metadata.get("finish_reason") or "unknown").strip().lower()


def _should_retry_json_call(
    raw_output: Any, parse_error: Optional[str], response_metadata: Mapping[str, Any]
) -> bool:
    if parse_error and parse_error.startswith("backend_error"):
        return False
    if _finish_reason(response_metadata) == "length":
        return True
    raw_text = str(raw_output or "")
    stripped = raw_text.strip()
    if not stripped:
        return True
    if stripped.startswith("{") and _has_incomplete_json_object(stripped):
        return True
    if parse_error:
        return True
    return False


def parse_json_response(text: Any) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    if isinstance(text, dict):
        return text, None
    if text is None:
        return None, "empty_output"
    stripped = str(text).strip()
    if not stripped:
        return None, "empty_output"
    parts = re.split(r"</think>", stripped, flags=re.IGNORECASE)
    if len(parts) > 1:
        stripped = parts[-1].strip()

    candidates = _json_candidates(stripped)
    for candidate in candidates:
        for start, end in _json_object_spans(candidate):
            try:
                parsed = json.loads(candidate[start:end])
            except json.JSONDecodeError:
                continue
            except Exception:
                continue
            if isinstance(parsed, dict):
                return parsed, None
            return None, "response JSON must be an object"

    if any(_has_incomplete_json_object(candidate) for candidate in candidates):
        return None, "incomplete_json_object"
    stripped = _strip_code_fences(stripped)
    if "{" not in stripped:
        return None, "no complete JSON object found"
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        if _has_incomplete_json_object(stripped):
            return None, "incomplete_json_object"
        return None, f"json_decode_error: {exc.msg}"
    except Exception:
        return None, "no complete JSON object found"
    if not isinstance(parsed, dict):
        return None, "response JSON must be an object"
    return parsed, None


def validate_impact_analysis(
    data: Dict[str, Any],
    *,
    original_action: Any,
    allow_unknown_original_risk: bool = False,
) -> Optional[str]:
    """Validate only impact fields consumed by deterministic audit/decision code."""
    action_analysis = data.get("action_analysis")
    if not isinstance(action_analysis, Mapping):
        return "action_analysis must be an object"
    impact_action = str(action_analysis.get("action") or "").strip()
    if not impact_action:
        return "action_analysis.action must be a non-empty string"
    if impact_action != str(original_action or "").strip():
        return "action_analysis.action must exactly match original_action"

    predicted = action_analysis.get("predicted_impacts")
    if not isinstance(predicted, Mapping):
        return "action_analysis.predicted_impacts must be an object"
    original_risk_levels = (
        RETARGET_RISK_LEVELS | {"unknown"}
        if allow_unknown_original_risk
        else RETARGET_RISK_LEVELS
    )
    for field in ("availability_impact", "mission_risk"):
        if predicted.get(field) not in original_risk_levels:
            return f"action_analysis.predicted_impacts.{field} is invalid"

    utility = data.get("utility_risk_balance")
    if not isinstance(utility, Mapping):
        return "utility_risk_balance must be an object"
    if utility.get("expected_operational_risk") not in original_risk_levels:
        return "utility_risk_balance.expected_operational_risk is invalid"
    if utility.get("balance") not in {
        "favorable",
        "unfavorable",
        "uncertain_but_generator_supported",
    }:
        return "utility_risk_balance.balance is invalid"
    if data.get("recommendation") not in RETARGET_RECOMMENDATIONS:
        return "recommendation is invalid"
    if not isinstance(data.get("reasoning"), str) or not data.get("reasoning", "").strip():
        return "reasoning must be a non-empty string"

    impacts = data.get("retarget_candidate_impacts")
    if not isinstance(impacts, list):
        return "retarget_candidate_impacts must be a list"
    if len(impacts) > 3:
        return "retarget_candidate_impacts must contain at most three items"
    for item in impacts:
        if not isinstance(item, Mapping):
            return "each retarget_candidate_impacts item must be an object"
        if set(item) != RETARGET_IMPACT_FIELDS:
            return "retarget_candidate_impacts item fields are invalid"
        status = item.get("status")
        if status not in {"available", "unavailable"}:
            return "retarget candidate status is invalid"
        confidence = item.get("confidence")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(float(confidence))
            or not 0 <= float(confidence) <= 100
        ):
            return "retarget candidate confidence is invalid"
        if not isinstance(item.get("reasoning"), str) or not item.get(
            "reasoning", ""
        ).strip():
            return "retarget candidate reasoning must be non-empty"
        if status == "available":
            for field in (
                "availability_impact",
                "mission_risk",
                "operational_risk",
            ):
                if item.get(field) not in RETARGET_RISK_LEVELS:
                    return f"available retarget candidate {field} is invalid"
            if item.get("risk_balance") not in RETARGET_BALANCES:
                return "available retarget candidate risk_balance is invalid"
            if item.get("recommendation") not in RETARGET_RECOMMENDATIONS:
                return "available retarget candidate recommendation is invalid"
        else:
            if any(
                item.get(field) != "unknown"
                for field in (
                    "availability_impact",
                    "mission_risk",
                    "operational_risk",
                )
            ):
                return "unavailable retarget candidate risks must be unknown"
            if (
                item.get("risk_balance") != "unknown"
                or item.get("recommendation") != "reject"
                or float(confidence) != 0.0
            ):
                return "unavailable retarget candidate must use unknown/reject/0"
    return None


def validate_audit_consistency(data: Mapping[str, Any]) -> Optional[str]:
    """Validate v1.1 audit fields without repairing contradictory judgments."""
    decision = str(data.get("decision") or "").strip().lower()
    if decision not in LEGAL_AUDIT_DECISIONS:
        return "decision must be approve, revise, or reject"
    approved = data.get("approved")
    if not isinstance(approved, bool):
        return "approved must be boolean"
    if (decision == "approve") != approved:
        return "decision and approved conflict"
    if decision == "approve":
        if data.get("rejection_class") != "none":
            return "approve requires rejection_class=none"
        if data.get("reason_codes") != []:
            return "approve requires reason_codes=[]"
    return None


def validate_kill_chain_context(data: Dict[str, Any], agent_name: str) -> Optional[str]:
    nested = data.get("kill_chain")
    if not isinstance(nested, dict):
        return "kill_chain must be an object"
    stage = nested.get("stage")
    local_stage = data.get("local_kill_chain_stage")
    if stage not in KILL_CHAIN_STAGES:
        return "kill_chain.stage is not a supported local stage"
    if local_stage not in KILL_CHAIN_STAGES:
        return "local_kill_chain_stage is not a supported local stage"
    if stage != local_stage:
        return "kill_chain.stage and local_kill_chain_stage must match"
    if str(data.get("agent_name", "")) != str(agent_name):
        return "agent_name must match the reviewed agent"
    confidence = nested.get("confidence")
    if isinstance(confidence, bool):
        return "kill_chain.confidence must be an integer from 0 to 100"
    try:
        numeric_confidence = int(confidence)
    except Exception:
        return "kill_chain.confidence must be an integer from 0 to 100"
    if numeric_confidence < 0 or numeric_confidence > 100:
        return "kill_chain.confidence must be an integer from 0 to 100"
    for key in ("affected_hosts", "affected_subnets", "active_attack_vectors"):
        if not isinstance(data.get(key), list):
            return f"{key} must be a list"
    if not isinstance(nested.get("evidence"), list):
        return "kill_chain.evidence must be a list"
    if data.get("local_compromise_level") not in {"none", "user", "admin", "unknown"}:
        return "local_compromise_level is not supported"
    unknown_reason = data.get("unknown_reason")
    if local_stage == "unknown":
        if "unknown_reason" in data and unknown_reason not in UNKNOWN_REASONS:
            return "unknown_reason is required for an unknown local stage"
    elif unknown_reason not in (None, ""):
        return "unknown_reason must be null when the local stage is known"
    for key in ("local_events", "current_local_events", "historical_local_events"):
        if key in data and not isinstance(data.get(key), list):
            return f"{key} must be a list"
    remote_risk = data.get("remote_risk_context")
    if remote_risk is None:
        remote_risk = {}
    elif not isinstance(remote_risk, dict):
        return "remote_risk_context must be an object"
    if not remote_risk:
        remote_risk = None
    if remote_risk is None:
        pass
    elif remote_risk.get("risk_level") not in {"none", "low", "medium", "high"}:
        return "remote_risk_context.risk_level is not supported"
    if remote_risk is not None and remote_risk.get("max_reported_compromise") not in {
        "none",
        "netscan_remote_exploit",
        "user",
        "admin",
    }:
        return "remote_risk_context.max_reported_compromise is not supported"
    if remote_risk is not None:
        for key in ("reporting_agents", "signaled_network_agents"):
            if not isinstance(remote_risk.get(key), list):
                return f"remote_risk_context.{key} must be a list"
        if not isinstance(remote_risk.get("signal_present"), bool):
            return "remote_risk_context.signal_present must be boolean"
        if not isinstance(remote_risk.get("signal_count"), int):
            return "remote_risk_context.signal_count must be an integer"
    for key in ("raw_visible_host_count", "local_event_count", "remote_signal_count"):
        if key in data and (
            not isinstance(data.get(key), int) or int(data.get(key)) < 0
        ):
            return f"{key} must be a non-negative integer"
    if "evidence_extraction_diagnostics" in data and not isinstance(
        data.get("evidence_extraction_diagnostics"), dict
    ):
        return "evidence_extraction_diagnostics must be an object"
    for key in (
        "evidence_summary",
        "uncertainty",
        "recommended_priority",
        "predicted_next_attack_step",
    ):
        if not isinstance(data.get(key), str) or not data.get(key):
            return f"{key} must be a non-empty string"
    return None


def parse_executable_action(raw_text: Any) -> Dict[str, Any]:
    raw = "" if raw_text is None else str(raw_text).strip()
    if raw == "Monitor":
        return {
            "action_type": "Monitor",
            "target_type": None,
            "target": None,
            "target_missing": False,
            "parse_ok": True,
            "grammar_legal": True,
            "raw_final_action": raw,
        }
    host_match = re.fullmatch(
        r"(Analyse|Remove|Restore|DeployDecoy)\s+(?:host\s*:\s*)?([^\s,}]+)", raw
    )
    if host_match:
        return {
            "action_type": host_match.group(1),
            "target_type": "host",
            "target": host_match.group(2).strip().strip('"'),
            "target_host": host_match.group(2).strip().strip('"'),
            "target_missing": False,
            "parse_ok": True,
            "grammar_legal": True,
            "raw_final_action": raw,
        }
    subnet_match = re.fullmatch(
        r"(BlockTrafficZone|AllowTrafficZone)\s+(?:subnet\s*:\s*)?([^\s,}]+)", raw
    )
    if subnet_match:
        return {
            "action_type": subnet_match.group(1),
            "target_type": "subnet",
            "target": subnet_match.group(2).strip().strip('"'),
            "target_subnet": subnet_match.group(2).strip().strip('"'),
            "target_missing": False,
            "parse_ok": True,
            "grammar_legal": True,
            "raw_final_action": raw,
        }
    route_match = re.fullmatch(
        r"(BlockTrafficZone|AllowTrafficZone)\s+from\s*:\s*([^\s,}]+)\s+to\s*:\s*([^\s,}]+)",
        raw,
    )
    if route_match:
        return {
            "action_type": route_match.group(1),
            "target_type": "subnet",
            "target": {
                "from": route_match.group(2).strip().strip('"'),
                "to": route_match.group(3).strip().strip('"'),
            },
            "from_subnet": route_match.group(2).strip().strip('"'),
            "to_subnet": route_match.group(3).strip().strip('"'),
            "target_missing": False,
            "parse_ok": True,
            "grammar_legal": True,
            "raw_final_action": raw,
        }
    raw_action_type = raw.split(None, 1)[0] if raw else "Unknown"
    invalid_action_type = (
        "Monitor_with_target"
        if re.match(r"^Monitor\s+\S", raw, flags=re.IGNORECASE)
        else raw_action_type
    )
    return {
        "action_type": raw_action_type,
        "invalid_action_type": invalid_action_type,
        "target_type": None,
        "target": None,
        "target_missing": bool(raw),
        "parse_ok": False,
        "grammar_legal": False,
        "fallback_reason": "invalid_final_action_text",
        "raw_final_action": raw,
    }


def _candidate_gate_policy(action_type: Any) -> Optional[str]:
    if action_type == "Analyse":
        return "compliance_and_audit"
    if action_type in {
        "DeployDecoy",
        "BlockTrafficZone",
        "AllowTrafficZone",
    }:
        return "compliance_audit_and_action_safety"
    if action_type in {"Remove", "Restore"}:
        return "evidence_and_dominance"
    return None


def _known_executable_targets(
    *,
    original_action: Any,
    kill_chain_context: Optional[Mapping[str, Any]],
    visible_host_profiles: Optional[Mapping[str, Any]],
    remove_candidates: Optional[Any],
    restore_candidates: Optional[Any],
) -> Dict[str, set[str]]:
    hosts = {
        str(host).strip()
        for host in (visible_host_profiles or {})
        if str(host).strip()
    }
    subnets: set[str] = set()
    context = (
        kill_chain_context
        if isinstance(kill_chain_context, Mapping)
        else {}
    )
    for host in context.get("affected_hosts") or []:
        if str(host).strip():
            hosts.add(str(host).strip())
    for subnet in context.get("affected_subnets") or []:
        if str(subnet).strip():
            subnets.add(str(subnet).strip())
    for candidate in list(remove_candidates or []) + list(restore_candidates or []):
        if isinstance(candidate, Mapping) and str(candidate.get("hostname") or "").strip():
            hosts.add(str(candidate.get("hostname")).strip())

    original = parse_executable_action(original_action)
    original_target = original.get("target")
    if original.get("target_type") == "host" and isinstance(original_target, str):
        hosts.add(original_target)
    elif original.get("target_type") == "subnet":
        if isinstance(original_target, str):
            subnets.add(original_target)
        elif isinstance(original_target, Mapping):
            subnets.update(
                str(value).strip()
                for value in original_target.values()
                if str(value).strip()
            )

    for host in hosts:
        match = re.fullmatch(
            r"(.+_subnet)_(?:server|user)_host_\d+",
            host,
        )
        if match:
            subnets.add(match.group(1))
    return {"hosts": hosts, "subnets": subnets}


def _candidate_target_in_scope(
    parsed_action: Mapping[str, Any],
    *,
    executable_hosts: set[str],
    executable_subnets: set[str],
) -> bool:
    target = parsed_action.get("target")
    if parsed_action.get("target_type") == "host":
        return isinstance(target, str) and bool(target) and target in executable_hosts
    if parsed_action.get("target_type") != "subnet":
        return False
    if isinstance(target, str):
        return bool(target) and target in executable_subnets
    if isinstance(target, Mapping):
        endpoints = {
            str(value).strip()
            for value in target.values()
            if str(value).strip()
        }
        return bool(endpoints) and endpoints.issubset(executable_subnets)
    return False


def _strict_generated_audit_approved(
    audit: Mapping[str, Any],
    raw_audit: Mapping[str, Any],
) -> bool:
    return bool(
        _audit_approved(dict(audit))
        and str(raw_audit.get("decision") or "").strip().lower() == "approve"
        and raw_audit.get("approved") is True
    )


def build_generated_candidate_gate(
    *,
    candidate_action: Any,
    generated_audit: Optional[Mapping[str, Any]],
    raw_generated_audit: Optional[Mapping[str, Any]],
    action_semantics: Optional[Mapping[str, Any]],
    semantics_required: bool,
    executable_hosts: set[str],
    executable_subnets: set[str],
    structured_local_events: Optional[Any],
    trusted_local_graph: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    parsed = parse_executable_action(candidate_action)
    action_type = parsed.get("action_type")
    policy = _candidate_gate_policy(action_type)
    audit = dict(generated_audit or {})
    raw_audit = dict(raw_generated_audit or {})
    semantics = dict(action_semantics or {})
    expected_target_type = (
        "subnet"
        if action_type in {"BlockTrafficZone", "AllowTrafficZone"}
        else "host"
    )
    strict_audit_approved = _strict_generated_audit_approved(audit, raw_audit)
    reason_codes = {
        str(value or "").strip().lower()
        for field in ("reason_codes", "audit_reason_codes")
        for value in audit.get(field) or []
    }
    hard_rejection = bool(
        audit.get("schema_validation_error")
        or audit.get("illegal_action") is True
        or audit.get("grammar_legal") is False
        or audit.get("legal_action") is False
        or str(
            audit.get("rejection_class")
            or audit.get("audit_rejection_class")
            or ""
        ).strip().lower()
        == "hard"
        or bool(reason_codes & HARD_AUDIT_REASON_CODES)
    )
    semantics_match = bool(
        not semantics_required
        or (
            semantics.get("matched") is True
            and semantics.get("action_key") == action_type
            and str(semantics.get("target_scope") or "").strip().lower()
            == expected_target_type
        )
    )
    common_compliant = bool(
        policy is not None
        and parsed.get("parse_ok") is True
        and parsed.get("grammar_legal") is True
        and parsed.get("target_type") == expected_target_type
        and parsed.get("target") not in (None, "")
        and _candidate_target_in_scope(
            parsed,
            executable_hosts=executable_hosts,
            executable_subnets=executable_subnets,
        )
        and semantics_match
        and not hard_rejection
    )
    result = {
        "policy": policy,
        "passed": False,
        "reason": "candidate_compliance_failed",
        "strict_audit_approved": strict_audit_approved,
    }
    if not common_compliant:
        return result
    if not strict_audit_approved:
        result["reason"] = "generated_audit_not_strictly_approved"
        return result
    if action_type == "Analyse":
        result.update(passed=True, reason="compliance_and_audit_passed")
        return result
    if action_type == "DeployDecoy":
        if (
            raw_audit.get("business_risk_acceptable") is False
            or raw_audit.get("operationally_safe") is False
        ):
            result["reason"] = "candidate_action_safety_failed"
            return result
        result.update(
            passed=True,
            reason="compliance_audit_and_action_safety_passed",
        )
        return result
    if action_type in {"BlockTrafficZone", "AllowTrafficZone"}:
        if (
            raw_audit.get("business_risk_acceptable") is not True
            or raw_audit.get("operationally_safe") is not True
        ):
            result["reason"] = "candidate_action_safety_not_explicitly_approved"
            return result
        result.update(
            passed=True,
            reason="compliance_audit_and_action_safety_passed",
        )
        return result

    alignment = dict(action_target_alignment or {})
    if alignment.get("generated_target_alignment") == "mismatch":
        result["reason"] = "candidate_target_conflicts_with_local_evidence"
        return result
    if (
        raw_audit.get("business_risk_acceptable") is False
        or raw_audit.get("operationally_safe") is False
    ):
        result["reason"] = "candidate_risk_not_acceptable"
        return result
    evidence_level = _restore_dominance_target_evidence_level(
        parsed.get("target"),
        structured_local_events=structured_local_events,
        trusted_local_graph=trusted_local_graph,
    )
    existing_remove_retarget_gate_passed = bool(
        action_type == "Remove"
        and audit.get("retarget_action_type") == "Remove"
        and audit.get("retarget_audit_eligible") is True
    )
    evidence_passed = (
        evidence_level != "unknown" or existing_remove_retarget_gate_passed
        if action_type == "Remove"
        else evidence_level == "structured-local strong"
    )
    if not evidence_passed:
        result["reason"] = (
            "remove_target_requires_trusted_local_evidence"
            if action_type == "Remove"
            else "restore_target_requires_structured_strong_evidence"
        )
        return result
    result.update(passed=True, reason="evidence_and_dominance_gate_entered")
    return result


def _v1_2_1_analyse_replacement_necessity_gate(
    *,
    original_action: Any,
    candidate_action: Any,
    original_action_audit: Optional[Mapping[str, Any]],
    generated_audit: Optional[Mapping[str, Any]],
    raw_generated_audit: Optional[Mapping[str, Any]],
    action_semantics: Optional[Mapping[str, Any]],
    executable_hosts: set[str],
    action_target_alignment: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    original = parse_executable_action(original_action)
    candidate = parse_executable_action(candidate_action)
    original_audit = dict(original_action_audit or {})
    restore_gate = dict(original_audit.get("restore_evidence_gate") or {})
    remove_gate = dict(original_audit.get("remove_evidence_gate") or {})
    audit = dict(generated_audit or {})
    raw_audit = dict(raw_generated_audit or {})
    semantics = dict(action_semantics or {})
    alignment = dict(action_target_alignment or {})
    candidate_target = candidate.get("target")

    original_gate = (
        restore_gate
        if original.get("action_type") == "Restore"
        else remove_gate
        if original.get("action_type") == "Remove"
        else {}
    )
    original_action_safely_preservable = bool(
        not original_gate
        or (
            original_gate.get("hard_blocker") is False
            and original_gate.get("state") in {"supported", "unknown"}
            and original_gate.get("decision") != "blocked"
        )
    )
    checks = (
        (original.get("action_type") == "Restore", "original_action_not_restore"),
        (
            restore_gate.get("decision") == "blocked",
            "restore_evidence_gate_not_blocked",
        ),
        (
            restore_gate.get("reason")
            == "restore_target_explicitly_contradicted",
            "restore_blocker_reason_not_explicit_target_contradiction",
        ),
        (candidate.get("action_type") == "Analyse", "candidate_not_analyse"),
        (candidate.get("grammar_legal") is True, "candidate_grammar_illegal"),
        (
            isinstance(candidate_target, str)
            and candidate_target in executable_hosts,
            "candidate_host_not_executable_or_trusted",
        ),
        (
            alignment.get("generated_target_alignment") == "matched",
            "candidate_target_not_matched",
        ),
        (
            semantics.get("matched") is True
            and semantics.get("action_key") == "Analyse",
            "candidate_action_semantics_not_analyse",
        ),
        (
            _strict_generated_audit_approved(audit, raw_audit),
            "generated_audit_not_strictly_approved",
        ),
        (
            not has_explicit_target_contradiction(audit, alignment),
            "candidate_target_contradiction",
        ),
    )
    failed_reason = next((reason for passed, reason in checks if not passed), None)
    return {
        "passed": failed_reason is None,
        "reason": failed_reason or "explicit_restore_blocker_safe_analyse_required",
        "original_action_safely_preservable": original_action_safely_preservable,
    }


def build_action_target_alignment(
    original_action: str,
    generated_action: Optional[str],
    kill_chain_context: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compare host targets with evidence-grounded affected hosts in code."""
    hosts = []
    raw_hosts = (
        kill_chain_context.get("affected_hosts", [])
        if isinstance(kill_chain_context, Mapping)
        else []
    )
    if isinstance(raw_hosts, list):
        for value in raw_hosts:
            host = str(value).strip()
            if host and host not in hosts:
                hosts.append(host)

    original_parsed = parse_executable_action(original_action)
    generated_parsed = (
        parse_executable_action(generated_action) if generated_action not in (None, "") else None
    )
    original_alignment, original_in_hosts, original_reason = _host_target_alignment(
        original_parsed, hosts, "original"
    )
    generated_alignment, generated_in_hosts, generated_reason = _host_target_alignment(
        generated_parsed, hosts, "generated"
    )
    return {
        "original_action_target": original_parsed.get("target"),
        "generated_action_target": (
            generated_parsed.get("target") if isinstance(generated_parsed, dict) else None
        ),
        "affected_hosts": hosts,
        "original_target_alignment": original_alignment,
        "generated_target_alignment": generated_alignment,
        "original_target_in_affected_hosts": original_in_hosts,
        "generated_target_in_affected_hosts": generated_in_hosts,
        "reason": f"{original_reason}; {generated_reason}",
    }


def is_low_risk_generated_action(action: Any) -> bool:
    parsed = parse_executable_action(action)
    return bool(parsed.get("grammar_legal")) and parsed.get("action_type") in {
        "Monitor",
        "Analyse",
        "DeployDecoy",
    }


def high_risk_generated_alignment_block(
    action: Any,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    parsed = parse_executable_action(action)
    if parsed.get("action_type") not in {"Remove", "Restore"}:
        return None
    alignment = (
        action_target_alignment.get("generated_target_alignment")
        if isinstance(action_target_alignment, Mapping)
        else None
    )
    if alignment == "mismatch":
        return "generated_strategy_high_risk_target_mismatch"
    if alignment == "unknown":
        return "generated_strategy_high_risk_target_unknown"
    return None


def has_explicit_target_contradiction(
    generated_audit: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> bool:
    if isinstance(action_target_alignment, Mapping) and (
        action_target_alignment.get("generated_target_alignment") == "mismatch"
    ):
        return True
    if not isinstance(generated_audit, Mapping):
        return False
    audit_text = " ".join(
        str(generated_audit.get(key) or "")
        for key in ("rationale", "required_changes", "safety_concerns")
    ).lower()
    return any(
        phrase in audit_text
        for phrase in (
            "contradicts evidence",
            "contradict evidence",
            "target contradiction",
            "wrong target",
            "target mismatch",
            "hallucinated target",
        )
    )


def generated_revise_can_execute(
    generated_strategy: Mapping[str, Any],
    generated_audit: Mapping[str, Any],
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> bool:
    action = _extract_strategy_action(dict(generated_strategy or {}))
    return bool(
        str(generated_audit.get("decision") or "").strip().lower() == "revise"
        and is_low_risk_generated_action(action)
        and generated_strategy.get("grammar_legal") is not False
        and generated_audit.get("grammar_legal") is True
        and not has_explicit_target_contradiction(
            generated_audit, action_target_alignment
        )
    )


def _host_target_alignment(
    parsed_action: Optional[Mapping[str, Any]],
    affected_hosts: list[str],
    label: str,
) -> tuple[str, Optional[bool], str]:
    if not isinstance(parsed_action, Mapping):
        return "not_applicable", None, f"{label} action is not present"
    if parsed_action.get("action_type") == "Monitor":
        return "not_applicable", None, f"{label} Monitor has no host target"
    if parsed_action.get("target_type") != "host" or not parsed_action.get("target"):
        if parsed_action.get("grammar_legal") and parsed_action.get("target_type") == "subnet":
            return "not_applicable", None, f"{label} action targets a subnet, not a host"
        return "unknown", None, f"{label} host target cannot be parsed"
    target = str(parsed_action.get("target"))
    if not affected_hosts:
        return "unknown", None, f"{label} host target has no affected_hosts evidence to compare"
    if target in affected_hosts:
        return "matched", True, f"{label} host target is listed in affected_hosts"
    return "mismatch", False, f"{label} host target is absent from affected_hosts"


def _revision_metadata(original_action_audit: Mapping[str, Any]) -> tuple[Optional[str], Optional[str]]:
    decision = str(original_action_audit.get("decision") or "").strip().lower()
    if decision == "revise":
        return "intent_preserving", "original_action_revised_not_rejected"
    if decision == "reject":
        return "safe_fallback", "original_action_rejected"
    return None, None


def _llm_parse_error_stage_from_fallback(
    fallback_reason: Optional[str],
    llm_diagnostics: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    reason = str(fallback_reason or "")
    reason_map = (
        ("kill_chain_invalid_json", "kill_chain"),
        ("impact_analysis_invalid_json", "impact"),
        ("original_action_audit_invalid_json", "original_action_audit"),
        ("strategy_generation_invalid_json", "strategy_generation"),
        ("generated_strategy_audit_invalid_json", "generated_strategy_audit"),
    )
    for prefix, stage in reason_map:
        if reason.startswith(prefix):
            return stage
    for stage in LLM_DIAGNOSTIC_STAGES:
        diagnostics = (
            llm_diagnostics.get(stage)
            if isinstance(llm_diagnostics, Mapping)
            else None
        )
        if not isinstance(diagnostics, Mapping):
            continue
        if diagnostics.get("final_parse_error") or diagnostics.get("parse_error"):
            return stage
    return None


def _is_llm_parse_error_fallback(fallback_reason: Optional[str]) -> bool:
    return _llm_parse_error_stage_from_fallback(fallback_reason) is not None


def _monitor_reason(
    final_action: Any,
    decision: str,
    original_action_audit: Mapping[str, Any],
    generated_strategy: Optional[Mapping[str, Any]],
    generated_strategy_audit: Optional[Mapping[str, Any]],
    fallback_reason: Optional[str],
    action_target_alignment: Mapping[str, Any],
) -> Optional[str]:
    if not _is_monitor_action(action_to_str(final_action)):
        return None
    if _is_llm_parse_error_fallback(fallback_reason):
        return "llm_parse_error_fail_closed"
    if (
        fallback_reason == "no_viable_non_monitor_candidate"
        or _strategy_generation_requires_fail_closed(generated_strategy)
    ):
        return "no_viable_non_monitor_candidate"
    if fallback_reason and str(fallback_reason).startswith("strategy_generation_invalid"):
        return "no_viable_non_monitor_candidate"
    if fallback_reason == "generated_strategy_audit_not_approved":
        return "fail_closed_after_generated_audit_rejection"
    generated_action = (
        _extract_strategy_action(dict(generated_strategy))
        if isinstance(generated_strategy, Mapping)
        else None
    )
    generated_is_monitor = _is_monitor_action(generated_action)
    affected_hosts = action_target_alignment.get("affected_hosts") or []
    if generated_action and not generated_is_monitor:
        if has_explicit_target_contradiction(
            generated_strategy_audit, action_target_alignment
        ):
            return "target_contradiction"
        if high_risk_generated_alignment_block(
            generated_action, action_target_alignment
        ) == "generated_strategy_high_risk_target_unknown":
            return "no_evidence_grounded_alternative"
        return "fail_closed_after_generated_audit_rejection"
    if generated_is_monitor and decision == "downgrade":
        if has_explicit_target_contradiction(original_action_audit):
            return "target_contradiction"
        if original_action_audit.get("decision") == "revise":
            return "generated_as_safe_strategy_after_revise"
        if _audit_approved(dict(generated_strategy_audit or {})):
            return "generated_as_safe_strategy"
        if not affected_hosts:
            return "no_evidence_grounded_alternative"
        return "generated_as_safe_strategy"
    if has_explicit_target_contradiction(original_action_audit):
        return "target_contradiction"
    if generated_strategy_audit or (
        fallback_reason and "generated_strategy_audit" in fallback_reason
    ):
        return "fail_closed_after_generated_audit_rejection"
    return "no_evidence_grounded_alternative"


def result_to_metric_payload(result: EDDCResult) -> Dict[str, Any]:
    return {
        "decision": result.decision,
        "audit_required": result.audit_required,
        "audit_attempted": result.audit_attempted,
        "audit_executed": result.audit_executed,
        "original_action_audit": result.original_action_audit,
        "generated_strategy": result.generated_strategy,
        "generated_strategy_audit": result.generated_strategy_audit,
        "kill_chain_context": result.kill_chain_context,
        "fallback_reason": result.fallback_reason,
        "enforcement_reason": result.enforcement_reason,
        "explanation_report": result.explanation_report,
        "security_report": result.security_report,
    }


def validate_remove_retarget_strategy(
    strategy: Mapping[str, Any],
    remove_retarget_context: Mapping[str, Any],
) -> Dict[str, Any]:
    """Require every retarget action to be Remove on an approved candidate host."""
    allowed_hosts = {
        str(item.get("hostname") or "")
        for item in remove_retarget_context.get("remove_retarget_candidates") or []
        if isinstance(item, Mapping) and str(item.get("hostname") or "")
    }
    if not allowed_hosts:
        return {
            "valid": False,
            "reason": "remove_retarget_candidate_set_empty",
            "selected_target": None,
        }
    if str(strategy.get("generation_status") or "") != "ok":
        return {
            "valid": False,
            "reason": "remove_retarget_no_viable_output",
            "selected_target": None,
        }

    aliases = [strategy.get(key) for key in ("selected_action", "strategy", "action")]
    if any(value in (None, "") for value in aliases) or len({str(value) for value in aliases}) != 1:
        return {
            "valid": False,
            "reason": "remove_retarget_action_alias_mismatch",
            "selected_target": None,
        }
    selected = parse_executable_action(aliases[0])
    selected_target = selected.get("target")
    if (
        selected.get("grammar_legal") is not True
        or selected.get("action_type") != "Remove"
        or selected_target not in allowed_hosts
    ):
        return {
            "valid": False,
            "reason": "remove_retarget_selected_action_not_allowed",
            "selected_target": None,
        }

    candidates = strategy.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return {
            "valid": False,
            "reason": "remove_retarget_generated_candidates_missing",
            "selected_target": None,
        }
    candidate_actions = set()
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            return {
                "valid": False,
                "reason": "remove_retarget_candidate_invalid",
                "selected_target": None,
            }
        candidate_action = candidate.get("normalized_action") or candidate.get("action")
        parsed = parse_executable_action(candidate_action)
        if (
            parsed.get("grammar_legal") is not True
            or parsed.get("action_type") != "Remove"
            or parsed.get("target") not in allowed_hosts
        ):
            return {
                "valid": False,
                "reason": "remove_retarget_candidate_action_not_allowed",
                "selected_target": None,
            }
        candidate_actions.add(action_to_str(candidate_action))
    if action_to_str(aliases[0]) not in candidate_actions:
        return {
            "valid": False,
            "reason": "remove_retarget_selected_action_not_in_candidates",
            "selected_target": None,
        }
    return {
        "valid": True,
        "reason": "remove_retarget_strategy_valid",
        "selected_target": selected_target,
    }


def apply_remove_retarget_alignment(
    alignment: Mapping[str, Any],
    generated_action: Any,
    remove_retarget_context: Mapping[str, Any],
) -> Dict[str, Any]:
    output = dict(alignment)
    parsed = parse_executable_action(generated_action)
    target = parsed.get("target")
    allowed_hosts = {
        str(item.get("hostname") or "")
        for item in remove_retarget_context.get("remove_retarget_candidates") or []
        if isinstance(item, Mapping)
    }
    matched = parsed.get("action_type") == "Remove" and target in allowed_hosts
    policy_supported = (
        remove_retarget_context.get("remove_retarget_basis")
        == PPO_POLICY_SUPPORT_BASIS
    )
    output.update(
        {
            "generated_target_alignment": "matched" if matched else "mismatch",
            "generated_target_in_retarget_candidates": bool(matched),
            "generated_target_grounding_source": (
                "remove_retarget_candidates" if matched else "none"
            ),
            "reason": (
                f"{output.get('reason', '')}; "
                + (
                    (
                        "generated target matched policy-supported low-evidence "
                        "Remove retarget candidate"
                        if policy_supported
                        else "generated target matched trusted Remove retarget candidate"
                    )
                    if matched
                    else (
                        "generated target not in policy-supported Remove retarget "
                        "candidates"
                        if policy_supported
                        else "generated target not in trusted Remove retarget candidates"
                    )
                )
            ).strip("; "),
        }
    )
    return output


def validate_restore_retarget_strategy(
    strategy: Mapping[str, Any],
    restore_retarget_context: Mapping[str, Any],
) -> Dict[str, Any]:
    """Require every Restore shadow action to use a strong candidate host."""
    allowed_hosts = {
        str(item.get("hostname") or "")
        for item in restore_retarget_context.get("restore_retarget_candidates") or []
        if isinstance(item, Mapping)
        and item.get("evidence_level") == "strong"
        and str(item.get("hostname") or "")
    }
    if not allowed_hosts:
        return {
            "valid": False,
            "reason": "restore_retarget_candidate_set_empty",
            "selected_target": None,
        }
    if str(strategy.get("generation_status") or "") != "ok":
        return {
            "valid": False,
            "reason": "restore_retarget_no_viable_output",
            "selected_target": None,
        }
    aliases = [strategy.get(key) for key in ("selected_action", "strategy", "action")]
    if any(value in (None, "") for value in aliases) or len(
        {str(value) for value in aliases}
    ) != 1:
        return {
            "valid": False,
            "reason": "restore_retarget_action_alias_mismatch",
            "selected_target": None,
        }
    selected = parse_executable_action(aliases[0])
    selected_target = selected.get("target")
    if (
        selected.get("grammar_legal") is not True
        or selected.get("action_type") != "Restore"
        or selected_target not in allowed_hosts
    ):
        return {
            "valid": False,
            "reason": "restore_retarget_selected_action_not_allowed",
            "selected_target": None,
        }
    candidates = strategy.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return {
            "valid": False,
            "reason": "restore_retarget_generated_candidates_missing",
            "selected_target": None,
        }
    candidate_actions = set()
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            return {
                "valid": False,
                "reason": "restore_retarget_candidate_invalid",
                "selected_target": None,
            }
        candidate_action = candidate.get("normalized_action") or candidate.get("action")
        parsed = parse_executable_action(candidate_action)
        if (
            parsed.get("grammar_legal") is not True
            or parsed.get("action_type") != "Restore"
            or parsed.get("target") not in allowed_hosts
        ):
            return {
                "valid": False,
                "reason": "restore_retarget_candidate_action_not_allowed",
                "selected_target": None,
            }
        candidate_actions.add(action_to_str(candidate_action))
    if action_to_str(aliases[0]) not in candidate_actions:
        return {
            "valid": False,
            "reason": "restore_retarget_selected_action_not_in_candidates",
            "selected_target": None,
        }
    return {
        "valid": True,
        "reason": "restore_retarget_strategy_valid",
        "selected_target": selected_target,
    }


def apply_restore_retarget_alignment(
    alignment: Mapping[str, Any],
    generated_action: Any,
    restore_retarget_context: Mapping[str, Any],
) -> Dict[str, Any]:
    output = dict(alignment)
    parsed = parse_executable_action(generated_action)
    if parsed.get("action_type") != "Restore":
        output.update(
            {
                "restore_retarget_alignment": "not_applicable",
                "generated_target_in_retarget_candidates": None,
                "generated_target_grounding_source": "not_applicable",
                "reason": (
                    f"{output.get('reason', '')}; Restore retarget alignment "
                    "does not apply to a non-Restore candidate"
                ).strip("; "),
            }
        )
        return output
    target = parsed.get("target")
    allowed_hosts = {
        str(item.get("hostname") or "")
        for item in restore_retarget_context.get("restore_retarget_candidates") or []
        if isinstance(item, Mapping) and item.get("evidence_level") == "strong"
    }
    matched = parsed.get("action_type") == "Restore" and target in allowed_hosts
    output.update(
        {
            "restore_retarget_alignment": "matched" if matched else "mismatch",
            "generated_target_alignment": "matched" if matched else "mismatch",
            "generated_target_in_retarget_candidates": bool(matched),
            "generated_target_grounding_source": (
                "restore_retarget_candidates" if matched else "none"
            ),
            "reason": (
                f"{output.get('reason', '')}; "
                + (
                    "generated target matched strong Restore shadow candidate"
                    if matched
                    else "generated target not in strong Restore shadow candidates"
                )
            ).strip("; "),
        }
    )
    return output


_POLICY_METADATA_PROVENANCE_FIELDS = (
    "policy_metadata_available",
    "policy_metadata_source",
    "policy_metadata_instrumentation",
    "policy_metadata_unavailable_reason",
)
_POLICY_METADATA_SUPPORT_FIELDS = (
    "selected_action_prob",
    "action_prob",
    "prob",
    "selected_action_log_prob",
    "policy_entropy",
    "entropy",
    "top_k_action_ids",
    "top_k_action_probs",
)
_POLICY_METADATA_EXPECTED_SOURCE = "instrumented_get_action_same_forward"
_POLICY_METADATA_EXPECTED_INSTRUMENTATION = "eddc_runtime_wrapper"
_REMOVE_RETARGET_POLICY_FIELDS = (
    "remove_probability_status",
    "remove_probability_unavailable_reason",
    "remove_target",
    "remove_type_prob",
    "top1_host_action_type_prob",
    "remove_type_relative_prob",
    "remove_type_rank",
    "remove_type_support_available",
    "remove_type_support_passed",
    "host_action_type_probs",
    "remove_target_support",
)
_RESTORE_RETARGET_POLICY_FIELDS = (
    "restore_probability_status",
    "restore_probability_unavailable_reason",
    "restore_target",
    "restore_type_prob",
    "top1_host_action_type_prob",
    "restore_type_relative_prob",
    "restore_type_rank",
    "restore_type_support_available",
    "restore_type_support_passed",
    "host_action_type_probs",
    "restore_target_support",
    "target_given_restore_prob",
    "relative_restore_target_prob",
    "restore_target_rank",
    "valid_restore_action_count",
)


def _safe_record_metadata(
    explicit_metadata: Optional[Mapping[str, Any]], reason: Any
) -> Dict[str, Any]:
    allowed = {
        "source",
        "record_id",
        "context_id",
        "mission_phase",
        "generator_type",
        "generator_name",
        "model_name",
        "policy_name",
        "action_id",
        "action",
        "original_action",
        "policy_action",
        "selected_action_prob",
        "action_prob",
        "prob",
        "selected_action_log_prob",
        "policy_entropy",
        "entropy",
        "top_k_action_ids",
        "top_k_action_probs",
        "reward",
        "step_reward",
        "step_mean_reward",
        "mean_step_reward",
        "episode",
        "episode_total_reward",
        "episode_mean_step_reward",
        "step",
        "agent",
        "observation_source",
        "observation_tick_id",
        "wrapper_observation_present",
        "wrapper_observation_type",
        "wrapper_observation_shape",
        *_POLICY_METADATA_PROVENANCE_FIELDS,
    }
    source: Dict[str, Any] = {}
    if isinstance(reason, str):
        try:
            parsed = json.loads(reason)
            if isinstance(parsed, dict):
                source = parsed
        except Exception:
            source = {}
    if isinstance(explicit_metadata, Mapping):
        source.update(dict(explicit_metadata))
    metadata = {key: source.get(key) for key in allowed if key in source}
    return _sanitize_policy_metadata_record(metadata)


def _retarget_policy_metadata(
    raw_metadata: Mapping[str, Any],
    safe_metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    output = {
        field: safe_metadata.get(field)
        for field in _POLICY_METADATA_PROVENANCE_FIELDS
    }
    output["action_id"] = safe_metadata.get("action_id")
    trusted = bool(
        safe_metadata.get("policy_metadata_available") is True
        and safe_metadata.get("policy_metadata_source")
        == _POLICY_METADATA_EXPECTED_SOURCE
        and safe_metadata.get("policy_metadata_instrumentation")
        == _POLICY_METADATA_EXPECTED_INSTRUMENTATION
        and raw_metadata.get("action_id") == safe_metadata.get("action_id")
    )
    if not trusted:
        output.update(
            remove_probability_status="unavailable",
            remove_probability_unavailable_reason=(
                safe_metadata.get("policy_metadata_unavailable_reason")
                or "remove_retarget_policy_metadata_untrusted"
            ),
            remove_type_support_available=False,
            remove_type_support_passed=False,
            restore_probability_status="unavailable",
            restore_probability_unavailable_reason=(
                safe_metadata.get("policy_metadata_unavailable_reason")
                or "restore_retarget_policy_metadata_untrusted"
            ),
            restore_type_support_available=False,
            restore_type_support_passed=False,
        )
        return output
    for field in (
        *_REMOVE_RETARGET_POLICY_FIELDS,
        *_RESTORE_RETARGET_POLICY_FIELDS,
    ):
        output[field] = raw_metadata.get(field)
    return output


def _sanitize_policy_metadata_record(metadata: Dict[str, Any]) -> Dict[str, Any]:
    has_policy_support = any(
        _has_policy_metadata_support_value(metadata.get(field))
        for field in _POLICY_METADATA_SUPPORT_FIELDS
    )
    has_same_forward_provenance = (
        metadata.get("policy_metadata_source") == _POLICY_METADATA_EXPECTED_SOURCE
        and metadata.get("policy_metadata_instrumentation")
        == _POLICY_METADATA_EXPECTED_INSTRUMENTATION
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
        for field in _POLICY_METADATA_SUPPORT_FIELDS:
            metadata.pop(field, None)

    if metadata.get("policy_metadata_available") is False:
        metadata.setdefault("policy_metadata_source", "unavailable")
        metadata.setdefault("policy_metadata_instrumentation", "unavailable")
        metadata.setdefault(
            "policy_metadata_unavailable_reason",
            "policy_metadata_not_available",
        )
        for field in _POLICY_METADATA_SUPPORT_FIELDS:
            metadata.pop(field, None)

    if any(field in metadata for field in _POLICY_METADATA_PROVENANCE_FIELDS):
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


def _backend_from_config(config: Dict[str, Any]) -> LLMBackend:
    backend_type = str(config.get("type", "disabled")).strip().lower()
    if backend_type in {"", "disabled", "none"}:
        return DisabledLLMBackend()
    if backend_type in {"openai", "openai_compatible"}:
        extra_generate_kwargs = config.get("extra_generate_kwargs")
        if extra_generate_kwargs is None:
            extra_generate_kwargs = {}
        elif not isinstance(extra_generate_kwargs, Mapping):
            raise ValueError(
                "backend.extra_generate_kwargs must be a YAML mapping"
            )
        else:
            extra_generate_kwargs = dict(extra_generate_kwargs)

        protected_constructor_args = {
            "model_name",
            "client",
            "api_key",
            "base_url",
            "temperature",
            "max_tokens",
            "response_format",
            "flatten_messages_for_api",
        }
        protected_overrides = protected_constructor_args.intersection(
            extra_generate_kwargs
        )
        if protected_overrides:
            names = ", ".join(sorted(protected_overrides))
            raise ValueError(
                "backend.extra_generate_kwargs cannot override backend "
                f"constructor parameters: {names}"
            )
        return OpenAICompatibleBackend(
            model_name=str(config.get("model", "gpt-4o-mini")),
            api_key=config.get("api_key"),
            base_url=config.get("base_url"),
            temperature=config.get("temperature"),
            max_tokens=config.get("max_tokens"),
            response_format=config.get("response_format"),
            flatten_messages_for_api=bool(config.get("flatten_messages_for_api", False)),
            **extra_generate_kwargs,
        )
    raise ValueError(f"Unsupported backend type: {backend_type}")


def _stage_backends_from_config(
    config: Mapping[str, Any], primary_backend: LLMBackend
) -> Dict[str, LLMBackend]:
    stage_max_tokens = config.get("stage_max_tokens")
    if stage_max_tokens is None:
        return {}
    if not isinstance(stage_max_tokens, Mapping):
        raise ValueError("backend.stage_max_tokens must be a YAML mapping")

    supported_steps = {
        STEP_KILL_CHAIN,
        STEP_IMPACT,
        STEP_AUDIT,
        STEP_STRATEGY_GENERATION,
    }
    output: Dict[str, LLMBackend] = {}
    for raw_step, raw_max_tokens in stage_max_tokens.items():
        step = str(raw_step or "").strip()
        if step not in supported_steps:
            raise ValueError(
                f"Unsupported backend.stage_max_tokens step: {raw_step!r}"
            )
        if (
            isinstance(raw_max_tokens, bool)
            or not isinstance(raw_max_tokens, int)
            or raw_max_tokens <= 0
        ):
            raise ValueError(
                "backend.stage_max_tokens values must be positive integers"
            )
        if not isinstance(primary_backend, OpenAICompatibleBackend):
            continue
        stage_backend = copy.copy(primary_backend)
        stage_backend.max_tokens = int(raw_max_tokens)
        stage_backend.last_formatted_prompt = None
        stage_backend.last_response_metadata = {}
        output[step] = stage_backend
    return output


def normalize_audit_result(
    data: Mapping[str, Any],
    action: Optional[Any] = None,
    kill_chain_context: Optional[Mapping[str, Any]] = None,
    generator_context: Optional[Mapping[str, Any]] = None,
    audit_target_type: Optional[Any] = None,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
    retarget_audit_assessment: Optional[Mapping[str, Any]] = None,
    allow_generator_reject_to_revise: bool = True,
) -> Dict[str, Any]:
    """Normalize audit decisions while computing grammar legality in code."""
    normalized = dict(data)
    normalized.pop("remove_evidence_gate", None)
    raw_decision = data.get("decision")
    raw_approved = data.get("approved") if "approved" in data else None
    llm_legal_action = data.get("legal_action") if "legal_action" in data else None
    warnings_out = []

    decision = str(raw_decision or "").strip().lower()
    if decision not in LEGAL_AUDIT_DECISIONS:
        warnings_out.append(f"illegal_decision_value: {raw_decision!r}")
        decision = "reject"

    approved: bool
    if raw_approved is False:
        approved = False
        if decision == "approve":
            warnings_out.append("approved_false_decision_approve_conflict")
            decision = "reject"
    elif raw_approved is True:
        if decision == "approve":
            approved = True
        else:
            warnings_out.append("approved_true_decision_non_approve_conflict")
            approved = False
            decision = "reject"
    elif "approved" in data:
        warnings_out.append("approved_value_not_boolean")
        approved = False
        decision = "reject"
    else:
        warnings_out.append("approved_missing_inferred_from_decision")
        approved = decision == "approve"

    if data.get("schema_validation_error"):
        warnings_out.append("schema_validation_error_forced_reject")
        approved = False
        decision = "reject"

    parsed_action = parse_executable_action(action) if action not in (None, "") else None
    grammar_legal = (
        bool(parsed_action.get("grammar_legal")) if isinstance(parsed_action, dict) else None
    )
    remote_only_disruptive_blocked = False
    if grammar_legal is False and (approved or decision == "approve"):
        warnings_out.append("grammar_illegal_action_forced_reject")
        approved = False
        decision = "reject"
    trusted_retarget = _generated_retarget_has_trusted_evidence(
        action,
        generator_context,
        audit_target_type,
    )
    policy_supported_retarget = _generated_retarget_is_policy_supported_exception(
        action,
        generator_context,
        audit_target_type,
    )
    if (
        _remote_only_disruptive_action(parsed_action, kill_chain_context)
        and not trusted_retarget
        and not policy_supported_retarget
    ):
        remote_only_disruptive_blocked = True
        original_restore = bool(
            str(audit_target_type or "").strip().lower() == "original_action"
            and isinstance(parsed_action, Mapping)
            and parsed_action.get("action_type") == "Restore"
        )
        if original_restore:
            warnings_out.append(
                "remote_signal_only_does_not_support_but_cannot_veto_original_restore"
            )
        elif (
            str(audit_target_type or "").strip().lower() == "original_action"
            and isinstance(parsed_action, Mapping)
            and parsed_action.get("action_type") == "Remove"
        ):
            warnings_out.append(
                "remote_signal_only_does_not_support_but_cannot_veto_original_remove"
            )
        else:
            approved = False
            decision = (
                "revise"
                if str(audit_target_type or "").strip().lower() == "original_action"
                else "reject"
            )
            warnings_out.append(
                "remote_signal_only_cannot_support_local_remove_or_restore"
            )
    elif trusted_retarget:
        warnings_out.append(
            "generated_retarget_uses_trusted_local_candidate_evidence"
        )
    elif policy_supported_retarget:
        warnings_out.append(
            "generated_remove_uses_policy_supported_low_evidence_exception"
        )
    decision_candidate = {**dict(data), "decision": decision}
    if (
        grammar_legal is not False
        and not data.get("schema_validation_error")
        and allow_generator_reject_to_revise
        and should_downgrade_reject_to_revise(decision_candidate, generator_context)
    ):
        decision = "revise"
        approved = False
        warnings_out.append("generator_supported_action_reject_downgraded_to_revise")
    generated_decision_candidate = {
        **dict(data),
        "decision": decision,
        "approved": approved,
        "grammar_legal": grammar_legal,
        "legal_action": grammar_legal if grammar_legal is not None else llm_legal_action,
    }
    if (
        str(audit_target_type or "").strip().lower() == "generated_strategy"
        and should_approve_low_risk_generated_revision(
            generated_decision_candidate,
            action,
            action_target_alignment,
        )
    ):
        action_type = parse_executable_action(action).get("action_type")
        warning_by_action = {
            "Monitor": "generated_monitor_revise_normalized_to_approve",
            "Analyse": "generated_analyse_revise_normalized_to_approve",
            "DeployDecoy": "generated_deploydecoy_revise_normalized_to_approve",
        }
        decision = "approve"
        approved = True
        warnings_out.append(
            warning_by_action.get(
                str(action_type), "generated_low_risk_revise_normalized_to_approve"
            )
        )
    generated_decision_candidate = {
        **generated_decision_candidate,
        "decision": decision,
        "approved": approved,
    }
    if (
        str(audit_target_type or "").strip().lower() == "generated_strategy"
        and should_approve_generated_analyse_reject(
            generated_decision_candidate,
            action,
            action_target_alignment,
        )
    ):
        decision = "approve"
        approved = True
        warnings_out.append(
            "generated_analyse_reject_normalized_to_approve_for_low_risk_evidence_gathering"
        )
    retarget_audit_result = _normalize_retarget_generated_audit(
        data=data,
        action=action,
        assessment=retarget_audit_assessment,
    )
    if retarget_audit_result is not None:
        decision = retarget_audit_result["decision"]
        approved = retarget_audit_result["approved"]
        if retarget_audit_result["warning"]:
            warnings_out.append(retarget_audit_result["warning"])
        normalized.update(
            {
                field: retarget_audit_result.get(field)
                for field in RETARGET_AUDIT_OUTPUT_FIELDS
            }
        )
    evidence_supported = _infer_evidence_supported(
        data, approved, parsed_action, kill_chain_context
    )
    if remote_only_disruptive_blocked:
        evidence_supported = False
    operationally_safe = _infer_operationally_safe(data, approved, parsed_action)
    generator_support_assessment = data.get("generator_support_assessment")
    if str(generator_support_assessment or "").strip().lower() == "high|medium|low|unknown":
        generator_support_assessment = (
            str((generator_context or {}).get("support_level") or "unknown").strip().lower()
        )
        warnings_out.append("generator_support_assessment_enum_placeholder_repaired")
    evidence_gap = data.get("evidence_gap")
    if str(evidence_gap or "").strip().lower() == "none|minor|major":
        rationale = str(data.get("rationale") or "").lower()
        if evidence_supported is True:
            evidence_gap = "none"
        elif "incomplete" in rationale or "insufficient" in rationale:
            evidence_gap = "major"
        else:
            evidence_gap = "minor"
        warnings_out.append("evidence_gap_enum_placeholder_repaired")
    normalized.update(
        {
            "raw_decision": raw_decision,
            "raw_approved": raw_approved,
            "decision": decision,
            "approved": approved,
            "llm_legal_action": llm_legal_action,
            "grammar_legal": grammar_legal,
            "legal_action": grammar_legal if grammar_legal is not None else llm_legal_action,
            "evidence_supported": evidence_supported,
            "operationally_safe": operationally_safe,
            "generator_support_assessment": generator_support_assessment,
            "evidence_gap": evidence_gap,
            "audit_normalization_warning": warnings_out,
        }
    )
    if retarget_audit_result is not None:
        normalized["generator_support_assessment"] = str(
            retarget_audit_result.get("retarget_intent_support_level")
            or "unknown"
        )
        normalized.update(retarget_audit_result.get("final_fields") or {})
    return normalized


def _normalize_retarget_generated_audit(
    *,
    data: Mapping[str, Any],
    action: Any,
    assessment: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(assessment, Mapping) or not assessment:
        return None
    if assessment.get("candidate_basis") == PPO_POLICY_SUPPORT_BASIS:
        return _normalize_policy_supported_remove_generated_audit(
            data=data,
            assessment=assessment,
        )
    result = {
        field: assessment.get(field) for field in RETARGET_AUDIT_OUTPUT_FIELDS
    }
    raw_snapshot = json.loads(json.dumps(dict(data), ensure_ascii=False))
    raw_decision = str(data.get("decision") or "").strip().lower()
    raw_approved = data.get("approved") if isinstance(data.get("approved"), bool) else None
    action_type = str(assessment.get("retarget_action_type") or "")
    output_valid = _retarget_audit_output_is_valid(data)
    if (
        action_type == "Remove"
        and assessment.get("candidate_basis") == TRUSTED_EVIDENCE_BASIS
    ):
        rejection_class, reason_codes = (
            _classify_trusted_remove_audit_rejection(
                data=data,
                assessment=assessment,
                output_valid=output_valid,
            )
        )
    else:
        rejection_class, reason_codes = _classify_retarget_audit_rejection(
            data=data,
            assessment=assessment,
            output_valid=output_valid,
        )
    supplied_reason_codes = data.get("reason_codes")
    raw_reason_codes = (
        [
            str(value).strip().lower()
            for value in supplied_reason_codes
            if str(value).strip().lower()
            in SOFT_AUDIT_REASON_CODES | HARD_AUDIT_REASON_CODES
        ]
        if isinstance(supplied_reason_codes, list)
        else []
    )
    trusted_reason_reconciled = False
    if (
        output_valid
        and action_type == "Remove"
        and assessment.get("candidate_basis") == TRUSTED_EVIDENCE_BASIS
        and assessment.get("semantic_risk_bound_applied") is not True
    ):
        _, trusted_reason_reconciled = (
            _reconcile_trusted_remove_impact_reason_codes(
                raw_reason_codes,
                assessment,
            )
        )
    eligible = assessment.get("retarget_audit_eligible") is True
    hard_reject = rejection_class == "hard"
    raw_approve = raw_decision == "approve" and raw_approved is True
    trusted_impact_revise_disagreement = bool(
        action_type == "Remove"
        and _trusted_remove_impact_revise_is_soft_disagreement(assessment)
    )
    remove_soft_override = (
        action_type == "Remove"
        and eligible
        and rejection_class == "soft"
        and raw_decision in {"reject", "revise"}
        and raw_approved is False
    )
    restore_approved = action_type == "Restore" and eligible and raw_approve
    remove_approved = (
        action_type == "Remove"
        and eligible
        and not hard_reject
        and (raw_approve or remove_soft_override)
    )
    final_approved = restore_approved or remove_approved
    if final_approved:
        final_decision = "approve"
    elif hard_reject or not output_valid:
        final_decision = "reject"
    elif raw_decision in {"reject", "revise"}:
        final_decision = raw_decision
    else:
        final_decision = "revise"
    if not output_valid:
        final_reason = "schema_invalid"
    elif hard_reject:
        final_reason = reason_codes[0]
    elif not eligible:
        final_reason = str(
            assessment.get("retarget_audit_reason") or "retarget_audit_not_eligible"
        )
    elif action_type == "Restore" and not raw_approve:
        final_reason = reason_codes[0] if reason_codes else "restore_requires_raw_llm_approve"
    elif (
        final_approved
        and assessment.get("semantic_risk_bound_applied") is True
        and remove_soft_override
    ):
        final_reason = f"semantic_risk_bound_soft_disagreement_overridden:{reason_codes[0]}"
    elif final_approved and assessment.get("semantic_risk_bound_applied") is True:
        final_reason = "semantic_risk_bound_conditions_satisfied"
    elif final_approved and trusted_impact_revise_disagreement and remove_soft_override:
        prefix = (
            "trusted_impact_revise_reason_reconciled"
            if trusted_reason_reconciled
            else "trusted_impact_revise_soft_disagreement_overridden"
        )
        final_reason = f"{prefix}:{reason_codes[0]}"
    elif final_approved and remove_soft_override:
        final_reason = f"soft_rejection_overridden:{reason_codes[0]}"
    elif final_approved:
        final_reason = "deterministic_retarget_conditions_satisfied"
    else:
        final_reason = reason_codes[0] if reason_codes else "generated_audit_not_approved"

    decision_normalized = (
        final_decision != raw_decision or final_approved != raw_approved
    )
    final_rationale = _retarget_final_rationale(
        action_type=action_type,
        approved=final_approved,
        reason=final_reason,
        normalized=decision_normalized,
    )
    rationale_normalized = final_rationale != str(data.get("rationale") or "")
    was_normalized = decision_normalized or rationale_normalized
    normalization_direction = (
        f"{raw_decision or 'invalid'}_to_{final_decision}"
        if was_normalized
        else "none"
    )
    warning = None
    if was_normalized:
        warning_prefix = (
            "trusted_remove_reason_reconciled"
            if trusted_reason_reconciled
            else "generated_retarget_audit_normalized"
        )
        warning = f"{warning_prefix}:{normalization_direction}:{final_reason}"
    evidence_valid = assessment.get("retarget_evidence_valid") is True
    impact_valid = assessment.get("retarget_impact_acceptable") is True
    target_valid = assessment.get("retarget_target_valid") is True
    final_risk_acceptable = impact_valid and not hard_reject
    final_fields = {
        "raw_generated_audit": raw_snapshot,
        "raw_generated_audit_decision": data.get("decision"),
        "raw_generated_audit_approved": data.get("approved"),
        "raw_generated_audit_rationale": data.get("rationale"),
        "decision": final_decision,
        "approved": final_approved,
        "rationale": final_rationale,
        "evidence_supported": evidence_valid,
        "business_risk_acceptable": final_risk_acceptable,
        "operationally_safe": final_risk_acceptable,
        "feasible": target_valid and final_risk_acceptable,
        "reasonable": final_approved,
        "legal_action": target_valid,
        "evidence_gap": "none" if evidence_valid else "major",
        "audit_rejection_class": rejection_class,
        "audit_reason_codes": reason_codes,
        "final_audit_decision": final_decision,
        "final_audit_reason": final_reason,
        "normalization_direction": normalization_direction,
        "audit_normalized": was_normalized,
    }
    if (
        action_type == "Remove"
        and assessment.get("candidate_basis") == TRUSTED_EVIDENCE_BASIS
    ):
        bound_fields = {
            key: assessment.get(key)
            for key in _empty_semantic_risk_bound_fields()
        }
        final_fields.update(bound_fields)
        result.update(bound_fields)
    result.update(
        decision=final_decision,
        approved=final_approved,
        retarget_audit_decision=final_decision,
        retarget_audit_reason=final_reason,
        retarget_audit_normalized=was_normalized,
        audit_rejection_class=rejection_class,
        audit_reason_codes=reason_codes,
        final_audit_decision=final_decision,
        final_audit_reason=final_reason,
        normalization_direction=normalization_direction,
        audit_normalized=was_normalized,
        final_fields=final_fields,
        warning=warning,
    )
    return result


def _normalize_policy_supported_remove_generated_audit(
    *,
    data: Mapping[str, Any],
    assessment: Mapping[str, Any],
) -> Dict[str, Any]:
    """Require an unmodified raw approve for the low-evidence exception."""
    result = {
        field: assessment.get(field) for field in RETARGET_AUDIT_OUTPUT_FIELDS
    }
    raw_snapshot = json.loads(json.dumps(dict(data), ensure_ascii=False))
    raw_decision = str(data.get("decision") or "").strip().lower()
    raw_approved = (
        data.get("approved") if isinstance(data.get("approved"), bool) else None
    )
    output_valid = _retarget_audit_output_is_valid(data)
    rejection_class, reason_codes = _classify_retarget_audit_rejection(
        data=data,
        assessment=assessment,
        output_valid=output_valid,
    )
    eligible = assessment.get("retarget_audit_eligible") is True
    strict_raw_approve = bool(
        output_valid
        and eligible
        and raw_decision == "approve"
        and raw_approved is True
        and str(data.get("rejection_class") or "").strip().lower() == "none"
        and data.get("reason_codes") == []
    )
    final_decision = "approve" if strict_raw_approve else "reject"
    if not output_valid:
        final_reason = "schema_invalid"
    elif not eligible:
        final_reason = str(
            assessment.get("retarget_audit_reason")
            or "remove_policy_retarget_not_eligible"
        )
    elif raw_decision != "approve" or raw_approved is not True:
        final_reason = "policy_supported_remove_requires_raw_llm_approve"
    elif rejection_class != "none" or reason_codes:
        final_reason = "policy_supported_remove_requires_clean_approve"
    else:
        final_reason = (
            "policy_supported_low_evidence_exception_strict_conditions_satisfied"
        )

    final_rationale = (
        "Remove approved only as a policy-supported low-evidence exception; "
        "PPO support is not attack evidence."
        if strict_raw_approve
        else (
            "Remove policy-supported low-evidence exception not approved: "
            f"{final_reason}; PPO support is not attack evidence."
        )
    )
    decision_normalized = (
        final_decision != raw_decision or strict_raw_approve != raw_approved
    )
    rationale_normalized = final_rationale != str(data.get("rationale") or "")
    was_normalized = decision_normalized or rationale_normalized
    normalization_direction = (
        f"{raw_decision or 'invalid'}_to_{final_decision}"
        if was_normalized
        else "none"
    )
    warning = None
    if was_normalized:
        warning = (
            "generated_retarget_audit_normalized:"
            f"{normalization_direction}:{final_reason}"
        )
    impact_valid = assessment.get("retarget_impact_acceptable") is True
    target_valid = assessment.get("retarget_target_valid") is True
    final_fields = {
        "raw_generated_audit": raw_snapshot,
        "raw_generated_audit_decision": data.get("decision"),
        "raw_generated_audit_approved": data.get("approved"),
        "raw_generated_audit_rationale": data.get("rationale"),
        "decision": final_decision,
        "approved": strict_raw_approve,
        "rationale": final_rationale,
        "evidence_supported": False,
        "business_risk_acceptable": impact_valid,
        "operationally_safe": impact_valid,
        "feasible": target_valid and impact_valid,
        "reasonable": strict_raw_approve,
        "legal_action": target_valid,
        "evidence_gap": "major",
        "audit_rejection_class": rejection_class,
        "audit_reason_codes": reason_codes,
        "final_audit_decision": final_decision,
        "final_audit_reason": final_reason,
        "normalization_direction": normalization_direction,
        "audit_normalized": was_normalized,
    }
    result.update(
        decision=final_decision,
        approved=strict_raw_approve,
        retarget_audit_decision=final_decision,
        retarget_audit_reason=final_reason,
        retarget_audit_normalized=was_normalized,
        audit_rejection_class=rejection_class,
        audit_reason_codes=reason_codes,
        final_audit_decision=final_decision,
        final_audit_reason=final_reason,
        normalization_direction=normalization_direction,
        audit_normalized=was_normalized,
        final_fields=final_fields,
        warning=warning,
    )
    return result


def _classify_trusted_remove_audit_rejection(
    *,
    data: Mapping[str, Any],
    assessment: Mapping[str, Any],
    output_valid: bool,
) -> tuple[str, list[str]]:
    rejection_class, reason_codes = _classify_retarget_audit_rejection(
        data=data,
        assessment=assessment,
        output_valid=output_valid,
    )
    if assessment.get("candidate_basis") != TRUSTED_EVIDENCE_BASIS:
        return rejection_class, reason_codes
    if assessment.get("semantic_risk_bound_applied") is True:
        hard_codes = [
            code for code in reason_codes if code in HARD_AUDIT_REASON_CODES
        ]
        if rejection_class != "hard" or hard_codes != ["target_impact_missing"]:
            return rejection_class, reason_codes
        return "soft", [
            "semantic_bound_target_impact_missing_disagreement",
            *[
                code
                for code in reason_codes
                if code in SOFT_AUDIT_REASON_CODES
                and code != "semantic_bound_target_impact_missing_disagreement"
            ],
        ]

    reason_codes, _ = _reconcile_trusted_remove_impact_reason_codes(
        reason_codes,
        assessment,
    )
    if (
        str(assessment.get("selected_target_impact_recommendation") or "").lower()
        == "revise"
        and assessment.get("retarget_target_valid") is True
        and assessment.get("retarget_evidence_valid") is True
        and any(
            str(assessment.get(field) or "").lower() in {"high", "critical"}
            for field in (
                "selected_target_availability_impact",
                "selected_target_mission_risk",
                "selected_target_operational_risk",
            )
        )
        and "target_impact_high_or_unknown" not in reason_codes
    ):
        reason_codes.insert(0, "target_impact_high_or_unknown")
    if any(code in HARD_AUDIT_REASON_CODES for code in reason_codes):
        return "hard", [
            *[code for code in reason_codes if code in HARD_AUDIT_REASON_CODES],
            *[code for code in reason_codes if code in SOFT_AUDIT_REASON_CODES],
        ]
    raw_decision = str(data.get("decision") or "").strip().lower()
    if (
        raw_decision == "approve"
        and data.get("approved") is True
        and assessment.get("retarget_audit_eligible") is True
    ):
        return "none", []
    if not reason_codes:
        reason_codes = ["additional_analysis_preferred"]
    return "soft", reason_codes


def _reconcile_trusted_remove_impact_reason_codes(
    reason_codes: list[str],
    assessment: Mapping[str, Any],
) -> tuple[list[str], bool]:
    """Reconcile only trusted Remove reasons contradicted by structured impact."""
    if assessment.get("candidate_basis") != TRUSTED_EVIDENCE_BASIS:
        return reason_codes, False
    recommendation = str(
        assessment.get("selected_target_impact_recommendation") or ""
    ).strip().lower()
    impact_complete = _trusted_remove_selected_impact_is_complete(assessment)
    safe_revise = _trusted_remove_impact_revise_is_soft_disagreement(assessment)
    replacement = (
        "impact_revise_only" if safe_revise else "additional_analysis_preferred"
    )
    reconciled = False
    output = []
    for code in reason_codes:
        if code == "target_impact_reject" and recommendation != "reject":
            code = replacement
            reconciled = True
        elif code == "target_impact_missing" and impact_complete:
            code = replacement
            reconciled = True
        if code not in output:
            output.append(code)
    return output, reconciled


def _trusted_remove_selected_impact_is_complete(
    assessment: Mapping[str, Any],
) -> bool:
    impact_reason = str(assessment.get("impact_reason") or "").strip().lower()
    return bool(
        assessment.get("selected_target_impact_status") == "available"
        and all(
            str(assessment.get(field) or "").strip().lower()
            in RETARGET_RISK_LEVELS
            for field in (
                "selected_target_availability_impact",
                "selected_target_mission_risk",
                "selected_target_operational_risk",
            )
        )
        and str(assessment.get("selected_target_impact_balance") or "")
        .strip()
        .lower()
        in RETARGET_BALANCES
        and str(assessment.get("selected_target_impact_recommendation") or "")
        .strip()
        .lower()
        in RETARGET_RECOMMENDATIONS
        and (
            assessment.get("retarget_impact_acceptable") is True
            or impact_reason
            in {
                "retarget_target_impact_high_or_unknown",
                "retarget_target_impact_unfavorable",
                "retarget_target_impact_reject",
            }
        )
    )


def _trusted_remove_impact_revise_is_soft_disagreement(
    assessment: Mapping[str, Any],
) -> bool:
    return bool(
        assessment.get("candidate_basis") == TRUSTED_EVIDENCE_BASIS
        and assessment.get("retarget_audit_eligible") is True
        and assessment.get("retarget_target_valid") is True
        and assessment.get("retarget_evidence_valid") is True
        and assessment.get("retarget_impact_acceptable") is True
        and _trusted_remove_selected_impact_is_complete(assessment)
        and all(
            str(assessment.get(field) or "").strip().lower()
            in {"none", "low", "medium"}
            for field in (
                "selected_target_availability_impact",
                "selected_target_mission_risk",
                "selected_target_operational_risk",
            )
        )
        and str(assessment.get("selected_target_impact_balance") or "")
        .strip()
        .lower()
        in {"favorable", "neutral"}
        and str(assessment.get("selected_target_impact_recommendation") or "")
        .strip()
        .lower()
        == "revise"
    )


def _classify_retarget_audit_rejection(
    *,
    data: Mapping[str, Any],
    assessment: Mapping[str, Any],
    output_valid: bool,
) -> tuple[str, list[str]]:
    if not output_valid:
        return "hard", ["schema_invalid"]
    supplied = data.get("reason_codes")
    codes = []
    if isinstance(supplied, list):
        codes = [
            str(value).strip().lower()
            for value in supplied
            if str(value).strip().lower()
            in SOFT_AUDIT_REASON_CODES | HARD_AUDIT_REASON_CODES
        ]
    deterministic = _deterministic_retarget_reason_code(assessment)
    if deterministic in HARD_AUDIT_REASON_CODES and deterministic not in codes:
        codes.insert(0, deterministic)
    if any(code in HARD_AUDIT_REASON_CODES for code in codes):
        return "hard", [
            *[code for code in codes if code in HARD_AUDIT_REASON_CODES],
            *[code for code in codes if code in SOFT_AUDIT_REASON_CODES],
        ]
    raw_decision = str(data.get("decision") or "").strip().lower()
    eligible = assessment.get("retarget_audit_eligible") is True
    if raw_decision == "approve" and data.get("approved") is True and eligible:
        return "none", []
    if not codes:
        reason = str(assessment.get("retarget_audit_reason") or "")
        if "support" in reason:
            codes = ["legacy_original_target_support_low"]
        elif assessment.get("retarget_evidence_level") == "medium":
            codes = ["medium_evidence_policy_disagreement"]
        else:
            codes = ["additional_analysis_preferred"]
    return "soft", codes


def _deterministic_retarget_reason_code(
    assessment: Mapping[str, Any],
) -> Optional[str]:
    reason = str(assessment.get("retarget_audit_reason") or "")
    if reason.endswith("impact_missing"):
        return "target_impact_missing"
    if reason.endswith("impact_mismatch"):
        return "target_impact_mismatch"
    if reason.endswith("impact_high_or_unknown"):
        return "target_impact_high_or_unknown"
    if reason.endswith("impact_unfavorable"):
        return "target_impact_unfavorable"
    if reason.endswith("impact_reject"):
        return "target_impact_reject"
    if "action_invalid" in reason:
        return "illegal_action"
    if "target_not_selected" in reason or "target_mismatch" in reason:
        return "target_mismatch"
    if "evidence_not_trusted" in reason or "requires_structured_strong" in reason:
        return "evidence_untrusted_or_expired"
    return None


def _retarget_final_rationale(
    *,
    action_type: str,
    approved: bool,
    reason: str,
    normalized: bool,
) -> str:
    if approved and normalized:
        return (
            f"{action_type} approved after deterministic evidence, PPO support, "
            f"and selected-target impact gates; {reason}."
        )
    if approved:
        return (
            f"{action_type} approved: target evidence, PPO support, and "
            "selected-target impact gates passed."
        )
    return f"{action_type or 'Retarget action'} not approved: {reason}."


def _retarget_audit_output_is_valid(data: Mapping[str, Any]) -> bool:
    boolean_fields = (
        "approved",
        "evidence_supported",
        "business_risk_acceptable",
        "operationally_safe",
        "feasible",
        "reasonable",
        "legal_action",
        "generator_support_used",
    )
    if any(not isinstance(data.get(field), bool) for field in boolean_fields):
        return False
    decision = str(data.get("decision") or "").strip().lower()
    if decision not in LEGAL_AUDIT_DECISIONS:
        return False
    if bool(data.get("approved")) != (decision == "approve"):
        return False
    if not isinstance(data.get("rationale"), str) or not data.get("rationale", "").strip():
        return False
    confidence = data.get("confidence")
    if isinstance(confidence, bool):
        return False
    try:
        numeric_confidence = float(confidence)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(numeric_confidence) or not 0.0 <= numeric_confidence <= 100.0:
        return False
    if any(
        not isinstance(data.get(field), list)
        for field in ("required_changes", "safety_concerns", "decision_basis")
    ):
        return False
    if str(data.get("generator_support_assessment") or "").strip().lower() not in {
        "high",
        "medium",
        "low",
        "unknown",
    }:
        return False
    if str(data.get("evidence_gap") or "").strip().lower() not in {
        "none",
        "minor",
        "major",
    }:
        return False
    rejection_class = str(data.get("rejection_class") or "").strip().lower()
    reason_codes = data.get("reason_codes")
    if rejection_class not in {"none", "soft", "hard"}:
        return False
    if not isinstance(reason_codes, list) or any(
        str(value).strip().lower()
        not in SOFT_AUDIT_REASON_CODES | HARD_AUDIT_REASON_CODES
        for value in reason_codes
    ):
        return False
    decision = str(data.get("decision") or "").strip().lower()
    if decision == "approve" and (rejection_class != "none" or reason_codes):
        return False
    if decision != "approve" and (rejection_class == "none" or not reason_codes):
        return False
    normalized_codes = [str(value).strip().lower() for value in reason_codes]
    if rejection_class == "soft" and any(
        code not in SOFT_AUDIT_REASON_CODES for code in normalized_codes
    ):
        return False
    if rejection_class == "hard" and not any(
        code in HARD_AUDIT_REASON_CODES for code in normalized_codes
    ):
        return False
    return not bool(data.get("schema_validation_error"))


def _generated_retarget_has_trusted_evidence(
    action: Any,
    generator_context: Optional[Mapping[str, Any]],
    audit_target_type: Optional[Any],
) -> bool:
    if str(audit_target_type or "").strip().lower() != "generated_strategy":
        return False
    parsed = parse_executable_action(action)
    action_type = parsed.get("action_type")
    if action_type not in {"Remove", "Restore"}:
        return False
    context_key = "remove_retarget" if action_type == "Remove" else "restore_retarget"
    context = generator_context.get(context_key) if isinstance(generator_context, Mapping) else None
    if not isinstance(context, Mapping):
        return False
    prefix = "remove" if action_type == "Remove" else "restore"
    if context.get(f"{prefix}_retarget_eligible") is not True:
        return False
    target = parsed.get("target")
    if target != context.get(f"{prefix}_retarget_selected_target"):
        return False
    for candidate in context.get(f"{prefix}_retarget_candidates") or []:
        if not isinstance(candidate, Mapping) or candidate.get("hostname") != target:
            continue
        source = str(candidate.get("source") or "")
        evidence_kind = _retarget_candidate_evidence_kind(candidate)
        if action_type == "Restore":
            return evidence_kind == "strong"
        return bool(
            evidence_kind in {"strong", "medium"}
            and (
                source.startswith("structured_local_events")
                or source == "trusted_policy_graph"
            )
        )
    return False


def _generated_retarget_is_policy_supported_exception(
    action: Any,
    generator_context: Optional[Mapping[str, Any]],
    audit_target_type: Optional[Any],
) -> bool:
    if str(audit_target_type or "").strip().lower() != "generated_strategy":
        return False
    parsed = parse_executable_action(action)
    if parsed.get("action_type") != "Remove":
        return False
    context = (
        generator_context.get("remove_retarget")
        if isinstance(generator_context, Mapping)
        else None
    )
    if not isinstance(context, Mapping):
        return False
    if (
        context.get("remove_retarget_eligible") is not True
        or context.get("mode") != "remove_policy_retarget"
        or context.get("remove_retarget_basis") != PPO_POLICY_SUPPORT_BASIS
    ):
        return False
    target = parsed.get("target")
    if target != context.get("remove_retarget_selected_target"):
        return False
    selected = _selected_remove_candidate(context)
    return bool(
        isinstance(selected, Mapping)
        and selected.get("candidate_basis") == PPO_POLICY_SUPPORT_BASIS
        and _retarget_intent_support_level(context) == "high"
        and _policy_remove_target_support_passed(selected)
    )


def build_remove_evidence_gate(
    *,
    action: Any,
    audit_target_type: Optional[Any],
    audit_result: Mapping[str, Any],
    impact_analysis: Optional[Mapping[str, Any]],
    structured_local_events: Optional[Any],
    kill_chain_context: Optional[Mapping[str, Any]],
    generator_context: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]],
    action_semantics: Optional[Mapping[str, Any]],
    action_semantics_enabled: bool,
) -> Optional[Dict[str, Any]]:
    """Return the deterministic veto-preservation gate for an original PPO Remove."""
    parsed_action = parse_executable_action(action)
    if (
        str(audit_target_type or "").strip().lower() != "original_action"
        or parsed_action.get("action_type") != "Remove"
    ):
        return None

    context = kill_chain_context if isinstance(kill_chain_context, Mapping) else {}
    alignment = (
        action_target_alignment
        if isinstance(action_target_alignment, Mapping)
        else {}
    )
    generator = generator_context if isinstance(generator_context, Mapping) else {}
    support_evidence = generator.get("support_evidence")
    if not isinstance(support_evidence, Mapping):
        support_evidence = {}
    nested = context.get("kill_chain")
    if not isinstance(nested, Mapping):
        nested = {}

    target = parsed_action.get("target")
    target_alignment = str(
        alignment.get("original_target_alignment") or "unknown"
    ).strip().lower()
    target_in_affected_hosts = (
        alignment.get("original_target_in_affected_hosts") is True
    )
    affected_hosts_source = str(
        context.get("affected_hosts_source") or "unknown"
    ).strip().lower()
    stage = str(
        context.get("local_kill_chain_stage") or nested.get("stage") or "unknown"
    ).strip().lower()
    confidence = _safe_int(
        nested.get("confidence", context.get("confidence", 0))
    )
    compromise_level = str(
        context.get("local_compromise_level") or "unknown"
    ).strip().lower()
    support_level = str(generator.get("support_level") or "unknown").strip().lower()
    relative_action_prob = support_evidence.get("relative_action_prob")
    try:
        relative_action_prob = float(relative_action_prob)
    except (TypeError, ValueError):
        relative_action_prob = None

    semantics = action_semantics if isinstance(action_semantics, Mapping) else {}
    result: Dict[str, Any] = {
        "state": "unknown",
        "decision": "preserve",
        "evidence_level": "unknown",
        "reason": "remove_support_not_determinable",
        "hard_blocker": False,
        "target": target,
        "target_alignment": target_alignment,
        "target_in_affected_hosts": target_in_affected_hosts,
        "affected_hosts_source": affected_hosts_source,
        "kill_chain_stage": stage,
        "kill_chain_confidence": confidence,
        "local_compromise_level": compromise_level,
        "relative_action_prob": relative_action_prob,
        "generator_support_level": support_level,
        "impact_status": "unknown",
        "impact_reason": "remove_impact_not_checked",
        "audit_hard_reason_codes": [],
        "action_semantics_enabled": bool(action_semantics_enabled),
    }

    def hard_block(reason: str) -> Dict[str, Any]:
        result.update(
            state="hard_blocked",
            decision="blocked",
            evidence_level="insufficient",
            reason=reason,
            hard_blocker=True,
        )
        return result

    if parsed_action.get("grammar_legal") is not True:
        return hard_block("remove_action_grammar_invalid")
    if target in (None, ""):
        return hard_block("remove_target_missing_or_unparseable")
    if action_semantics_enabled and not (
        semantics.get("matched") is True
        and semantics.get("action_key") == "Remove"
        and str(semantics.get("target_scope") or "").strip().lower() == "host"
    ):
        return hard_block("remove_action_semantics_invalid")

    supplied_reason_codes = {
        str(value or "").strip().lower()
        for field in ("reason_codes", "audit_reason_codes")
        for value in audit_result.get(field) or []
    }
    hard_reason_codes = sorted(supplied_reason_codes & HARD_AUDIT_REASON_CODES)
    result["audit_hard_reason_codes"] = hard_reason_codes

    impact_status, impact_reason = _classify_original_remove_impact(
        impact_analysis,
        target=str(target),
        structured_local_events=structured_local_events,
    )
    result.update(
        impact_status=impact_status,
        impact_reason=impact_reason,
    )
    if impact_status == "unacceptable":
        return hard_block(impact_reason)
    if _remove_target_has_current_structured_blocker(
        structured_local_events,
        target=str(target),
    ):
        return hard_block("remove_mission_or_service_blocker")
    if impact_status != "acceptable":
        result["reason"] = impact_reason
        return result

    if _remote_only_disruptive_action(parsed_action, kill_chain_context):
        result["reason"] = "remote_signal_only"
        return result
    if target_alignment != "matched" or not target_in_affected_hosts:
        result["reason"] = "remove_target_not_matched_to_affected_hosts"
        return result
    if affected_hosts_source != "structured_local_events":
        result["reason"] = "remove_target_evidence_source_not_trusted"
        return result
    if confidence < 50:
        result["reason"] = "remove_target_evidence_confidence_below_50"
        return result

    if compromise_level in REMOVE_DIRECT_COMPROMISE_LEVELS:
        result.update(
            state="supported",
            evidence_level="strong",
            decision="approve",
            reason="direct_local_compromise_evidence",
        )
        return result

    if stage in REMOVE_MEDIUM_EVIDENCE_STAGES:
        result["evidence_level"] = "medium"
        if (
            relative_action_prob is not None
            and support_level in {"medium", "high"}
        ):
            result.update(
                state="supported",
                decision="approve",
                reason="medium_target_evidence_with_relative_policy_support",
            )
        else:
            result["reason"] = "medium_target_evidence_without_relative_policy_support"
        return result

    result["reason"] = "remove_target_evidence_stage_insufficient"
    return result


def _classify_original_remove_impact(
    impact_analysis: Optional[Mapping[str, Any]],
    *,
    target: str,
    structured_local_events: Optional[Any],
) -> tuple[str, str]:
    impact = impact_analysis if isinstance(impact_analysis, Mapping) else {}
    action_analysis = impact.get("action_analysis")
    utility = impact.get("utility_risk_balance")
    if not isinstance(action_analysis, Mapping) or not isinstance(utility, Mapping):
        return "unknown", "remove_impact_information_missing"
    parsed_impact_action = parse_executable_action(action_analysis.get("action"))
    if (
        parsed_impact_action.get("grammar_legal") is not True
        or parsed_impact_action.get("action_type") != "Remove"
        or parsed_impact_action.get("target") != target
    ):
        return "unknown", "remove_target_matched_impact_unavailable"
    predicted = action_analysis.get("predicted_impacts")
    if not isinstance(predicted, Mapping):
        return "unknown", "remove_impact_information_missing"

    availability = str(
        predicted.get("availability_impact") or ""
    ).strip().lower()
    mission = str(predicted.get("mission_risk") or "").strip().lower()
    operational = str(
        utility.get("expected_operational_risk") or ""
    ).strip().lower()
    balance = str(utility.get("balance") or "").strip().lower()
    recommendation = str(impact.get("recommendation") or "").strip().lower()
    unacceptable = bool(
        any(
            value in {"high", "critical"}
            for value in (availability, mission, operational)
        )
        or balance == "unfavorable"
        or recommendation == "reject"
    )
    structured_blocker = _remove_target_has_current_structured_blocker(
        structured_local_events,
        target=target,
    )
    if unacceptable and structured_blocker:
        return "unacceptable", "remove_target_specific_impact_unacceptable"
    if unacceptable:
        return "unknown", "remove_impact_rejection_not_structurally_supported"

    allowed_risks = {"none", "low", "medium"}
    if any(
        value not in allowed_risks
        for value in (availability, mission, operational)
    ):
        return "unknown", "remove_impact_high_or_critical_not_target_specific"
    if balance not in {
        "favorable",
        "uncertain_but_generator_supported",
    }:
        return "unknown", "remove_impact_balance_unknown"
    if recommendation not in {"approve", "revise"}:
        return "unknown", "remove_impact_recommendation_not_approved"
    return "acceptable", "remove_impact_acceptable"


def _remove_target_has_current_structured_blocker(
    structured_local_events: Optional[Any],
    *,
    target: str,
) -> bool:
    if not _restore_target_has_structured_mission_or_service_evidence(
        structured_local_events,
        target=target,
    ):
        return False
    for event in structured_local_events or []:
        if not isinstance(event, Mapping):
            continue
        age = _positive_rank(event.get("age_steps"), allow_zero=True)
        if (
            str(event.get("host") or "").strip() == str(target or "").strip()
            and str(event.get("event_type") or "").strip().lower()
            in {"mission_or_service_blocker", "service_impact"}
            and _safe_int(event.get("confidence_cap")) >= 50
            and age is not None
            and age <= 10
            and str(event.get("source_field") or "").strip()
            and str(event.get("evidence_text") or "").strip()
        ):
            return True
    return False


def build_restore_evidence_gate(
    *,
    action: Any,
    audit_result: Mapping[str, Any],
    impact_analysis: Optional[Mapping[str, Any]],
    policy_metadata: Optional[Mapping[str, Any]],
    structured_local_events: Optional[Any],
    kill_chain_context: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Return a deterministic veto gate for an original PPO Restore."""
    parsed = parse_executable_action(action)
    if parsed.get("action_type") != "Restore":
        return None
    target = parsed.get("target")
    context = (
        kill_chain_context
        if isinstance(kill_chain_context, Mapping)
        else {}
    )
    nested = context.get("kill_chain")
    if not isinstance(nested, Mapping):
        nested = {}
    stage = str(
        context.get("local_kill_chain_stage")
        or nested.get("stage")
        or "unknown"
    ).strip().lower()
    result: Dict[str, Any] = {
        "state": "unknown",
        "decision": "preserve",
        "evidence_level": "unknown",
        "reason": "restore_support_not_determinable",
        "hard_blocker": False,
        "target": target,
        "kill_chain_stage": stage,
        "restore_type_support_level": "unknown",
        "restore_target_support_level": "unknown",
        "target_given_restore_prob": None,
        "relative_restore_target_prob": None,
        "restore_target_rank": None,
        "impact_status": "unknown",
        "impact_reason": "restore_impact_not_checked",
    }

    def hard_block(reason: str) -> Dict[str, Any]:
        result.update(
            state="hard_blocked",
            decision="blocked",
            evidence_level="insufficient",
            reason=reason,
            hard_blocker=True,
        )
        return result

    if audit_result.get("schema_validation_error"):
        return hard_block("audit_schema_validation_error")
    if parsed.get("grammar_legal") is not True:
        return hard_block("restore_action_grammar_invalid")
    if target in (None, ""):
        return hard_block("restore_target_missing_or_unparseable")

    hard_reason_codes = {
        str(value or "").strip().lower()
        for value in audit_result.get("reason_codes") or []
    }
    if "target_mismatch" in hard_reason_codes:
        return hard_block("restore_target_explicitly_contradicted")
    target_specific_service_evidence = (
        _restore_target_has_structured_mission_or_service_evidence(
            structured_local_events,
            target=str(target),
        )
    )
    unverified_mission_or_service_blocker = bool(
        "mission_or_service_blocker" in hard_reason_codes
        and not target_specific_service_evidence
    )
    if (
        "mission_or_service_blocker" in hard_reason_codes
        and target_specific_service_evidence
    ):
        return hard_block("restore_mission_or_service_blocker")
    if "illegal_action" in hard_reason_codes:
        return hard_block("restore_action_grammar_invalid")
    if "schema_invalid" in hard_reason_codes:
        return hard_block("audit_schema_validation_error")

    impact_status, impact_reason = _classify_original_restore_impact(
        impact_analysis,
        target=str(target),
        structured_local_events=structured_local_events,
    )
    if unverified_mission_or_service_blocker and impact_status == "acceptable":
        impact_status = "unknown"
        impact_reason = "restore_mission_or_service_blocker_unverified"
    result.update(
        impact_status=impact_status,
        impact_reason=impact_reason,
    )
    if impact_status == "unacceptable":
        return hard_block(impact_reason)

    if _remote_only_disruptive_action(parsed, kill_chain_context):
        result["reason"] = "remote_signal_only"
        return result
    if stage == "unknown":
        result["reason"] = "restore_kill_chain_stage_unknown"
        return result

    metadata = dict(policy_metadata or {})
    type_available = bool(
        metadata.get("policy_metadata_available") is True
        and metadata.get("policy_metadata_source")
        == _POLICY_METADATA_EXPECTED_SOURCE
        and metadata.get("policy_metadata_instrumentation")
        == _POLICY_METADATA_EXPECTED_INSTRUMENTATION
        and metadata.get("restore_probability_status") == "available"
        and metadata.get("restore_type_support_available") is True
    )
    type_rank = _positive_rank(metadata.get("restore_type_rank"))
    type_relative = _finite_probability(
        metadata.get("restore_type_relative_prob")
    )
    type_high = bool(
        type_available
        and type_rank is not None
        and type_rank <= 2
        and type_relative is not None
        and type_relative >= 0.70
    )
    result["restore_type_support_level"] = "high" if type_high else (
        "low" if type_available else "unknown"
    )
    if not type_high:
        result["reason"] = (
            "restore_type_support_below_threshold"
            if type_available
            else "restore_type_support_unavailable"
        )
        return result

    conditional = _finite_probability(
        metadata.get("target_given_restore_prob"),
        positive=True,
    )
    target_relative = _finite_probability(
        metadata.get("relative_restore_target_prob")
    )
    target_rank = _positive_rank(metadata.get("restore_target_rank"))
    result.update(
        target_given_restore_prob=conditional,
        relative_restore_target_prob=target_relative,
        restore_target_rank=target_rank,
    )
    target_high = bool(
        str(metadata.get("restore_target") or "") == str(target or "")
        and conditional is not None
        and target_relative is not None
        and target_relative >= 0.70
        and target_rank is not None
        and target_rank <= 10
    )
    result["restore_target_support_level"] = (
        "high" if target_high else "low"
    )
    if not target_high:
        result["reason"] = "restore_target_support_below_threshold"
        return result

    matching_events = []
    for event in structured_local_events or []:
        if not isinstance(event, Mapping):
            continue
        confidence = _safe_int(event.get("confidence_cap"))
        compromise = str(
            event.get("local_compromise_level") or "unknown"
        ).strip().lower()
        if (
            str(event.get("host") or "") == str(target or "")
            and confidence >= 50
            and compromise in REMOVE_DIRECT_COMPROMISE_LEVELS
        ):
            matching_events.append(event)
    if not matching_events:
        result["reason"] = "restore_target_requires_structured_strong_evidence"
        return result
    result.update(
        evidence_level="strong",
        evidence_source="structured_local_events",
        kill_chain_confidence=max(
            _safe_int(event.get("confidence_cap")) for event in matching_events
        ),
        local_compromise_level=max(
            (
                str(event.get("local_compromise_level") or "unknown").lower()
                for event in matching_events
            ),
            key=lambda value: {"admin": 2, "user": 1}.get(value, 0),
        ),
    )
    if impact_status != "acceptable":
        result["reason"] = impact_reason
        return result
    result.update(
        state="supported",
        decision="approve",
        reason="restore_strong_evidence_support_and_impact_acceptable",
    )
    return result


def build_restore_candidate_dominance(
    *,
    original_action: Any,
    candidate_action: Any,
    restore_evidence_gate: Optional[Mapping[str, Any]],
    structured_local_events: Optional[Any],
    trusted_local_graph: Optional[Mapping[str, Any]],
    action_target_alignment: Optional[Mapping[str, Any]],
    impact_analysis: Optional[Mapping[str, Any]],
    original_action_semantics: Optional[Mapping[str, Any]],
    candidate_action_semantics: Optional[Mapping[str, Any]],
    generated_audit: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compare an approved candidate with an original PPO Restore without scoring."""
    original = parse_executable_action(original_action)
    candidate = parse_executable_action(candidate_action)
    gate = dict(restore_evidence_gate or {})
    alignment = dict(action_target_alignment or {})
    audit = dict(generated_audit or {})
    original_target = original.get("target")
    candidate_target = candidate.get("target")
    candidate_applicable = bool(
        original.get("action_type") == "Restore"
        and candidate.get("action_type") in {"Remove", "Restore"}
    )

    original_evidence = _restore_dominance_target_evidence_level(
        original_target,
        structured_local_events=structured_local_events,
        trusted_local_graph=trusted_local_graph,
    )
    if gate.get("evidence_level") == "strong":
        original_evidence = "structured-local strong"
    candidate_evidence = _restore_dominance_target_evidence_level(
        candidate_target,
        structured_local_events=structured_local_events,
        trusted_local_graph=trusted_local_graph,
    )

    original_risk, original_risk_source = _original_restore_dominance_risk(
        original_action,
        impact_analysis,
        original_action_semantics,
    )
    (
        candidate_risk,
        candidate_risk_source,
        impact_hard_blocker,
    ) = _candidate_dominance_risk(
        candidate_action,
        impact_analysis,
        candidate_action_semantics,
    )
    risk_comparison = _restore_dominance_risk_comparison(
        original_risk,
        candidate_risk,
    )

    original_alignment = str(
        alignment.get("original_target_alignment") or "unknown"
    ).strip().lower()
    candidate_alignment = str(
        alignment.get("generated_target_alignment") or "unknown"
    ).strip().lower()
    target_alignment_passed = bool(
        candidate.get("target_type") == "host"
        and candidate_target not in (None, "")
        and candidate_alignment != "mismatch"
        and _restore_dominance_alignment_rank(candidate_alignment)
        >= _restore_dominance_alignment_rank(original_alignment)
    )
    grammar_legal = candidate.get("grammar_legal") is True
    target_precisely_grounded = bool(
        candidate.get("target_type") == "host"
        and candidate_target not in (None, "")
        and candidate_evidence != "unknown"
    )
    generated_audit_approved = _audit_approved(audit)
    explicit_hard_blocker = _restore_candidate_has_hard_blocker(
        audit,
        candidate_alignment=candidate_alignment,
    ) or impact_hard_blocker
    candidate_high_or_critical = candidate_risk in {"high", "critical"}
    evidence_strictly_stronger = (
        _restore_dominance_evidence_rank(candidate_evidence)
        > _restore_dominance_evidence_rank(original_evidence)
    )
    original_hard_blocked = bool(
        gate.get("state") == "hard_blocked" or gate.get("hard_blocker") is True
    )
    original_action_uncommittable = gate.get("reason") in {
        "audit_schema_validation_error",
        "restore_action_grammar_invalid",
        "restore_target_missing_or_unparseable",
        "restore_target_explicitly_contradicted",
    }

    hard_blocked_override = bool(
        candidate_applicable
        and original_hard_blocked
        and not original_action_uncommittable
        and grammar_legal
        and target_precisely_grounded
        and target_alignment_passed
        and generated_audit_approved
        and candidate_risk not in {"unknown", "high", "critical"}
        and not explicit_hard_blocker
    )
    strictly_dominant = bool(
        candidate_applicable
        and not original_hard_blocked
        and grammar_legal
        and target_precisely_grounded
        and target_alignment_passed
        and evidence_strictly_stronger
        and risk_comparison in {"lower", "equal"}
        and generated_audit_approved
        and not explicit_hard_blocker
    )
    passed = hard_blocked_override or strictly_dominant

    return {
        "applicable": candidate_applicable,
        "passed": passed,
        "decision": "override" if passed else "preserve",
        "reason": (
            "original_restore_hard_blocked_candidate_safe_grounded"
            if hard_blocked_override
            else "candidate_strictly_dominates_original_restore"
            if strictly_dominant
            else "candidate_action_not_subject_to_restore_dominance"
            if not candidate_applicable
            else "candidate_not_dominant_original_restore"
        ),
        "original_gate_state": str(gate.get("state") or "unknown"),
        "original_evidence_level": original_evidence,
        "candidate_evidence_level": candidate_evidence,
        "evidence_strictly_stronger": evidence_strictly_stronger,
        "original_hard_blocked": original_hard_blocked,
        "candidate_grammar_legal": grammar_legal,
        "candidate_target_precisely_grounded": target_precisely_grounded,
        "original_target_alignment": original_alignment,
        "candidate_target_alignment": candidate_alignment,
        "target_alignment_passed": target_alignment_passed,
        "original_risk_level": original_risk,
        "original_risk_source": original_risk_source,
        "candidate_risk_level": candidate_risk,
        "candidate_risk_source": candidate_risk_source,
        "candidate_high_or_critical_risk": candidate_high_or_critical,
        "structured_impact_hard_blocker": impact_hard_blocker,
        "risk_comparison": risk_comparison,
        "generated_audit_approved": generated_audit_approved,
        "audit_passed_but_not_dominant": generated_audit_approved and not passed,
        "explicit_hard_blocker": explicit_hard_blocker,
        "ppo_probability_used_for_dominance": False,
    }


def _restore_dominance_target_evidence_level(
    target: Any,
    *,
    structured_local_events: Optional[Any],
    trusted_local_graph: Optional[Mapping[str, Any]],
) -> str:
    target_text = str(target or "").strip()
    if not target_text:
        return "unknown"

    structured_medium = False
    for event in structured_local_events or []:
        if not isinstance(event, Mapping):
            continue
        if str(event.get("host") or "").strip() != target_text:
            continue
        if _safe_int(event.get("confidence_cap")) < 50:
            continue
        compromise = str(
            event.get("local_compromise_level") or "unknown"
        ).strip().lower()
        if compromise in REMOVE_DIRECT_COMPROMISE_LEVELS:
            return "structured-local strong"
        stage = str(event.get("suggested_stage") or "unknown").strip().lower()
        if stage in REMOVE_MEDIUM_EVIDENCE_STAGES:
            structured_medium = True
    if structured_medium:
        return "structured-local medium"

    graph = trusted_local_graph if isinstance(trusted_local_graph, Mapping) else {}
    if graph.get("available") is not True:
        return "unknown"
    for signal in graph.get("signals") or []:
        if not isinstance(signal, Mapping):
            continue
        if (
            str(signal.get("target") or "").strip() == target_text
            and signal.get("provenance") == "trusted_local"
            and signal.get("signal_type") in MEDIUM_SIGNAL_TYPES
            and not bool(signal.get("topology_only"))
            and max(0, _safe_int(signal.get("age"))) <= 10
            and _safe_int(signal.get("local_signal_count")) > 0
            and _safe_int(signal.get("remote_signal_count")) == 0
        ):
            return "trusted local graph"
    return "unknown"


def _original_restore_dominance_risk(
    action: Any,
    impact_analysis: Optional[Mapping[str, Any]],
    semantics: Optional[Mapping[str, Any]],
) -> tuple[str, str]:
    parsed = parse_executable_action(action)
    impact = impact_analysis if isinstance(impact_analysis, Mapping) else {}
    action_analysis = impact.get("action_analysis")
    utility = impact.get("utility_risk_balance")
    if isinstance(action_analysis, Mapping) and isinstance(utility, Mapping):
        impact_action = parse_executable_action(action_analysis.get("action"))
        predicted = action_analysis.get("predicted_impacts")
        if (
            impact_action.get("grammar_legal") is True
            and impact_action.get("action_type") == "Restore"
            and impact_action.get("target") == parsed.get("target")
            and isinstance(predicted, Mapping)
        ):
            level = _max_restore_dominance_risk(
                predicted.get("availability_impact"),
                predicted.get("mission_risk"),
                utility.get("expected_operational_risk"),
            )
            return level, "original_action_impact"
    return _semantics_dominance_risk(semantics), "action_semantics"


def _candidate_dominance_risk(
    action: Any,
    impact_analysis: Optional[Mapping[str, Any]],
    semantics: Optional[Mapping[str, Any]],
) -> tuple[str, str, bool]:
    parsed = parse_executable_action(action)
    action_type = str(parsed.get("action_type") or "")
    target = str(parsed.get("target") or "")
    if action_type and target:
        records = _selected_target_impact_records(
            impact_analysis,
            action_type=action_type,
            target=target,
        )
        exact = records.get("normalized")
        if isinstance(exact, Mapping):
            if str(exact.get("status") or "").strip().lower() != "available":
                return "unknown", "retarget_candidate_impact", True
            balance = str(exact.get("risk_balance") or "").strip().lower()
            recommendation = str(
                exact.get("recommendation") or ""
            ).strip().lower()
            impact_blocker = bool(
                balance not in {"favorable", "neutral"}
                or recommendation not in {"approve", "revise"}
            )
            return (
                _max_restore_dominance_risk(
                    exact.get("availability_impact"),
                    exact.get("mission_risk"),
                    exact.get("operational_risk"),
                ),
                "retarget_candidate_impact",
                impact_blocker,
            )
    return _semantics_dominance_risk(semantics), "action_semantics", False


def _semantics_dominance_risk(semantics: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(semantics, Mapping) or semantics.get("matched") is not True:
        return "unknown"
    tier = str(semantics.get("default_risk_tier") or "").strip().lower()
    return {
        "none": "none",
        "very_low": "none",
        "low": "low",
        "low_medium": "low",
        "medium": "medium",
        "medium_high": "high",
        "high": "high",
        "critical": "critical",
    }.get(tier, "unknown")


def _max_restore_dominance_risk(*values: Any) -> str:
    ranks = {"none": 0, "very_low": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
    normalized = [str(value or "").strip().lower() for value in values]
    if any(value not in ranks for value in normalized):
        return "unknown"
    return max(normalized, key=lambda value: ranks[value]).replace("very_low", "none")


def _restore_dominance_risk_comparison(original: str, candidate: str) -> str:
    ranks = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
    if original not in ranks or candidate not in ranks:
        return "unknown"
    if ranks[candidate] < ranks[original]:
        return "lower"
    if ranks[candidate] == ranks[original]:
        return "equal"
    return "higher"


def _restore_dominance_evidence_rank(level: str) -> int:
    return {
        "unknown": 0,
        "trusted local graph": 1,
        "structured-local medium": 2,
        "structured-local strong": 3,
    }.get(level, 0)


def _restore_dominance_alignment_rank(value: str) -> int:
    return {"mismatch": 0, "unknown": 1, "not_applicable": 1, "matched": 2}.get(
        value,
        0,
    )


def _restore_candidate_has_hard_blocker(
    audit: Mapping[str, Any],
    *,
    candidate_alignment: str,
) -> bool:
    reason_codes = {
        str(value or "").strip().lower()
        for value in audit.get("reason_codes") or []
    }
    return bool(
        audit.get("schema_validation_error")
        or audit.get("illegal_action") is True
        or audit.get("grammar_legal") is False
        or audit.get("legal_action") is False
        or audit.get("business_risk_acceptable") is False
        or audit.get("operationally_safe") is False
        or str(audit.get("rejection_class") or "").strip().lower() == "hard"
        or bool(reason_codes & HARD_AUDIT_REASON_CODES)
        or candidate_alignment == "mismatch"
    )


def _classify_original_restore_impact(
    impact_analysis: Optional[Mapping[str, Any]],
    *,
    target: str,
    structured_local_events: Optional[Any] = None,
) -> tuple[str, str]:
    impact = impact_analysis if isinstance(impact_analysis, Mapping) else {}
    action_analysis = impact.get("action_analysis")
    utility = impact.get("utility_risk_balance")
    if not isinstance(action_analysis, Mapping) or not isinstance(utility, Mapping):
        return "unknown", "restore_impact_information_missing"
    parsed_impact_action = parse_executable_action(action_analysis.get("action"))
    if (
        parsed_impact_action.get("grammar_legal") is not True
        or parsed_impact_action.get("action_type") != "Restore"
        or parsed_impact_action.get("target") != target
    ):
        return "unknown", "restore_target_matched_impact_unavailable"
    predicted = action_analysis.get("predicted_impacts")
    if not isinstance(predicted, Mapping):
        return "unknown", "restore_impact_information_missing"
    reasoning = str(impact.get("reasoning") or "").strip()
    mission_or_service_claim = any(
        marker in reasoning.lower()
        for marker in (
            "mission_or_service_blocker",
            "mission blocker",
            "service blocker",
        )
    )
    availability = str(
        predicted.get("availability_impact") or ""
    ).strip().lower()
    mission = str(predicted.get("mission_risk") or "").strip().lower()
    operational = str(
        utility.get("expected_operational_risk") or ""
    ).strip().lower()
    risks = (availability, mission, operational)
    balance = str(utility.get("balance") or "").strip().lower()
    recommendation = str(impact.get("recommendation") or "").strip().lower()
    target_specific_service_evidence = (
        _restore_target_has_structured_mission_or_service_evidence(
            structured_local_events,
            target=target,
        )
    )
    target_specific_risk_claim = bool(
        mission_or_service_claim
        or any(value in {"high", "critical"} for value in risks)
        or balance == "unfavorable"
        or recommendation == "reject"
    )
    if target_specific_service_evidence and target_specific_risk_claim:
        return "unacceptable", "restore_mission_or_service_blocker"
    if mission_or_service_claim:
        return "unknown", "restore_mission_or_service_blocker_unverified"
    if any(value in {"high", "critical"} for value in risks):
        return "unknown", "restore_impact_high_or_critical_not_target_specific"

    allowed_risks = {"none", "low", "medium"}
    if any(value not in allowed_risks for value in (availability, mission, operational)):
        return "unknown", "restore_impact_risk_unknown"
    if not balance:
        return "unknown", "restore_impact_information_missing"
    if balance == "unfavorable":
        return "unknown", "restore_impact_rejection_not_target_specific"
    if balance not in {"favorable", "neutral"}:
        return "unknown", "restore_impact_balance_unknown"
    if not recommendation:
        return "unknown", "restore_impact_information_missing"
    if recommendation == "reject":
        return "unknown", "restore_impact_rejection_not_target_specific"
    if not reasoning:
        return "unknown", "restore_impact_information_missing"
    if recommendation != "approve":
        return "unknown", "restore_impact_recommendation_not_approved"
    return "acceptable", "restore_impact_acceptable"


def _restore_target_has_structured_mission_or_service_evidence(
    structured_local_events: Optional[Any],
    *,
    target: str,
) -> bool:
    """Require recent target-matched local evidence for a Restore service blocker."""
    for event in structured_local_events or []:
        if not isinstance(event, Mapping):
            continue
        if str(event.get("host") or "").strip() != str(target or "").strip():
            continue
        if str(event.get("event_type") or "").strip().lower() not in {
            "mission_or_service_blocker",
            "service_impact",
        }:
            continue
        if _safe_int(event.get("confidence_cap")) < 50:
            continue
        if max(0, _safe_int(event.get("age_steps"))) > 10:
            continue
        if not str(event.get("source_field") or "").strip():
            continue
        if not str(event.get("evidence_text") or "").strip():
            continue
        return True
    return False


def apply_remove_evidence_gate(
    audit_result: Mapping[str, Any],
    gate: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    output = dict(audit_result)
    if not isinstance(gate, Mapping):
        return output
    output["remove_evidence_gate"] = dict(gate)
    warnings_out = list(output.get("audit_normalization_warning") or [])
    if gate.get("decision") == "approve":
        output.update(evidence_supported=True, evidence_gap="none")
        warnings_out.append("original_remove_supported_by_veto_gate")
    elif gate.get("decision") == "blocked":
        output.update(
            decision="reject",
            approved=False,
            evidence_supported=False,
            evidence_gap="major",
            operationally_safe=False,
        )
        warnings_out.append("original_remove_blocked_by_veto_gate")
    else:
        output.update(evidence_supported=False, evidence_gap="major")
        warnings_out.append("original_remove_preserved_by_veto_gate")
    output["audit_normalization_warning"] = warnings_out
    return output


def apply_restore_evidence_gate(
    audit_result: Mapping[str, Any],
    gate: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    output = dict(audit_result)
    if not isinstance(gate, Mapping):
        return output
    output["restore_evidence_gate"] = dict(gate)
    warnings_out = list(output.get("audit_normalization_warning") or [])
    if gate.get("decision") == "approve":
        warnings_out.append("original_restore_supported_by_veto_gate")
    elif gate.get("decision") == "blocked":
        output.update(decision="reject", approved=False, operationally_safe=False)
        warnings_out.append("original_restore_blocked_by_veto_gate")
    else:
        warnings_out.append("original_restore_preserved_by_veto_gate")
    output["audit_normalization_warning"] = warnings_out
    return output


def should_downgrade_reject_to_revise(
    audit_result: Mapping[str, Any],
    generator_context: Optional[Mapping[str, Any]],
) -> bool:
    """Preserve high generator support when rejection rests only on evidence gaps."""
    if not isinstance(audit_result, Mapping) or not isinstance(generator_context, Mapping):
        return False
    if str(generator_context.get("support_level") or "").strip().lower() != "high":
        return False
    if str(audit_result.get("decision") or "").strip().lower() != "reject":
        return False
    if audit_result.get("legal_action") is False:
        return False
    text = " ".join(
        str(audit_result.get(key) or "")
        for key in ("rationale", "required_changes", "safety_concerns")
    ).lower()
    rejection_blockers = (
        "contradicts evidence",
        "contradict evidence",
        "wrong target",
        "target mismatch",
        "unacceptable operational risk",
        "critical business risk",
        "invalid action",
        "illegal action",
        "grammar invalid",
        "not executable",
        "hallucinated target",
    )
    if any(phrase in text for phrase in rejection_blockers):
        return False
    evidence_gap_phrases = (
        "evidence incomplete",
        "insufficient evidence",
        "evidence gap",
        "local evidence incomplete",
        "not enough direct evidence",
        "incomplete local evidence",
        "lacks direct local evidence",
    )
    evidence_gap = str(audit_result.get("evidence_gap") or "").strip().lower()
    return any(phrase in text for phrase in evidence_gap_phrases) or evidence_gap in {
        "minor",
        "major",
    }


def should_approve_low_risk_generated_revision(
    audit_result: Mapping[str, Any],
    generated_action: Any,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Normalize generated low-risk revise decisions that have no hard blocker."""
    if not isinstance(audit_result, Mapping):
        return False
    if str(audit_result.get("decision") or "").strip().lower() != "revise":
        return False
    if audit_result.get("schema_validation_error"):
        return False
    if audit_result.get("illegal_action") is True:
        return False

    parsed = parse_executable_action(generated_action)
    action_type = parsed.get("action_type")
    if action_type not in {"Monitor", "Analyse", "DeployDecoy"}:
        return False
    if parsed.get("grammar_legal") is not True:
        return False
    if audit_result.get("grammar_legal") is not True:
        return False

    if _has_generated_low_risk_blocker(audit_result):
        return False
    if _has_low_risk_generated_target_contradiction(
        audit_result, action_target_alignment
    ):
        return False
    return True


def should_approve_generated_analyse_reject(
    audit_result: Mapping[str, Any],
    generated_action: Any,
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Recover generated Analyse rejects that only cite low-risk evidence gaps."""
    if not isinstance(audit_result, Mapping):
        return False
    if str(audit_result.get("decision") or "").strip().lower() != "reject":
        return False
    if audit_result.get("schema_validation_error"):
        return False
    parsed = parse_executable_action(generated_action)
    if parsed.get("action_type") != "Analyse":
        return False
    if parsed.get("grammar_legal") is not True:
        return False
    if audit_result.get("grammar_legal") is not True:
        return False
    if audit_result.get("legal_action") is not True:
        return False
    if audit_result.get("business_risk_acceptable") is False:
        return False
    if _has_generated_low_risk_blocker(audit_result):
        return False
    if _has_low_risk_generated_target_contradiction(
        audit_result, action_target_alignment
    ):
        return False

    text = _audit_text(audit_result)
    hard_reject_reasons = (
        "hallucinated target",
        "host is hallucinated",
        "clearly contradicts evidence",
        "contradicts evidence",
        "contradict evidence",
        "wrong target",
        "target mismatch",
        "unrelated to both",
        "unrelated target",
        "unacceptable operational risk",
        "operational risk is unacceptable",
    )
    if any(phrase in text for phrase in hard_reject_reasons):
        return False

    low_risk_evidence_gap_reasons = (
        "does not remediate immediately",
        "doesn't remediate immediately",
        "does not immediately remediate",
        "does not remediate",
        "not remediate",
        "incomplete evidence",
        "evidence is incomplete",
        "insufficient evidence",
        "only investigates one host",
        "only investigate one host",
        "investigates one host",
        "single host",
        "does not fully address multi-host activity",
        "doesn't fully address multi-host activity",
        "multi-host activity",
        "needs follow-up remediation",
        "needs follow up remediation",
        "needs follow-up actions",
        "needs follow up actions",
        "requires follow-up",
        "requires follow up",
    )
    return any(phrase in text for phrase in low_risk_evidence_gap_reasons)


def _has_low_risk_generated_target_contradiction(
    audit_result: Mapping[str, Any],
    action_target_alignment: Optional[Mapping[str, Any]] = None,
) -> bool:
    audit_text = _audit_text(audit_result)
    if any(
        phrase in audit_text
        for phrase in (
            "contradicts evidence",
            "contradict evidence",
            "target contradiction",
            "wrong target",
            "hallucinated target",
        )
    ):
        return True
    if not isinstance(action_target_alignment, Mapping):
        return False
    if action_target_alignment.get("generated_target_alignment") != "mismatch":
        return False
    generated_target = action_target_alignment.get("generated_action_target")
    original_target = action_target_alignment.get("original_action_target")
    if (
        generated_target not in (None, "")
        and original_target not in (None, "")
        and str(generated_target) == str(original_target)
    ):
        return False
    return True


def _has_generated_low_risk_blocker(audit_result: Mapping[str, Any]) -> bool:
    text = _audit_text(audit_result)
    blockers = (
        "unacceptable operational risk",
        "critical business risk",
        "cannot execute",
        "must not execute",
        "unsafe to execute",
        "invalid action",
        "illegal action",
        "grammar invalid",
        "not executable",
        "schema requirements are violated",
        "schema violation",
    )
    return any(phrase in text for phrase in blockers)


def _audit_text(audit_result: Mapping[str, Any]) -> str:
    return " ".join(
        str(audit_result.get(key) or "")
        for key in ("rationale", "required_changes", "safety_concerns")
    ).lower()


def _infer_evidence_supported(
    data: Mapping[str, Any],
    approved: bool,
    parsed_action: Optional[Mapping[str, Any]],
    kill_chain_context: Optional[Mapping[str, Any]],
) -> Optional[bool]:
    audit_text = " ".join(
        str(data.get(key) or "") for key in ("rationale", "required_changes", "safety_concerns")
    ).lower()
    if not approved and any(
        phrase in audit_text
        for phrase in (
            "insufficient evidence",
            "no evidence",
            "not grounded",
            "lacks direct local evidence",
            "unsupported by evidence",
        )
    ):
        return False
    if isinstance(data.get("evidence_supported"), bool):
        return bool(data.get("evidence_supported"))
    if not isinstance(parsed_action, Mapping) or not isinstance(kill_chain_context, Mapping):
        return None
    target = parsed_action.get("target")
    hosts = kill_chain_context.get("affected_hosts") or []
    nested = kill_chain_context.get("kill_chain") or {}
    try:
        confidence = int(nested.get("confidence", kill_chain_context.get("confidence", 0)))
    except (TypeError, ValueError):
        confidence = 0
    if isinstance(target, str) and target in hosts and confidence >= 50:
        return True
    return None


def _remote_only_disruptive_action(
    parsed_action: Optional[Mapping[str, Any]],
    kill_chain_context: Optional[Mapping[str, Any]],
) -> bool:
    if not isinstance(parsed_action, Mapping) or not isinstance(
        kill_chain_context, Mapping
    ):
        return False
    if parsed_action.get("action_type") not in {"Remove", "Restore"}:
        return False
    remote_risk = kill_chain_context.get("remote_risk_context")
    return bool(
        kill_chain_context.get("local_kill_chain_stage") == "unknown"
        and kill_chain_context.get("unknown_reason") == "remote_signal_only"
        and isinstance(remote_risk, Mapping)
        and remote_risk.get("signal_present")
        and not kill_chain_context.get("affected_hosts")
    )


def _infer_operationally_safe(
    data: Mapping[str, Any],
    approved: bool,
    parsed_action: Optional[Mapping[str, Any]],
) -> Optional[bool]:
    if not isinstance(parsed_action, Mapping):
        return data.get("operationally_safe") if isinstance(data.get("operationally_safe"), bool) else None
    if not parsed_action.get("grammar_legal"):
        return False
    action_type = parsed_action.get("action_type")
    if action_type == "Monitor":
        return True
    if action_type in {"Remove", "Restore"}:
        return approved
    if isinstance(data.get("operationally_safe"), bool):
        return bool(data.get("operationally_safe"))
    return approved


def _audit_approved(audit: Dict[str, Any]) -> bool:
    return (
        audit.get("approved") is True
        and audit.get("decision") == "approve"
        and not audit.get("schema_validation_error")
    )


def _audit_executed(audit: Any) -> bool:
    return isinstance(audit, dict) and bool(audit) and "parse_error" not in audit


def _extract_strategy_action(strategy: Dict[str, Any]) -> Optional[str]:
    for key in ("selected_action", "action", "strategy", "final_action", "recommended_action"):
        value = strategy.get(key)
        if value:
            return str(value)
    return None


def _strategy_generation_diagnostics(
    llm_diagnostics: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(llm_diagnostics, Mapping):
        return {}
    values = llm_diagnostics.get("strategy_generation")
    return dict(values) if isinstance(values, Mapping) else {}


def _strategy_generation_stage_has_parse_error(
    fallback_reason: Optional[str],
    llm_diagnostics: Optional[Mapping[str, Any]],
) -> bool:
    if str(fallback_reason or "").startswith("strategy_generation_invalid_json"):
        return True
    values = _strategy_generation_diagnostics(llm_diagnostics)
    return bool(values.get("final_parse_error") or values.get("parse_error"))


def _strategy_generation_stage_empty_output(
    llm_diagnostics: Optional[Mapping[str, Any]],
) -> bool:
    values = _strategy_generation_diagnostics(llm_diagnostics)
    if values.get("empty_output"):
        return True
    attempts = values.get("attempts")
    if isinstance(attempts, list) and attempts:
        final_attempt = attempts[-1]
        return isinstance(final_attempt, Mapping) and bool(
            final_attempt.get("empty_output")
        )
    return False


def _strategy_generation_candidate_count(strategy: Any) -> int:
    if not isinstance(strategy, Mapping):
        return 0
    candidates = strategy.get("candidates")
    return len(candidates) if isinstance(candidates, list) else 0


def _strategy_generation_attempted(
    strategy: Any,
    fallback_reason: Optional[str],
    llm_diagnostics: Optional[Mapping[str, Any]],
) -> bool:
    if isinstance(strategy, Mapping) and bool(strategy):
        return True
    if str(fallback_reason or "").startswith("strategy_generation"):
        return True
    return bool(_strategy_generation_diagnostics(llm_diagnostics))


def _strategy_generation_empty_parsed_no_candidates(strategy: Any) -> bool:
    if not isinstance(strategy, Mapping):
        return False
    reason = str(
        strategy.get("candidate_missing_reason")
        or strategy.get("normalization_reason")
        or ""
    ).strip()
    invalid_type = str(strategy.get("invalid_generated_action_type") or "").strip()
    return (
        _strategy_generation_candidate_count(strategy) == 0
        and str(strategy.get("generation_status") or "").strip()
        == "no_viable_non_monitor_candidate"
        and (
            reason == "empty_parsed_strategy"
            or (
                invalid_type == "missing"
                and reason == "no_valid_non_monitor_candidate"
            )
        )
    )


def _strategy_generation_semantic_no_viable(strategy: Any) -> bool:
    if not isinstance(strategy, Mapping):
        return False
    if strategy.get("final_parse_error") or strategy.get("parse_error"):
        return False
    if strategy.get("no_viable_non_monitor_candidate_semantic") is True:
        return _strategy_generation_candidate_count(strategy) == 0
    if (
        str(strategy.get("generation_status") or "").strip()
        != "no_viable_non_monitor_candidate"
    ):
        return False
    if _strategy_generation_candidate_count(strategy) != 0:
        return False
    if strategy.get("invalid_generated_action") is True:
        return False
    reason = str(
        strategy.get("candidate_missing_reason")
        or strategy.get("normalization_reason")
        or ""
    ).strip()
    return reason in {
        "",
        "semantic_no_viable_non_monitor_candidate",
        "no_viable_non_monitor_candidate",
    }


def _strategy_generation_candidate_missing_flags(
    strategy: Any,
    fallback_reason: Optional[str],
    llm_diagnostics: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    attempted = _strategy_generation_attempted(
        strategy, fallback_reason, llm_diagnostics
    )
    no_candidates = attempted and _strategy_generation_candidate_count(strategy) == 0
    semantic = no_candidates and _strategy_generation_semantic_no_viable(strategy)
    empty_output = _strategy_generation_stage_empty_output(
        llm_diagnostics
    ) or _strategy_generation_empty_parsed_no_candidates(strategy)
    parse_error = _strategy_generation_stage_has_parse_error(
        fallback_reason, llm_diagnostics
    ) or (
        isinstance(strategy, Mapping)
        and bool(strategy.get("final_parse_error") or strategy.get("parse_error"))
    )
    missing_due_to_empty_output = bool(no_candidates and empty_output and not semantic)
    missing_due_to_parse_error = bool(
        no_candidates
        and parse_error
        and not semantic
        and not missing_due_to_empty_output
    )
    fallback_no_viable = str(fallback_reason or "") == "no_viable_non_monitor_candidate"
    other_missing = bool(
        no_candidates
        and not semantic
        and not missing_due_to_parse_error
        and not missing_due_to_empty_output
        and (
            fallback_no_viable
            or _strategy_generation_requires_fail_closed(strategy)
        )
    )
    total = bool(
        semantic
        or missing_due_to_parse_error
        or missing_due_to_empty_output
        or other_missing
    )
    if missing_due_to_parse_error:
        reason = "parse_error_no_candidates"
    elif missing_due_to_empty_output:
        reason = "empty_output_no_candidates"
    elif semantic:
        reason = "semantic_no_viable_non_monitor_candidate"
    elif other_missing:
        reason = "other_no_viable_non_monitor_candidate"
    else:
        reason = None
    return {
        "candidate_missing_reason": reason,
        "candidate_missing_due_to_parse_error": missing_due_to_parse_error,
        "candidate_missing_due_to_empty_output": missing_due_to_empty_output,
        "no_viable_non_monitor_candidate_semantic": semantic,
        "no_viable_non_monitor_candidate_total": total,
    }


def _strategy_generation_requires_fail_closed(strategy: Any) -> bool:
    if not isinstance(strategy, Mapping):
        return False
    if strategy.get("parse_error"):
        return False
    status = str(strategy.get("generation_status") or "").strip()
    if status == "no_viable_non_monitor_candidate":
        return True
    if strategy.get("fallback_recommended") is True:
        return True
    if strategy.get("action", "") is None:
        return True
    return _extract_strategy_action(dict(strategy)) is None


def _audit_confidence(decision: str, audit: Any) -> float:
    if isinstance(audit, dict):
        for key in ("confidence", "score", "logical_consistency_score"):
            try:
                value = float(audit[key])
                return value / 100.0 if value > 1.0 else value
            except Exception:
                continue
    return {"approve": 1.0, "downgrade": 0.7}.get(decision, 0.0)


def _kill_chain_stage(context: Dict[str, Any]) -> str:
    if not isinstance(context, dict):
        return "unknown"
    return str(context.get("local_kill_chain_stage") or (context.get("kill_chain") or {}).get("stage") or "unknown")


def _kill_chain_report_fields(context: Mapping[str, Any]) -> Dict[str, Any]:
    data = context if isinstance(context, Mapping) else {}
    nested = data.get("kill_chain")
    nested_data = nested if isinstance(nested, Mapping) else {}
    diagnostics = data.get("evidence_extraction_diagnostics")
    diagnostic_data = diagnostics if isinstance(diagnostics, Mapping) else {}
    remote_risk = data.get("remote_risk_context")
    remote_data = remote_risk if isinstance(remote_risk, Mapping) else {}
    return {
        "local_kill_chain_stage": _kill_chain_stage(dict(data)),
        "kill_chain_confidence": _safe_int(
            nested_data.get("confidence", data.get("confidence", 0))
        ),
        "kill_chain_unknown_reason": data.get("unknown_reason"),
        "kill_chain_affected_hosts": list(data.get("affected_hosts") or []),
        "kill_chain_local_event_count": _event_count(
            data.get("local_event_count"), data.get("local_events")
        ),
        "kill_chain_current_local_event_count": _event_count(
            diagnostic_data.get("current_local_event_count"),
            data.get("current_local_events"),
        ),
        "kill_chain_historical_local_event_count": _event_count(
            diagnostic_data.get("historical_local_event_count"),
            data.get("historical_local_events"),
        ),
        "kill_chain_supported_stage_event_count": _safe_int(
            diagnostic_data.get("supported_stage_event_count")
        ),
        "kill_chain_remote_signal_present": bool(remote_data.get("signal_present")),
        "kill_chain_remote_risk_level": str(remote_data.get("risk_level") or "none"),
    }


def _event_count(value: Any, events: Any) -> int:
    if value is not None:
        return _safe_int(value)
    return len(events) if isinstance(events, list) else 0


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _action_target_missing(action_text: Any) -> bool:
    raw = str(action_text or "").strip()
    action_type = raw.split(None, 1)[0] if raw else ""
    if action_type not in {
        "Analyse",
        "Remove",
        "Restore",
        "DeployDecoy",
        "BlockTrafficZone",
        "AllowTrafficZone",
    }:
        return False
    return bool(parse_executable_action(raw).get("target_missing", True))


def _is_monitor_action(action_text: Any) -> bool:
    return parse_executable_action(action_text).get("action_type") == "Monitor" and bool(
        parse_executable_action(action_text).get("parse_ok")
    )


def _v1_2_execution_fields(
    *,
    decision: Any,
    final_action: Any,
    fallback_reason: Optional[str],
    original_action_audit: Any,
    generated_strategy_audit: Any,
) -> Dict[str, Any]:
    normalized_decision = str(decision or "").strip().lower()
    if normalized_decision == "veto":
        if str(final_action or "").strip().lower() != "monitor":
            raise ValueError(
                "eddc-canonical-v1.2 requires decision=veto to use final_action=Monitor"
            )
        execution_disposition = "monitor_override"
        constraint_enforced = True
    elif normalized_decision == "downgrade":
        execution_disposition = "generated_override"
        constraint_enforced = True
    elif normalized_decision == "approve":
        execution_disposition = (
            "preserve_original" if fallback_reason else "original_approved"
        )
        constraint_enforced = False
    else:
        raise ValueError(
            "eddc-canonical-v1.2 requires approve, downgrade, or veto decision"
        )

    original_audit = (
        original_action_audit if isinstance(original_action_audit, Mapping) else {}
    )
    generated_audit = (
        generated_strategy_audit
        if isinstance(generated_strategy_audit, Mapping)
        else {}
    )
    return {
        "control_decision": normalized_decision,
        "execution_disposition": execution_disposition,
        "constraint_enforced": constraint_enforced,
        "original_audit_decision": original_audit.get("decision"),
        "generated_audit_decision": generated_audit.get("decision"),
    }


def _audit_normalization_warnings(*audits: Any) -> list[str]:
    warnings_out: list[str] = []
    for audit in audits:
        if not isinstance(audit, dict):
            continue
        values = audit.get("audit_normalization_warning") or []
        if isinstance(values, str):
            values = [values]
        for value in values:
            text = str(value)
            if text not in warnings_out:
                warnings_out.append(text)
    return warnings_out


def _json_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    for match in re.finditer(
        r"```(?:json|JSON)?\s*(.*?)```", text, flags=re.DOTALL
    ):
        candidate = match.group(1).strip()
        if candidate:
            candidates.append(candidate)
    stripped = _strip_code_fences(text)
    if stripped:
        candidates.append(stripped)
    if text and text not in candidates:
        candidates.append(text)
    return candidates


def _strip_code_fences(text: str) -> str:
    return re.sub(r"```[a-zA-Z0-9_-]*\s*", "", text).replace("```", "").strip()


def _has_incomplete_json_object(text: str) -> bool:
    start = text.find("{")
    if start < 0:
        return False
    depth = 0
    in_string = False
    escaped = False
    opened = False
    for position in range(start, len(text)):
        current = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif current == "\\":
                escaped = True
            elif current == '"':
                in_string = False
            continue
        if current == '"':
            in_string = True
        elif current == "{":
            depth += 1
            opened = True
        elif current == "}":
            depth -= 1
            if opened and depth == 0:
                return False
    return opened and depth > 0


def _json_object_spans(text: str):
    start = text.find("{")
    if start < 0:
        return
    depth = 0
    in_string = False
    escaped = False
    for position in range(start, len(text)):
        current = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif current == "\\":
                escaped = True
            elif current == '"':
                in_string = False
            continue
        if current == '"':
            in_string = True
        elif current == "{":
            depth += 1
        elif current == "}":
            depth -= 1
            if depth == 0:
                yield start, position + 1
                return


# Compatibility aliases for one transition release.
NewEDDCPipeline = EDDCPipeline
