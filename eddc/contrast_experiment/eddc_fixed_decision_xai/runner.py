"""Execution and persistence for the fixed-decision offline package."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .core import (
    FAILED_BACKEND,
    FAILED_SCHEMA,
    FORMAL_LIME_F_REPEATS,
    FORMAL_LIME_TEST_MASKS,
    FORMAL_LIME_TRAIN_MASKS,
    INVALID_INTERVENTION,
    MAX_PROMPT_UTF8_BYTES,
    MESSAGE_FRAMING_TOKEN_ALLOWANCE,
    METHOD_LIME,
    METHOD_NATIVE,
    METHOD_POSTHOC,
    NA,
    PROTOCOL_VERSION,
    RESULT_SCHEMA,
    RUNNER_VERSION,
    SMOKE_LIME_F_REPEATS,
    SMOKE_LIME_TEST_MASKS,
    SMOKE_LIME_TRAIN_MASKS,
    SUCCESS_STATUSES,
    TERMINAL_STATUSES,
    VALID,
    adapt_explanation,
    apply_evidence_mask,
    canonical_hash,
    canonical_json,
    forbidden_paths,
    mask_rows,
    matched_random_sets,
    posthoc_input,
    read_jsonl,
    representation_hash,
    same_y,
    semantic_invariant_transform,
    summarize_plan,
    write_json,
)


from .semantics import compare_decisions
from .semantic_views import compare as compare_semantic_views, capture_observed, valid_hash
from .native_evidence import native_raw as _native_raw
from .telemetry import classify_failure, connection_error, usage_values, instrument_transport, summarize_attempts

from .response_diagnostics import (classify_content, correction_instruction, exception_diagnostics,
                                   content_diagnostics, safe_error, sanitize_errors)
from .input_representation import transform as transform_posthoc_input

class BackendUnavailable(BaseException):
    pass


class BudgetStopped(BaseException):
    """Escape online pipeline Exception handlers so a hard budget really stops."""

    pass


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical_json(dict(value)) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class AttemptLedger:
    """Persist every API create before transport and every returned usage row."""

    def __init__(self, path: Path, max_api_attempts: int, max_total_tokens: int, version="v2.1.1") -> None:
        self.schema_version = "eddc-fixed-decision-xai-attempt-" + version
        self.path = path
        self.max_api_attempts = int(max_api_attempts)
        self.max_total_tokens = int(max_total_tokens)
        self.api_attempts = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.context: Dict[str, Any] = {}
        self.connection_streak = 0
        self.finished_attempts = set()
        self.logical_calls = 0
        self.logical_attempts = 0
        self.scope_active = False
        self.generation_index = 0
        self.generation_attempts = 0
        self.last_diagnostics = {}
        self.generation_transports = {}
        if path.is_file():
            for row in read_jsonl(path):
                if row.get("event") == "logical_call_started":
                    self.logical_calls = max(self.logical_calls, int(row.get("logical_call") or 0))
                if row.get("event") == "api_attempt_started":
                    self.api_attempts += 1
                elif row.get("event") == "api_usage":
                    self.finished_attempts.add(row.get("global_api_attempt"))
                    if row.get("usage_status") == "USAGE_NOT_RECORDED": self.usage_missing = True
                    is_connection = connection_error(row.get("exception_type")) or any(connection_error(c.get("exception_type")) for c in row.get("exception_chain", []))
                    self.connection_streak = self.connection_streak + 1 if is_connection and not row.get("response_received") else 0
                    self.prompt_tokens += int(row.get("prompt_tokens") or 0)
                    self.completion_tokens += int(row.get("completion_tokens") or 0)
            if self.api_attempts and set(range(1, self.api_attempts + 1)) - self.finished_attempts:
                self.usage_missing = True

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def set_context(self, **context: Any) -> None:
        self.context = dict(context)

    def before_api_attempt(self, reserved_tokens: int = 0) -> None:
        # Legacy injected transports can invoke the exact-attempt guard directly.
        # Real PromptBoundBackend calls generation_start first and reserves >0.
        if self.generation_index == 0 or (not self.scope_active and reserved_tokens == 0):
            self.generation_start()
        if getattr(self, "usage_missing", False):
            raise BudgetStopped("usage_missing_budget_unverifiable")
        if self.connection_streak >= 3:
            raise BackendUnavailable("three_consecutive_connection_errors")
        if self.api_attempts >= self.max_api_attempts:
            raise BudgetStopped("api_attempt_limit")
        if self.total_tokens + int(reserved_tokens) > self.max_total_tokens:
            raise BudgetStopped("token_limit")
        self.api_attempts += 1
        self.logical_attempts += 1
        self.generation_attempts += 1
        append_jsonl(self.path, {
            "schema_version": self.schema_version,
            "event": "api_attempt_started",
            "global_api_attempt": self.api_attempts,
            **self.attempt_identity(),
            "retry": self.logical_attempts > 1,
            "schema_retry": self.generation_index > 1 and self.generation_attempts == 1,
            "transport_retry": self.generation_attempts > 1,
            "generation_index": self.generation_index,
            "generation_api_attempt": self.generation_attempts,
            "reserved_tokens": int(reserved_tokens),
            **self.context,
        })
        self.generation_transports[self.generation_index] = (self.api_attempts, self.generation_attempts)

    def attempt_identity(self, schema_attempt=None):
        index = self.generation_index if schema_attempt is None else schema_attempt
        api, transport = self.generation_transports.get(index, (self.api_attempts, self.generation_attempts))
        if schema_attempt is None:
            api, transport = self.api_attempts, self.generation_attempts
        return {"logical_call": self.logical_calls, "logical_call_id": f"logical-{self.logical_calls:08d}",
                "schema_attempt": index, "transport_attempt": transport, "global_api_attempt": api}

    def logical_start(self):
        self.logical_calls += 1
        self.logical_attempts = 0
        self.generation_index = 0
        self.generation_transports = {}
        append_jsonl(self.path, {"schema_version": self.schema_version, "event": "logical_call_started", **self.attempt_identity(), **self.context})

    @contextmanager
    def logical_scope(self, **context):
        previous = self.context.copy()
        if self.scope_active:
            raise RuntimeError("nested logical call scope")
        self.context.update(context)
        self.logical_start()
        self.scope_active = True
        try:
            yield
        finally:
            self.scope_active = False
            self.context = previous

    def generation_start(self):
        if not self.scope_active:
            self.logical_start()
        self.generation_index += 1
        self.generation_attempts = 0
        self.last_diagnostics = {}
        append_jsonl(self.path, {"schema_version": self.schema_version, "event": "generation_started", **self.attempt_identity(),
                               "generation_index": self.generation_index, **self.context})

    def transport_finish(self, metadata, received, latency, exception_type=None, diagnostics=None):
        if not self.api_attempts or self.api_attempts in self.finished_attempts:
            return
        self.finished_attempts.add(self.api_attempts)
        self.last_diagnostics = copy.deepcopy(diagnostics or {})
        values = usage_values(metadata, received)
        if values["usage_status"] == "USAGE_NOT_RECORDED": self.usage_missing = True
        self.prompt_tokens += int(values["prompt_tokens"] or 0)
        self.completion_tokens += int(values["completion_tokens"] or 0)
        is_connection = connection_error(exception_type) or any(connection_error(c.get("exception_type")) for c in self.last_diagnostics.get("exception_chain", []))
        self.connection_streak = self.connection_streak + 1 if is_connection and not received else 0
        append_jsonl(self.path, {"schema_version": self.schema_version, "event": "api_usage",
                               **self.attempt_identity(),
                               "latency_sec": latency, "exception_type": exception_type, **values, **self.context, **self.last_diagnostics})

    def add_usage(self, metadata):
        self.transport_finish(metadata, True, 0.0)

    def append_outcome(self, **value: Any) -> None:
        if value.get("exception") and self.api_attempts and self.api_attempts not in self.finished_attempts:
            self.transport_finish({}, False, 0.0, str(value["exception"]).split(":", 1)[0])
        append_jsonl(self.path, {
            "schema_version": self.schema_version,
            "event": "attempt_outcome",
            **self.attempt_identity(value.get("schema_attempt")),
            **self.context,
            **sanitize_errors(value),
        })

    def snapshot(self) -> Dict[str, Any]:
        return {
            "limits": {"api_attempts": self.max_api_attempts, "total_tokens": self.max_total_tokens},
            "used": {
                "api_attempts": self.api_attempts,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
        }


class PromptBoundBackend:
    """Reject oversized prompts before delegating to a guarded backend."""

    def __init__(self, backend: Any, byte_limit: int = MAX_PROMPT_UTF8_BYTES) -> None:
        self.backend = backend
        self.byte_limit = int(byte_limit)
        self.backend_type = getattr(backend, "backend_type", "wrapped")
        self.model_name = getattr(backend, "model_name", None)
        self._guard: Optional[Callable[..., None]] = None
        self._reserved_tokens = 0

    @property
    def last_response_metadata(self) -> Dict[str, Any]:
        return sanitize_errors(copy.deepcopy(getattr(self.backend, "last_response_metadata", {}) or {}))

    def set_api_attempt_guard(self, guard: Callable[..., None]) -> None:
        setter = getattr(self.backend, "set_api_attempt_guard", None)
        if not callable(setter):
            raise TypeError("backend does not expose exact API-attempt guard")
        self._guard = guard
        self._ledger = getattr(guard, "__self__", None)
        if isinstance(self._ledger, AttemptLedger):
            instrument_transport(self.backend, self._ledger)

        def before() -> None:
            guard(self._reserved_tokens)

        setter(before)

    def generate(self, messages: Sequence[Mapping[str, Any]]) -> str:
        size = len(canonical_json(list(messages)).encode("utf-8"))
        if size > self.byte_limit:
            raise ValueError(f"prompt_utf8_bytes_exceed_bound:{size}>{self.byte_limit}")
        self._reserved_tokens = size + MESSAGE_FRAMING_TOKEN_ALLOWANCE + int(getattr(self.backend, "max_tokens", 0) or 0)
        ledger = getattr(self, "_ledger", None)
        if ledger: ledger.generation_start()
        started = time.perf_counter()
        try:
            raw = self.backend.generate(copy.deepcopy(list(messages)))
        except Exception as exc:
            if ledger: ledger.transport_finish({}, False, time.perf_counter() - started, type(exc).__name__, exception_diagnostics(exc))
            raise
        if ledger:
            diagnostics = content_diagnostics(raw, True, self.last_response_metadata.get("finish_reason", "NOT_RECORDED"))
            diagnostics.update(reasoning_tokens=None, reasoning_fields={k: {"present": "NOT_RECORDED", "length": None} for k in ("reasoning_content", "reasoning")})
            ledger.transport_finish(self.last_response_metadata, True, time.perf_counter() - started, diagnostics=diagnostics)
        return raw


def _usage_from_trace(event: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = event.get("response_metadata")
    return metadata if isinstance(metadata, Mapping) else {}


def _cost_delta(ledger: AttemptLedger, before: Mapping[str, Any], started: float) -> Dict[str, Any]:
    return {
        "api_attempts": ledger.api_attempts - int(before["api_attempts"]),
        "prompt_tokens": None if getattr(ledger, "usage_missing", False) else ledger.prompt_tokens - int(before["prompt_tokens"]),
        "completion_tokens": None if getattr(ledger, "usage_missing", False) else ledger.completion_tokens - int(before["completion_tokens"]),
        "usage_status": "USAGE_NOT_RECORDED" if getattr(ledger, "usage_missing", False) else "RECORDED",
        "latency_sec": time.perf_counter() - started,
    }


def _counter_snapshot(ledger: AttemptLedger) -> Dict[str, int]:
    return {
        "api_attempts": ledger.api_attempts,
        "prompt_tokens": ledger.prompt_tokens,
        "completion_tokens": ledger.completion_tokens,
    }


def execute_f_query(
    record: Mapping[str, Any],
    transformed_input: Mapping[str, Any],
    pipeline_factory: Callable[[Callable[[Dict[str, Any]], None]], Any],
    ledger: AttemptLedger,
    context: Mapping[str, Any],
) -> Dict[str, Any]:
    """Execute F once with a fresh pipeline and restored pre-action state."""
    from eddc.offline_xai_capture_v1_2_1 import restore_pipeline_state, selected_y

    before = _counter_snapshot(ledger)
    started = time.perf_counter()
    traces: List[Dict[str, Any]] = []

    def trace_sink(event: Dict[str, Any]) -> None:
        event_copy = sanitize_errors(copy.deepcopy(event))
        traces.append(event_copy)
        metadata = _usage_from_trace(event_copy)
        # Real SDK usage is already persisted before pipeline emits delayed traces.
        if metadata and event_copy.get("raw_output") is not None and ledger.api_attempts not in ledger.finished_attempts:
            ledger.add_usage(metadata)
        schema_index = int(event_copy.get("attempt") or 1)
        parse_error = event_copy.get("parse_error")
        ledger.append_outcome(
            status="TRACE",
            llm_step=event_copy.get("llm_step"),
            step_name=event_copy.get("step_name"),
            retry_count=event_copy.get("retry_count"),
            parse_error=event_copy.get("parse_error"),
            exception=event_copy.get("exception"),
            raw_response=event_copy.get("raw_output"),
            schema_attempt=schema_index,
            json_parse_status=content_diagnostics(event_copy.get("raw_output"))["json_parse_status"],
            schema_validation_status=("FAILED_SCHEMA" if parse_error else "PIPELINE_STAGE_ACCEPTED"),
        )

    ledger.set_context(**context)
    try:
        pipeline = pipeline_factory(trace_sink)
        original_step = getattr(pipeline, "_call_json_step", None)
        if callable(original_step):
            def accounted_step(*args, **kwargs):
                from eddc.pipeline import _diagnostic_step_name
                step = kwargs.get("step", args[0] if args else "unknown")
                task = kwargs.get("task_payload", args[3] if len(args) > 3 else {})
                step = _diagnostic_step_name(step, task)
                with ledger.logical_scope(llm_step=step):
                    return original_step(*args, **kwargs)
            pipeline._call_json_step = accounted_step
        for backend in [getattr(pipeline, "llm_backend", None), *list(getattr(pipeline, "step_backends", {}).values())]:
            if backend is None:
                continue
            setter = getattr(backend, "set_api_attempt_guard", None)
            if not callable(setter):
                return {
                    "status": "FAILED_IDENTITY",
                    "reason": "pipeline_backend_missing_exact_attempt_guard",
                    "observed_y": None,
                    "raw_response": None,
                    "adapted_explanation": None,
                    "trace": traces,
                    "cost": _cost_delta(ledger, before, started),
                }
            setter(ledger.before_api_attempt)
        if getattr(pipeline, "pipeline_version", None) != "eddc-canonical-v1.2.1":
            return {
                "status": "FAILED_IDENTITY",
                "reason": "pipeline_version_mismatch",
                "observed_y": None,
                "raw_response": None,
                "adapted_explanation": None,
                "trace": traces,
                "cost": _cost_delta(ledger, before, started),
            }
        restore_pipeline_state(pipeline, transformed_input.get("pipeline_state") or {})
        proposed = transformed_input.get("proposed_action") or {}
        result = pipeline.run(
            agent_name=str(record["agent"]),
            observation=copy.deepcopy(transformed_input.get("observation")),
            last_action_str=str(transformed_input.get("last_action") or "NA"),
            action_obj=proposed.get("normalized_action") or proposed.get("action_text"),
            reason=str(transformed_input.get("reason") or "NA"),
            step_idx=int(record["step"]),
            record_metadata=copy.deepcopy(transformed_input.get("record_metadata") or {}),
        )
        payload = sanitize_errors(result.to_dict() if hasattr(result, "to_dict") else dict(result))
        observed = selected_y(result, proposed.get("action_id"))
        if (record.get("historical_decision_view") or {}).get("rule_version") == "recorded-decision-provenance-v2.1.2":
            from .provenance_v2_1_2 import capture_observed as capture_with_input
            observed_view = capture_with_input(observed, payload,
                {k: record[k] for k in ("record_id", "episode", "step", "agent")}, ledger.path.parent,
                transformed_input, context.get("trial_id"))
        else:
            observed_view = capture_observed(observed, payload,
                {k: record[k] for k in ("record_id", "episode", "step", "agent")}, ledger.path.parent
            ) if "historical_decision_view" in record else None
        adapted = adapt_explanation(METHOD_NATIVE, _native_raw(payload), record.get("evidence_universe") or [], int(record["step"]))
        # A recovered first schema failure is not a terminal technical failure.
        technical_failure = bool((payload.get("explanation_report") or {}).get("llm_parse_error")) or any(event.get("exception") for event in traces)
        errors = [event.get("exception") or event.get("parse_error") for event in traces]
        errors.append(payload.get("fallback_reason"))
        technical_failure = technical_failure or any("backend_error" in str(e).lower() for e in errors)
        backend_failure = any(classify_failure(e, True) == FAILED_BACKEND for e in errors if e)
        status = (FAILED_BACKEND if backend_failure else FAILED_SCHEMA) if technical_failure else VALID
        return {
            "status": status,
            "reason": payload.get("fallback_reason") if technical_failure else None,
            "observed_y": observed,
            "_observed_decision_view": observed_view,
            "raw_response": payload,
            "adapted_explanation": adapted,
            "trace": traces,
            "cost": _cost_delta(ledger, before, started),
        }
    except BudgetStopped:
        raise
    except Exception as exc:
        ledger.append_outcome(status=FAILED_BACKEND, exception=type(exc).__name__, exception_diagnostics=exception_diagnostics(exc))
        return {
            "status": FAILED_BACKEND,
            "reason": type(exc).__name__,
            "observed_y": None,
            "raw_response": None,
            "adapted_explanation": None,
            "trace": traces,
            "cost": _cost_delta(ledger, before, started),
        }


def execute_posthoc(record, transformed_input, backend_factory, prompt, ledger, context):
    ledger.set_context(**context)
    with ledger.logical_scope(llm_step="posthoc"):
        return _execute_posthoc(record, transformed_input, backend_factory, prompt, ledger, context)


def _execute_posthoc(
    record: Mapping[str, Any],
    transformed_input: Mapping[str, Any],
    backend_factory: Callable[[], Any],
    prompt: Mapping[str, Any],
    ledger: AttemptLedger,
    context: Mapping[str, Any],
) -> Dict[str, Any]:
    before = _counter_snapshot(ledger)
    started = time.perf_counter()
    derived = copy.deepcopy(dict(record))
    derived["frozen_f_input"] = copy.deepcopy(dict(transformed_input))
    payload, certificate = transform_posthoc_input(posthoc_input(derived), derived)
    ledger.append_outcome(status="INPUT_EQUIVALENCE", input_representation_certificate=certificate)
    if forbidden_paths(payload):
        return {"status": "FAILED_INPUT", "reason": "posthoc_input_leakage", "observed_y": None, "raw_response": None, "adapted_explanation": None, "cost": _cost_delta(ledger, before, started)}
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": str(prompt["system"])},
        {"role": "user", "content": str(prompt["user_template"]) + "\nINPUT_JSON=" + canonical_json(payload)},
    ]
    try:
        backend = backend_factory()
        backend.set_api_attempt_guard(ledger.before_api_attempt)
    except Exception as exc:
        ledger.append_outcome(status=FAILED_BACKEND, exception=type(exc).__name__, exception_diagnostics=exception_diagnostics(exc))
        return {"status": FAILED_BACKEND, "reason": type(exc).__name__, "observed_y": None,
                "raw_response": [], "adapted_explanation": None, "cost": _cost_delta(ledger, before, started)}
    raw_responses = []
    forbidden_output_keys = {"decision", "control_decision", "replacement_action", "recommended_action", "selected_action"}
    for attempt in (1, 2):
        ledger.set_context(**context, llm_step="posthoc", posthoc_attempt=attempt)
        try:
            # Keep the existing injected-backend interface usable by hermetic mocks.
            # All server factories supply PromptBoundBackend (enforced in parameters.py).
            if not isinstance(backend, PromptBoundBackend):
                ledger.generation_start()
            raw = backend.generate(messages)
            metadata = backend.last_response_metadata
            if not isinstance(backend, PromptBoundBackend):
                ledger.transport_finish(metadata, True, time.perf_counter() - started,
                                        diagnostics=content_diagnostics(raw, True, metadata.get("finish_reason", "NOT_RECORDED")))
            ledger.add_usage(metadata)
            raw_responses.append(raw)
            ledger.append_outcome(status="RETURNED", raw_response=raw, posthoc_attempt=attempt, response_diagnostics=copy.deepcopy(ledger.last_diagnostics))
        except BudgetStopped:
            raise
        except Exception as exc:
            ledger.append_outcome(status=FAILED_BACKEND, exception=type(exc).__name__, posthoc_attempt=attempt, exception_diagnostics=exception_diagnostics(exc))
            return {
                "status": FAILED_BACKEND,
                "reason": type(exc).__name__,
                "observed_y": None,
                "raw_response": raw_responses,
                "adapted_explanation": None,
                "cost": _cost_delta(ledger, before, started),
            }
        category = classify_content(raw, ledger.last_diagnostics.get("finish_reason", metadata.get("finish_reason")))
        if category == "JSON_PARSED":
            category = "SCHEMA_INVALID"  # used only if validation below fails
        try:
            if category == "OUTPUT_TOKEN_LIMIT":
                raise ValueError("output_token_limit: finish_reason=length")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("response_not_object")
            if not isinstance(parsed.get("evidence_unit_ids"), list) or not isinstance(parsed.get("claims"), list) or not isinstance(parsed.get("explanation_text"), str):
                raise ValueError("required_explanation_fields_missing")
            if not all(isinstance(uid, str) for uid in parsed["evidence_unit_ids"]):
                raise ValueError("evidence_id_must_be_string")
            if not all(isinstance(claim, dict) and isinstance(claim.get("unit_id"), str) and isinstance(claim.get("proposition"), str) for claim in parsed["claims"]):
                raise ValueError("claim_schema_invalid")
            present = sorted(forbidden_output_keys & {str(key).lower() for key in parsed})
            if present:
                raise ValueError("posthoc_attempted_to_modify_y:" + ",".join(present))
            adapted = adapt_explanation(METHOD_POSTHOC, parsed, record.get("evidence_universe") or [], int(record["step"]))
            ledger.append_outcome(status="SCHEMA_VALIDATED", schema_validation_status="VALID", json_parse_status="PARSED", posthoc_attempt=attempt)
            return {
                "status": VALID,
                "reason": adapted.get("reason"),
                "observed_y": None,
                "raw_response": raw_responses,
                "parsed_response": parsed,
                "adapted_explanation": adapted,
                "cost": _cost_delta(ledger, before, started),
            }
        except Exception as exc:
            ledger.append_outcome(status=FAILED_SCHEMA, exception=type(exc).__name__, posthoc_attempt=attempt, failure_category=category,
                                  json_parse_status=content_diagnostics(raw)["json_parse_status"], schema_validation_status="FAILED_SCHEMA",
                                  response_diagnostics=copy.deepcopy(ledger.last_diagnostics))
            if attempt == 1:
                messages.append({
                    "role": "user",
                    "content": correction_instruction(category),
                })
                continue
            return {
                "status": FAILED_SCHEMA,
                "reason": type(exc).__name__ + ":" + category,
                "observed_y": None,
                "raw_response": raw_responses,
                "adapted_explanation": None,
                "cost": _cost_delta(ledger, before, started),
            }
    raise AssertionError("unreachable")


def execute_lime(
    record: Mapping[str, Any],
    base_input: Mapping[str, Any],
    pipeline_factory: Callable[[Callable[[Dict[str, Any]], None]], Any],
    ledger: AttemptLedger,
    context: Mapping[str, Any],
    seed: int,
    mode: str,
    mask_counts: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    from eddc.offline_xai_runner_v1_2_1 import fit_lime_base

    before = _counter_snapshot(ledger)
    started = time.perf_counter()
    units = sorted([row for row in record.get("evidence_universe") or [] if row.get("perturbable") is True], key=lambda row: row["unit_id"])
    if not units:
        return {
            "status": NA,
            "reason": "no_legal_evidence_masks",
            "observed_y": None,
            "raw_response": {"valid_masks": 0, "invalid_masks": 0, "F_queries": 0, "seed": seed},
            "adapted_explanation": None,
            "cost": _cost_delta(ledger, before, started),
        }
    if mask_counts is not None:
        train_count = int(mask_counts["train"])
        test_count = int(mask_counts["test"])
        repeats = int(mask_counts["repeats"])
    elif mode == "formal":
        train_count, test_count, repeats = FORMAL_LIME_TRAIN_MASKS, FORMAL_LIME_TEST_MASKS, FORMAL_LIME_F_REPEATS
    else:
        train_count, test_count, repeats = SMOKE_LIME_TRAIN_MASKS, SMOKE_LIME_TEST_MASKS, SMOKE_LIME_F_REPEATS
    masks = mask_rows(len(units), seed, train_count, test_count)
    valid_vectors: Dict[str, List[List[int]]] = {"train": [], "test": []}
    probabilities: Dict[str, List[float]] = {"train": [], "test": []}
    distances: Dict[str, List[float]] = {"train": [], "test": []}
    query_ledger = []
    invalid_masks = []
    full_mask_outputs = []
    f_queries = 0
    for split in ("train", "test"):
        for mask_index, mask in enumerate(masks[split]):
            removed = [units[index]["unit_id"] for index, keep in enumerate(mask) if not keep]
            if removed:
                transformed = apply_evidence_mask({**record, "frozen_f_input": copy.deepcopy(dict(base_input))}, removed)
            else:
                transformed = {
                    "status": VALID,
                    "input": copy.deepcopy(dict(base_input)),
                    "transformed_input_hash": canonical_hash(base_input),
                    "transformed_representation_hash": representation_hash(base_input),
                    "removed_evidence_ids": [],
                    "closure_counts": {},
                    "adaptation_differences": {"identity_mask": True},
                }
            if transformed.get("status") != VALID:
                invalid_masks.append({"split": split, "mask_index": mask_index, "mask": mask, "reason": transformed.get("reason")})
                continue
            outcomes = []
            for f_repeat in range(1, repeats + 1):
                query_context = {
                    **context,
                    "lime_split": split,
                    "lime_mask_index": mask_index,
                    "lime_f_repeat": f_repeat,
                }
                result = execute_f_query(record, transformed["input"], pipeline_factory, ledger, query_context)
                f_queries += 1
                outcomes.append({
                    "f_repeat": f_repeat,
                    "status": result.get("status"),
                    "observed_y": result.get("observed_y"),
                    "decision_equivalence": compare_semantic_views(record["historical_y"], result.get("observed_y"), record.get("historical_decision_view"), result.get("_observed_decision_view")),
                    "decision_retained": compare_semantic_views(record["historical_y"], result.get("observed_y"), record.get("historical_decision_view"), result.get("_observed_decision_view"))["equivalent"],
                    "cost": result.get("cost"),
                })
                if result.get("status") != VALID or not isinstance(result.get("observed_y"), Mapping):
                    return {
                        "status": str(result.get("status") or FAILED_BACKEND),
                        "reason": "lime_F_query_failed",
                        "observed_y": None,
                        "raw_response": {
                            "valid_masks": len(query_ledger),
                            "invalid_masks": len(invalid_masks),
                            "F_queries": f_queries,
                            "seed": seed,
                            "query_ledger": query_ledger,
                            "failed_query": outcomes[-1],
                        },
                        "adapted_explanation": None,
                        "cost": _cost_delta(ledger, before, started),
                    }
                if outcomes[-1]["decision_retained"] is None:
                    return {"status": "UNMAPPABLE", "reason": "unparseable_F_decision", "observed_y": None, "raw_response": {"failed_query": outcomes[-1]}, "adapted_explanation": None, "cost": _cost_delta(ledger, before, started)}
                if not removed:
                    full_mask_outputs.append(copy.deepcopy(result["observed_y"]))
            probability = sum(bool(row["decision_retained"]) for row in outcomes) / repeats
            valid_vectors[split].append(mask)
            probabilities[split].append(probability)
            distances[split].append(sum(1 for keep in mask if not keep) / len(mask))
            query_ledger.append({
                "split": split,
                "mask_index": mask_index,
                "mask": mask,
                "removed_evidence_ids": removed,
                "transformed_input_hash": transformed["transformed_input_hash"],
                "empirical_historical_y_probability": probability,
                "outcomes": outcomes,
                "closure_counts": transformed.get("closure_counts"),
                "adaptation_differences": transformed.get("adaptation_differences"),
            })
    if len(valid_vectors["train"]) < 2:
        return {
            "status": INVALID_INTERVENTION,
            "reason": "fewer_than_two_valid_training_masks",
            "observed_y": full_mask_outputs[0] if full_mask_outputs else None,
            "raw_response": {"valid_masks": len(query_ledger), "invalid_masks": len(invalid_masks), "F_queries": f_queries, "seed": seed, "query_ledger": query_ledger, "invalid_mask_ledger": invalid_masks},
            "adapted_explanation": None,
            "cost": _cost_delta(ledger, before, started),
        }
    fitted = fit_lime_base(valid_vectors["train"], probabilities["train"], distances["train"], num_features=min(5, len(units)))
    if fitted.get("status") != VALID:
        return {
            "status": str(fitted.get("status") or "METHOD_UNAVAILABLE"),
            "reason": fitted.get("reason"),
            "observed_y": full_mask_outputs[0] if full_mask_outputs else None,
            "raw_response": {"fit": fitted, "valid_masks": len(query_ledger), "invalid_masks": len(invalid_masks), "F_queries": f_queries, "seed": seed, "query_ledger": query_ledger, "invalid_mask_ledger": invalid_masks},
            "adapted_explanation": None,
            "cost": _cost_delta(ledger, before, started),
        }
    coefficients = []
    evidence_ids = []
    claims = []
    for item in fitted.get("coefficients") or []:
        feature_index = int(item["feature_index"])
        uid = str(units[feature_index]["unit_id"])
        coefficient = float(item["coefficient"])
        coefficients.append({"unit_id": uid, "coefficient": coefficient})
        evidence_ids.append(uid)
        claims.append({"unit_id": uid, "proposition": "supports historical-y retention" if coefficient >= 0 else "opposes historical-y retention"})
    raw = {
        "method_name": METHOD_LIME,
        "label": "empirical probability that repeated F queries retain historical y",
        "seed": seed,
        "valid_masks": len(query_ledger),
        "invalid_masks": len(invalid_masks),
        "F_queries": f_queries,
        "mask_counts": {"train_planned": train_count, "test_planned": test_count, "F_repeats_per_mask": repeats},
        "coefficients": coefficients,
        "fit": fitted,
        "evidence_unit_ids": evidence_ids,
        "claims": claims,
        "query_ledger": query_ledger,
        "invalid_mask_ledger": invalid_masks,
        "adaptation_differences": {
            "probability_source": "real_repeated_F_queries",
            "LLM_confidence_used_as_probability": False,
            "mask_scope": "legal_common_evidence_units",
            "state_reconstruction": "observation_history_graph_cache_synchronized",
        },
    }
    adapted = adapt_explanation(METHOD_LIME, raw, record.get("evidence_universe") or [], int(record["step"]))
    return {
        "status": VALID,
        "reason": adapted.get("reason"),
        "observed_y": full_mask_outputs[0] if full_mask_outputs else None,
        "new_f_outputs": full_mask_outputs,
        "raw_response": raw,
        "adapted_explanation": adapted,
        "cost": _cost_delta(ledger, before, started),
    }


class ResultStore:
    def __init__(self, output_dir: Path, run_identity: Mapping[str, Any]) -> None:
        self.output_dir = output_dir
        self.results_path = output_dir / "results.jsonl"
        self.manifest_path = output_dir / "run_manifest.json"
        self.run_identity = copy.deepcopy(dict(run_identity))
        self.version = "v2.1.2" if self.run_identity.get("runner_version", "").endswith("v2.1.2") else "v2.1.1"
        self.run_identity_hash = canonical_hash(self.run_identity)
        self.completed: Dict[str, Dict[str, Any]] = {}
        self.views_path = output_dir / "decision_semantic_views.jsonl"
        self.views = {}
        if self.views_path.is_file():
            for view in read_jsonl(self.views_path):
                self.register_view(view, persist=False)
        if self.results_path.is_file():
            for row in read_jsonl(self.results_path):
                trial_id = str(row.get("trial_id"))
                if trial_id in self.completed:
                    raise ValueError(f"duplicate existing result trial_id: {trial_id}")
                if row.get("run_identity_hash") != self.run_identity_hash:
                    raise ValueError("existing result run identity mismatch")
                if row.get("status") in TERMINAL_STATUSES:
                    self.completed[trial_id] = row

    def register_view(self, view, persist=True):
        if not valid_hash(view):
            raise ValueError("invalid decision view hash")
        key = view["view_hash"]
        if key in self.views:
            if self.views[key] != view or not persist:
                raise ValueError("duplicate or conflicting decision view")
        else:
            self.views[key] = copy.deepcopy(view)
            if persist:
                append_jsonl(self.views_path, view)
        return key

    def append(self, row: Mapping[str, Any]) -> None:
        trial_id = str(row["trial_id"])
        if trial_id in self.completed:
            raise ValueError(f"terminal trial already exists: {trial_id}")
        payload = {**dict(row), "schema_version": "eddc-fixed-decision-xai-result-" + self.version, "run_identity_hash": self.run_identity_hash}
        hv = payload.pop("_historical_decision_view", None)
        ov = payload.pop("_observed_decision_view", None)
        if hv:
            payload["historical_decision_view_hash"] = self.register_view(hv)
        if ov:
            payload["observed_decision_view_hash"] = self.register_view(ov)
        payload["decision_equivalence"] = compare_semantic_views(row.get("historical_y"), row.get("observed_y"), hv, ov)
        append_jsonl(self.results_path, payload)
        if payload.get("status") in TERMINAL_STATUSES:
            self.completed[trial_id] = payload

    def write_manifest(self, planned: int, ledger: AttemptLedger, stop_reason: Optional[str] = None) -> Dict[str, Any]:
        all_terminal = len(self.completed) == planned
        usage = summarize_attempts(read_jsonl(ledger.path) if ledger.path.exists() else [])
        failures = [row for row in self.completed.values() if row.get("status") not in SUCCESS_STATUSES]
        if stop_reason == "backend_unavailable":
            run_status = "backend_unavailable"
        elif stop_reason == "interrupted":
            run_status = "interrupted"
        elif stop_reason == "budget_stopped":
            run_status = "budget_stopped"
        elif not all_terminal:
            run_status = "partial"
        elif failures or usage["usage_status"] != "RECORDED" or usage["identity_errors"] or usage["foreign_attempt_ids"] or any(usage["duplicate_attempt_ids"].values()):
            run_status = "completed_with_failures"
        else:
            run_status = "completed"
        payload = {
            "schema_version": "eddc-fixed-decision-xai-run-manifest-" + self.version,
            "runner_version": self.run_identity.get("runner_version", RUNNER_VERSION),
            "protocol_version": self.run_identity.get("protocol_version", PROTOCOL_VERSION),
            "run_identity": self.run_identity,
            "run_identity_hash": self.run_identity_hash,
            "planned_trials": planned,
            "terminal_trials": len(self.completed),
            "run_status": run_status,
            "experiment_complete": run_status == "completed",
            "stop_reason": stop_reason,
            "budget": ledger.snapshot(),
        }
        write_json(self.manifest_path, payload)
        return payload


def _baseline_result(store: ResultStore, record_id: str, method: str, replicate: int) -> Optional[Mapping[str, Any]]:
    kinds = {METHOD_NATIVE: "baseline", METHOD_POSTHOC: "baseline", METHOD_LIME: "lime_fit"}
    candidates = [
        row for row in store.completed.values()
        if row.get("record_id") == record_id
        and row.get("method") == method
        and row.get("kind") == kinds[method]
        and row.get("replicate") == replicate
    ]
    return candidates[0] if len(candidates) == 1 else None


def _seed(trial: Mapping[str, Any]) -> int:
    return int(str(canonical_hash({"trial": trial["trial_id"], "purpose": "fixed-seed"})).split(":", 1)[1][:8], 16)


def execute_trial(
    trial: Mapping[str, Any],
    record: Mapping[str, Any],
    store: ResultStore,
    ledger: AttemptLedger,
    pipeline_factory: Callable[[Callable[[Dict[str, Any]], None]], Any],
    posthoc_backend_factory: Callable[[], Any],
    prompt: Mapping[str, Any],
    mode: str,
) -> Dict[str, Any]:
    started = time.perf_counter()
    context = {
        "trial_id": trial["trial_id"],
        "record_id": record["record_id"],
        "episode": record["episode"], "step": record["step"], "agent": record["agent"],
        "method": trial["method"],
        "kind": trial["kind"],
        "replicate": trial["replicate"],
        "transform_id": trial["transform_id"],
    }
    source_input = copy.deepcopy(record["frozen_f_input"])
    transform: Dict[str, Any] = {
        "status": VALID,
        "input": source_input,
        "transformed_input_hash": canonical_hash(source_input),
        "transformed_representation_hash": representation_hash(source_input),
        "certificate": None,
        "removed_evidence_ids": [],
    }
    kind = str(trial["kind"])
    method = str(trial["method"])
    if kind == "historical_native":
        adapted = copy.deepcopy(record["historical_native_adapted"])
        return {
            **trial,
            "status": str(adapted.get("status") or VALID),
            "reason": adapted.get("reason"),
            "historical_y": copy.deepcopy(record["historical_y"]),
            "observed_y": copy.deepcopy(record["historical_y"]),
            "new_f_output": None,
            "raw_response": copy.deepcopy(record["historical_native_raw"]),
            "adapted_explanation": adapted,
            "source_input_hash": record["input_hash"],
            "transformed_input_hash": record["input_hash"],
            "transformed_representation_hash": representation_hash(source_input),
            "transform_certificate": None,
            "cost": {"api_attempts": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_sec": time.perf_counter() - started},
        }
    if kind == "semantic_invariant":
        transform = semantic_invariant_transform(source_input)
    elif kind in {"evidence_delete", "matched_random_delete"}:
        baseline = _baseline_result(store, str(record["record_id"]), method, int(trial["replicate"]))
        if baseline is None or baseline.get("status") != VALID:
            transform = {"status": "BLOCKED_BY_BASELINE_FAILURE", "reason": "baseline_technical_failure_or_missing", "input": None}
        else:
            selected = list((baseline.get("adapted_explanation") or {}).get("evidence_unit_ids") or [])
            if not selected:
                transform = {"status": NA, "reason": "k_zero_no_evidence", "input": None}
            elif (baseline.get("adapted_explanation") or {}).get("status") != VALID:
                transform = {"status": "NOT_MEASURED", "reason": "baseline_evidence_unmappable", "input": None}
            elif kind == "matched_random_delete":
                sets = matched_random_sets(record, selected, _seed({**trial, "trial_id": canonical_hash({"record": record["record_id"], "method": method, "random": "sets"})}), 3)
                if sets.get("status") != VALID:
                    transform = {"status": sets["status"], "reason": sets.get("reason"), "input": None, "matched_random": sets}
                else:
                    index = int(trial.get("random_set") or 1) - 1
                    transform = apply_evidence_mask(record, sets["sets"][index])
                    transform["matched_random"] = sets
            else:
                transform = apply_evidence_mask(record, selected)
    if transform.get("status") != VALID:
        return {
            **trial,
            "status": str(transform.get("status") or INVALID_INTERVENTION),
            "reason": transform.get("reason"),
            "historical_y": copy.deepcopy(record["historical_y"]),
            "observed_y": None,
            "new_f_output": None,
            "raw_response": None,
            "adapted_explanation": None,
            "source_input_hash": record["input_hash"],
            "transformed_input_hash": None,
            "transformed_representation_hash": None,
            "transform_certificate": transform.get("certificate"),
            "intervention": {key: copy.deepcopy(transform.get(key)) for key in ("removed_evidence_ids", "closure_counts", "adaptation_differences", "matched_random") if key in transform},
            "cost": {"api_attempts": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_sec": time.perf_counter() - started},
        }
    if method in {METHOD_NATIVE, "shared_f_control"} or kind in {"evidence_delete", "matched_random_delete", "no_perturb_control"}:
        result = execute_f_query(record, transform["input"], pipeline_factory, ledger, context)
    elif method == METHOD_POSTHOC:
        result = execute_posthoc(record, transform["input"], posthoc_backend_factory, prompt, ledger, context)
    elif method == METHOD_LIME:
        result = execute_lime(
            record,
            transform["input"],
            pipeline_factory,
            ledger,
            context,
            _seed(trial),
            mode,
            trial.get("lime_mask_counts"),
        )
    else:
        result = {"status": "FAILED_INPUT", "reason": "unknown_method", "observed_y": None, "raw_response": None, "adapted_explanation": None, "cost": {}}
    return {
        **trial,
        "status": result.get("status"),
        "reason": result.get("reason"),
        "historical_y": copy.deepcopy(record["historical_y"]),
        "observed_y": copy.deepcopy(result.get("observed_y")),
        "_observed_decision_view": copy.deepcopy(result.get("_observed_decision_view")),
        "new_f_output": copy.deepcopy(result.get("observed_y")) if method != METHOD_POSTHOC else None,
        "new_f_outputs": copy.deepcopy(result.get("new_f_outputs")),
        "raw_response": copy.deepcopy(result.get("raw_response")),
        "adapted_explanation": copy.deepcopy(result.get("adapted_explanation")),
        "source_input_hash": record["input_hash"],
        "transformed_input_hash": transform["transformed_input_hash"],
        "transformed_representation_hash": transform["transformed_representation_hash"],
        "transform_certificate": copy.deepcopy(transform.get("certificate")),
        "intervention": {key: copy.deepcopy(transform.get(key)) for key in ("removed_evidence_ids", "closure_counts", "adaptation_differences", "matched_random") if key in transform},
        "cost": copy.deepcopy(result.get("cost") or {}),
    }


def recompute_summary(results: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], attempts=None) -> Dict[str, Any]:
    status_counts: Dict[str, int] = {}
    for status, count in sorted(__import__("collections").Counter(str(row.get("status")) for row in results).items()):
        status_counts[status] = count
    total_cost = {
        "api_attempts": sum(int((row.get("cost") or {}).get("api_attempts") or 0) for row in results),
        "prompt_tokens": sum(int((row.get("cost") or {}).get("prompt_tokens") or 0) for row in results),
        "completion_tokens": sum(int((row.get("cost") or {}).get("completion_tokens") or 0) for row in results),
        "latency_sec": sum(float((row.get("cost") or {}).get("latency_sec") or 0.0) for row in results),
    }
    total_cost["total_tokens"] = total_cost["prompt_tokens"] + total_cost["completion_tokens"]
    valid_masks = invalid_masks = f_queries = 0
    for row in results:
        raw = row.get("raw_response")
        if row.get("method") != METHOD_LIME and row.get("kind") in {"evidence_delete", "matched_random_delete"}:
            valid_masks += int(row.get("status") == VALID)
            invalid_masks += int(row.get("status") == INVALID_INTERVENTION)
        if row.get("method") == METHOD_LIME and isinstance(raw, Mapping):
            valid_masks += int(raw.get("valid_masks") or 0)
            invalid_masks += int(raw.get("invalid_masks") or 0)
            f_queries += int(raw.get("F_queries") or 0)
        elif int(row.get("planned_f_queries") or 0) and row.get("status") in TERMINAL_STATUSES:
            f_queries += int((row.get("cost") or {}).get("api_attempts", 0) > 0 or row.get("observed_y") is not None)
    usage_summary = summarize_attempts(attempts or [])
    if attempts is not None:
        total_cost.update({key: usage_summary[key] for key in ("api_attempts", "prompt_tokens", "completion_tokens")})
        total_cost["total_tokens"] = None if usage_summary["usage_status"] != "RECORDED" else usage_summary["prompt_tokens"] + usage_summary["completion_tokens"]
    planned_ids = {str(row["trial_id"]) for row in plan}
    result_ids = {str(row["trial_id"]) for row in results}
    return {
        "schema_version": "eddc-fixed-decision-xai-summary-" + ("v2.1.2" if plan and plan[0].get("runner_version", "").endswith("v2.1.2") else "v2.1.1"),
        "runner_version": plan[0].get("runner_version", RUNNER_VERSION) if plan else RUNNER_VERSION,
        "plan": summarize_plan(plan),
        "result_rows": len(results),
        "terminal_unique_trials": len(result_ids),
        "missing_trial_ids": sorted(planned_ids - result_ids),
        "foreign_trial_ids": sorted(result_ids - planned_ids),
        "status_counts": status_counts,
        "valid_mask_count": valid_masks,
        "invalid_mask_count": invalid_masks,
        "measured_zero_effect_trials": sum(r.get("kind") in {"evidence_delete", "matched_random_delete"} and r.get("status") == VALID and (r.get("decision_equivalence") or compare_decisions(r.get("historical_y"), r.get("observed_y"))).get("equivalent") is True for r in results),
        "executed_F_query_count_from_results": f_queries,
        "cost": total_cost,
        "usage": usage_summary,
        "duplicate_trial_ids": sorted(k for k,v in __import__("collections").Counter(str(r["trial_id"]) for r in results).items() if v > 1),
    }


def run_plan(
    plan: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    run_identity: Mapping[str, Any],
    pipeline_factory: Callable[[Callable[[Dict[str, Any]], None]], Any],
    posthoc_backend_factory: Callable[[], Any],
    prompt: Mapping[str, Any],
    max_api_attempts: int,
    max_total_tokens: int,
    mode: str,
) -> Dict[str, Any]:
    by_id = {str(row["record_id"]): row for row in records}
    if len(by_id) != len(records): raise ValueError("duplicate record_id across agents")
    if len({t["trial_id"] for t in plan}) != len(plan): raise ValueError("duplicate trial in plan")
    for trial in plan:
        record = by_id[str(trial["record_id"])]
        if any(trial.get(k) != record.get(k) for k in ("episode", "step", "agent")):
            raise ValueError("trial record episode/step/agent mismatch")
    store = ResultStore(output_dir, run_identity)
    for record in records:
        if record.get("historical_decision_view"):
            store.register_view(record["historical_decision_view"])
    def commit_result(result):
        record = by_id[str(result["record_id"])]
        result.setdefault("source_input_hash", record["input_hash"])
        if record.get("historical_decision_view"):
            result["_historical_decision_view"] = record["historical_decision_view"]
            if result.get("kind") == "historical_native":
                result["_observed_decision_view"] = record["historical_decision_view"]
        store.append(result)
    if set(store.completed) - {t["trial_id"] for t in plan}:
        raise ValueError("foreign existing trial results")
    ledger = AttemptLedger(output_dir / "attempts.jsonl", max_api_attempts, max_total_tokens, version=store.version)
    stop_reason = None
    previous_term = signal.getsignal(signal.SIGTERM)

    def terminate(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        for trial in plan:
            if trial["trial_id"] in store.completed:
                continue
            try:
                result = execute_trial(trial, by_id[str(trial["record_id"])], store, ledger, pipeline_factory, posthoc_backend_factory, prompt, mode)
            except BackendUnavailable as exc:
                result = {**trial, "status": FAILED_BACKEND, "reason": str(exc), "historical_y": trial["historical_y"], "observed_y": None, "cost": {}}
                commit_result(result)
                stop_reason = "backend_unavailable"
                break
            except BudgetStopped as exc:
                result = {
                    **trial,
                    "status": "BUDGET_STOPPED",
                    "reason": str(exc),
                    "historical_y": copy.deepcopy(trial["historical_y"]),
                    "observed_y": None,
                    "raw_response": None,
                    "adapted_explanation": None,
                    "transformed_input_hash": None,
                    "cost": {"api_attempts": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_sec": 0.0},
                }
                commit_result(result)
                stop_reason = "budget_stopped"
                break
            commit_result(result)
            if getattr(ledger, "usage_missing", False):
                stop_reason = "budget_stopped"
                break
            if ledger.connection_streak >= 3:
                stop_reason = "backend_unavailable"
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
    finally:
        signal.signal(signal.SIGTERM, previous_term)
    results = read_jsonl(store.results_path) if store.results_path.is_file() else []
    summary = recompute_summary(results, plan, read_jsonl(ledger.path) if ledger.path.is_file() else [])
    write_json(output_dir / "summary.json", summary)
    manifest = store.write_manifest(len(plan), ledger, stop_reason)
    return manifest
