"""Versioned DeepSeek Chat Completions backend for the frozen experiment only.

The implementation deliberately uses the Python standard library.  It never
falls back to a local model or another provider, and it persists an immutable
event before and after every transport attempt.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import os
import socket
import ssl
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .artifacts import file_hash, write_json
from .contracts import canonical_bytes, digest


PROTOCOL_VERSION = "deepseek-chat-api-frozen-v1"
RETRIABLE_HTTP = frozenset({429, 500, 503})
NON_RETRIABLE_HTTP = frozenset({400, 401, 402, 422})


class APIBackendError(RuntimeError):
    """A recorded API failure that must not be hidden by a fallback."""


class ModelIdentityMismatch(APIBackendError):
    """The provider did not report the frozen requested model alias."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _positive_number(value, name):
    if type(value) not in (int, float) or value <= 0:
        raise ValueError(f"positive number required: {name}")


def _host_is_exempt(value: str, host: str) -> bool:
    entries = [item.strip().split(":", 1)[0].lstrip(".").casefold()
               for item in value.split(",") if item.strip()]
    host = host.casefold()
    return any(item == "*" or host == item or host.endswith("." + item) for item in entries)


def validate_direct_environment(base_url: str, environ=None) -> dict:
    """Require both conventional proxy-bypass variables without logging proxies."""
    environ = os.environ if environ is None else environ
    parsed = urlsplit(base_url)
    if parsed.scheme != "https" or parsed.hostname != "api.deepseek.com" or parsed.username:
        raise ValueError("DeepSeek backend is pinned to https://api.deepseek.com")
    missing = [name for name in ("NO_PROXY", "no_proxy")
               if not _host_is_exempt(environ.get(name, ""), parsed.hostname)]
    if missing:
        raise ValueError("api.deepseek.com must be present in NO_PROXY and no_proxy")
    return {"host": parsed.hostname, "no_proxy_variables_present": True,
            "proxy_values_recorded": False}


def _read_key(cfg, environ=None):
    environ = os.environ if environ is None else environ
    names = [cfg.get("api_key_env", "OPENAI_API_KEY")]
    fallback = cfg.get("api_key_env_fallback", "DEEPSEEK_API_KEY")
    if fallback and fallback not in names:
        names.append(fallback)
    for name in names:
        value = environ.get(name)
        if value:
            return value, name
    raise ValueError("DeepSeek API key environment variable is missing")


def _safe_error(exc: BaseException, secret: str) -> str:
    value = f"{type(exc).__name__}: {exc}"
    return value.replace(secret, "[REDACTED]") if secret else value


class DirectHTTPTransport:
    """Direct HTTPS transport; proxy configuration is intentionally ignored."""

    def request_json(self, method, url, headers, payload, connect_timeout, read_timeout):
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise ValueError("HTTPS URL required")
        body = None if payload is None else canonical_bytes(payload)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        connection = http.client.HTTPSConnection(
            parsed.hostname, parsed.port or 443, timeout=connect_timeout,
            context=ssl.create_default_context())
        started = time.monotonic()
        try:
            connection.connect()
            peer_ip = connection.sock.getpeername()[0]
            certificate = connection.sock.getpeercert()
            connection.sock.settimeout(read_timeout)
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read()
            return {
                "status": response.status,
                "headers": {key.casefold(): value for key, value in response.getheaders()},
                "body": raw,
                "remote_ip": peer_ip,
                "tls_verified": bool(certificate),
                "latency_seconds": time.monotonic() - started,
            }
        finally:
            connection.close()


def _pricing(snapshot: dict) -> dict:
    required = {
        "provider", "model_requested", "model_version_displayed", "retrieved_at_utc",
        "pricing_currency", "peak", "off_peak", "exchange_rate_cny_per_currency",
        "exchange_rate_source", "safety_margin", "source_url",
    }
    if not isinstance(snapshot, dict) or not required.issubset(snapshot):
        raise ValueError("pricing snapshot is incomplete")
    if snapshot["provider"] != "DeepSeek" or snapshot["model_requested"] != "deepseek-flash":
        raise ValueError("pricing snapshot model/provider mismatch")
    for period in ("peak", "off_peak"):
        prices = snapshot[period]
        for field in ("cache_hit_input_price_per_million", "cache_miss_input_price_per_million",
                      "output_price_per_million"):
            value = prices.get(field)
            if type(value) not in (int, float) or value < 0:
                raise ValueError(f"invalid pricing field: {period}.{field}")
    _positive_number(snapshot["exchange_rate_cny_per_currency"], "exchange rate")
    if type(snapshot["safety_margin"]) not in (int, float) or snapshot["safety_margin"] < 0.10:
        raise ValueError("pricing safety margin must be at least 10 percent")
    frozen = dict(snapshot)
    frozen["pricing_snapshot_id"] = digest(snapshot)
    return frozen


def _max_prices(snapshot):
    return {field: max(snapshot[period][field] for period in ("peak", "off_peak"))
            for field in ("cache_hit_input_price_per_million",
                          "cache_miss_input_price_per_million",
                          "output_price_per_million")}


def _cost(snapshot, input_tokens, cached_tokens, output_tokens):
    prices = _max_prices(snapshot)
    uncached = max(input_tokens - cached_tokens, 0)
    provider = ((cached_tokens * prices["cache_hit_input_price_per_million"]
                 + uncached * prices["cache_miss_input_price_per_million"]
                 + output_tokens * prices["output_price_per_million"]) / 1_000_000)
    converted = provider * snapshot["exchange_rate_cny_per_currency"]
    conservative = converted * (1 + snapshot["safety_margin"])
    return provider, converted, conservative


def _load_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank budget ledger line: {line_number}")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("budget ledger contains a non-object")
            rows.append(row)
    return rows


def reconcile_attempts(events: list[dict]) -> dict:
    attempts = {}
    logical = set()
    for event in events:
        logical_id = event.get("logical_request_id")
        if logical_id:
            logical.add(logical_id)
        attempt = event.get("transport_attempt")
        if logical_id and type(attempt) is int and event.get("event_type") in {
            "transport_attempt_started", "transport_attempt_finished"
        }:
            key = (logical_id, attempt)
            if event["event_type"] == "transport_attempt_finished" or key not in attempts:
                attempts[key] = event
    conservative = sum(float(row.get("conservative_cost_cny")
                             if row.get("conservative_cost_cny") is not None
                             else row.get("reserved_cost_cny", 0.0)) for row in attempts.values())
    finished = [row for row in attempts.values() if row.get("event_type") == "transport_attempt_finished"]
    parse_events = [row for row in events if row.get("event_type") == "method_parse_finished"]
    parse_successes = sum(row.get("parse_schema_status") in {"VALID", "upstream_parsed"} for row in parse_events)
    return {
        "logical_requests": len(logical), "transport_attempts": len(attempts),
        "successful_http_responses": sum(200 <= (row.get("http_status") or 0) < 300 for row in finished),
        "successful_model_responses": sum(row.get("model_response_success") is True for row in finished),
        "parse_successes": parse_successes,
        "input_tokens": sum(row.get("input_tokens") or 0 for row in finished),
        "cached_input_tokens": sum(row.get("cached_input_tokens") or 0 for row in finished),
        "output_tokens": sum(row.get("output_tokens") or 0 for row in finished),
        "reasoning_tokens": sum(row.get("reasoning_tokens") or 0 for row in finished),
        "provider_cost": sum(row.get("provider_cost") or 0.0 for row in finished),
        "converted_cost_cny": sum(row.get("converted_cost_cny") or 0.0 for row in finished),
        "conservative_cost_cny": conservative,
        "usage_complete": all(row.get("usage_complete") is True for row in finished),
    }


class DeepSeekChatAPI:
    """OpenAI-compatible DeepSeek backend with a shared CNY hard stop."""

    def __init__(self, config, call_log, *, enabled, transport=None, sleep_fn=None, environ=None):
        if not enabled:
            raise ValueError("model execution requires --allow-model-execution")
        cfg = config.get("backend")
        if not isinstance(cfg, dict) or cfg.get("type") != "deepseek_chat_api":
            raise ValueError("explicit deepseek_chat_api backend configuration required")
        self.config = config
        self.cfg = cfg
        self.environ = os.environ if environ is None else environ
        self.direct = validate_direct_environment(cfg.get("base_url", ""), self.environ)
        self._key, key_name = _read_key(cfg, self.environ)
        self._validate_config()
        pricing_path = Path(cfg["pricing_snapshot_path"]).resolve()
        self.pricing = _pricing(json.loads(pricing_path.read_text(encoding="utf-8")))
        self.pricing_source_sha256 = file_hash(pricing_path)
        self.shared_path = Path(cfg["shared_budget_ledger_path"]).resolve()
        self.shared_path.parent.mkdir(parents=True, exist_ok=True)
        self.call_path = Path(call_log)
        self.call_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.call_path.open("x", encoding="utf-8", newline="\n")
        self.shared_log = self.shared_path.open("a", encoding="utf-8", newline="\n")
        self.failure_path = self.call_path.with_name("api_failures.jsonl")
        self.failure_log = None
        self.logical_contexts = {}
        self.transport = DirectHTTPTransport() if transport is None else transport
        self.sleep_fn = time.sleep if sleep_fn is None else sleep_fn
        self.records = []
        self.requests = 0
        self.used_tokens = 0
        self.started = time.monotonic()
        self.run_id = digest([utc_now(), str(self.call_path.resolve()), digest(config)])
        self.usage_complete = True
        self.identity_mismatch = False
        self.identity = {
            "backend_type": "deepseek_chat_api", "protocol_version": PROTOCOL_VERSION,
            "base_url": cfg["base_url"], "model_requested": cfg["model"],
            "rolling_alias": True, "api_key_environment": key_name,
            "api_key_recorded": False, "pricing_snapshot_id": self.pricing["pricing_snapshot_id"],
            "pricing_source_sha256": self.pricing_source_sha256,
            "direct_connection_required": True,
        }
        write_json(self.call_path.parent / "api_identity.json", self.identity)
        write_json(self.call_path.parent / "pricing_snapshot.json", self.pricing)

    def _validate_config(self):
        cfg = self.cfg
        exact = {
            "stream": False, "thinking": {"type": "disabled"}, "temperature": 0.0,
            "concurrency": 1,
        }
        for key, value in exact.items():
            if cfg.get(key) != value:
                raise ValueError(f"frozen DeepSeek parameter mismatch: {key}")
        if cfg.get("model") != "deepseek-flash":
            raise ValueError("model must be deepseek-flash")
        if "top_p" in cfg or "seed" in cfg or cfg.get("tools"):
            raise ValueError("top_p, seed and tools must remain unset")
        for name in ("max_tokens", "max_input_tokens", "connect_timeout_seconds",
                     "read_timeout_seconds", "max_requests", "max_total_tokens"):
            _positive_number(cfg.get(name), name)
        if cfg["max_tokens"] != 256 or cfg["max_input_tokens"] != 16000:
            raise ValueError("frozen token limits changed")
        if cfg["connect_timeout_seconds"] != 10 or cfg["read_timeout_seconds"] != 120:
            raise ValueError("frozen HTTP timeout changed")
        if cfg.get("max_transport_retries") != 1:
            raise ValueError("exactly one transient transport retry is required")
        _positive_number(cfg.get("retry_backoff_seconds"), "retry_backoff_seconds")
        if cfg.get("hard_budget_cny") != 50.0 or cfg.get("planned_budget_cny") != 45.0 \
                or cfg.get("contingency_cny") != 5.0:
            raise ValueError("CNY budget allocation must be 45 + 5 = 50")
        method = self.config.get("method")
        response = cfg.get("response_format")
        if method == "bentham" and response != {"type": "json_object"}:
            raise ValueError("Bentham requires JSON object mode")
        if method == "castro" and response is not None:
            raise ValueError("Castro must use ordinary text response mode")
        if method not in {"bentham", "castro"}:
            raise ValueError("DeepSeek is authorized only for Bentham and Castro")
        for name in ("pricing_snapshot_path", "shared_budget_ledger_path"):
            if not cfg.get(name):
                raise ValueError(f"runtime path required: {name}")

    def _worst_attempt_cost(self):
        return _cost(self.pricing, self.cfg["max_input_tokens"], 0, self.cfg["max_tokens"])[2]

    def _shared_state(self):
        return reconcile_attempts(_load_events(self.shared_path))

    def _ensure_send_allowed(self, attempts_to_reserve):
        if not self.usage_complete:
            raise APIBackendError("usage_incomplete_stop_new_paid_calls")
        if self.identity_mismatch:
            raise ModelIdentityMismatch("model_identity_mismatch_stop")
        if self.requests >= self.cfg["max_requests"]:
            from .backends import BudgetStop
            raise BudgetStop("logical_request_limit")
        if time.monotonic() - self.started >= self.cfg.get("max_seconds", 86400):
            from .backends import BudgetStop
            raise BudgetStop("between_requests_deadline")
        if self.used_tokens + self.cfg["max_input_tokens"] + self.cfg["max_tokens"] > self.cfg["max_total_tokens"]:
            from .backends import BudgetStop
            raise BudgetStop("total_token_reservation_limit")
        projected = (self._shared_state()["conservative_cost_cny"]
                     + attempts_to_reserve * self._worst_attempt_cost())
        if projected > self.cfg["hard_budget_cny"] + 1e-12:
            from .backends import BudgetStop
            raise BudgetStop("hard_budget_cny_pre_send_stop")

    def _event(self, event_type, logical_id, attempt, context, body_hash, **updates):
        now = utc_now()
        event = {
            "event_type": event_type, "run_id": self.run_id,
            "logical_request_id": logical_id, "transport_attempt": attempt,
            "method": self.config["method"], "sample_id": context.get("sample_id"),
            "split": self.config.get("split"), "condition": context.get("condition"),
            "request_messages_hash": body_hash, "context_input_hash": context.get("input_hash") or context.get("task_hash"),
            "prompt_hash": body_hash, "config_hash": digest(self.config),
            "source_hash": (context.get("source_hash") or context.get("input_hash") or context.get("task_hash")),
            "model_requested": self.cfg["model"],
            "model_reported": None, "backend_protocol_version": PROTOCOL_VERSION,
            "request_start_utc": now if event_type.endswith("started") else updates.pop("request_start_utc", None),
            "request_end_utc": now if event_type.endswith("finished") else None,
            "latency_seconds": None, "http_status": None, "api_error_type": None,
            "finish_reason": None, "parse_schema_status": "NOT_STARTED",
            "input_tokens": None, "cached_input_tokens": None, "output_tokens": None,
            "reasoning_tokens": None, "pricing_snapshot_id": self.pricing["pricing_snapshot_id"],
            "provider_currency": self.pricing["pricing_currency"], "provider_cost": None,
            "converted_cost_cny": None, "conservative_cost_cny": None,
            "reserved_cost_cny": self._worst_attempt_cost(),
            "cumulative_budget_upper_bound_cny": None, "usage_complete": False,
            "model_response_success": False,
        }
        event.update(updates)
        return event

    def _append(self, event):
        if (event.get("event_type") == "transport_attempt_finished"
                and event.get("cumulative_budget_upper_bound_cny") is None):
            prior = self._shared_state()["conservative_cost_cny"]
            charged = event.get("conservative_cost_cny")
            event["cumulative_budget_upper_bound_cny"] = prior + (
                charged if charged is not None else event.get("reserved_cost_cny", 0.0))
        payload = canonical_bytes(event).decode("utf-8") + "\n"
        self.log.write(payload)
        self.log.flush()
        self.shared_log.write(payload)
        self.shared_log.flush()

    def _failure(self, event):
        if self.failure_log is None:
            self.failure_log = self.failure_path.open("x", encoding="utf-8", newline="\n")
        self.failure_log.write(canonical_bytes(event).decode("utf-8") + "\n")
        self.failure_log.flush()

    def record_parse_status(self, logical_request_id, status):
        """Append the method parser result without mutating its transport event."""
        saved = self.logical_contexts.get(logical_request_id)
        if saved is None:
            raise ValueError("unknown logical request for parse accounting")
        context, messages_hash, model_reported = saved
        event = self._event(
            "method_parse_finished", logical_request_id, None, context, messages_hash,
            parse_schema_status=status, model_reported=model_reported,
            usage_complete=True, model_response_success=status in {"VALID", "upstream_parsed"})
        self._append(event)

    @staticmethod
    def _usage(response):
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return None
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        cached = usage.get("prompt_cache_hit_tokens", 0)
        if type(prompt) is not int or prompt < 0 or type(completion) is not int or completion < 0:
            return None
        if type(cached) is not int or not 0 <= cached <= prompt:
            return None
        details = usage.get("completion_tokens_details") or {}
        reasoning = details.get("reasoning_tokens", usage.get("reasoning_tokens", 0))
        if type(reasoning) is not int or not 0 <= reasoning <= completion:
            return None
        return prompt, cached, completion, reasoning

    def generate(self, messages, context):
        if not isinstance(messages, list) or not messages:
            raise ValueError("nonempty messages required")
        encoded = canonical_bytes(messages)
        if len(encoded) > self.cfg["max_input_tokens"]:
            from .backends import BudgetStop
            raise BudgetStop("input_too_long_conservative_utf8_bound")
        self._ensure_send_allowed(1 + self.cfg["max_transport_retries"])
        self.requests += 1
        logical_id = digest([self.run_id, self.requests, context.get("sample_id"), context.get("condition")])
        body = {
            "model": self.cfg["model"], "messages": messages, "stream": False,
            "thinking": {"type": "disabled"}, "temperature": 0.0,
            "max_tokens": self.cfg["max_tokens"],
        }
        if self.cfg.get("response_format") is not None:
            body["response_format"] = self.cfg["response_format"]
        body_hash = digest(messages)
        attempts = []
        logical_started = self._event("logical_request_started", logical_id, None, context, body_hash)
        self.logical_contexts[logical_id] = (dict(context), body_hash, None)
        self._append(logical_started)
        final_record = None
        for attempt in range(1, 2 + self.cfg["max_transport_retries"]):
            if attempt > 1:
                self._ensure_send_allowed(1)
            start_utc = utc_now()
            started = self._event("transport_attempt_started", logical_id, attempt, context, body_hash,
                                  request_start_utc=start_utc)
            self._append(started)
            response = None
            finished = None
            transient = False
            try:
                response = self.transport.request_json(
                    "POST", self.cfg["base_url"].rstrip("/") + "/chat/completions",
                    {"Authorization": "Bearer " + self._key, "Content-Type": "application/json",
                     "Accept": "application/json"}, body,
                    self.cfg["connect_timeout_seconds"], self.cfg["read_timeout_seconds"])
                status = response["status"]
                transient = status in RETRIABLE_HTTP
                raw = response["body"].decode("utf-8", errors="replace")
                parsed = None
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    pass
                if not 200 <= status < 300:
                    error_type = f"http_{status}"
                    finished = self._event(
                        "transport_attempt_finished", logical_id, attempt, context, body_hash,
                        request_start_utc=start_utc, latency_seconds=response.get("latency_seconds"),
                        http_status=status, api_error_type=error_type,
                        parse_schema_status="provider_error_response",
                        conservative_cost_cny=self._worst_attempt_cost(), usage_complete=False)
                    raise APIBackendError(error_type)
                if not isinstance(parsed, dict):
                    finished = self._event(
                        "transport_attempt_finished", logical_id, attempt, context, body_hash,
                        request_start_utc=start_utc, latency_seconds=response.get("latency_seconds"),
                        http_status=status, api_error_type="invalid_provider_json",
                        parse_schema_status="invalid_provider_json",
                        conservative_cost_cny=self._worst_attempt_cost(), usage_complete=False)
                    raise APIBackendError("invalid_provider_json")
                choices = parsed.get("choices")
                choice = choices[0] if isinstance(choices, list) and choices else None
                message = choice.get("message") if isinstance(choice, dict) else None
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, str):
                    content = ""
                finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
                model_reported = parsed.get("model")
                usage = self._usage(parsed)
                if usage is None:
                    provider_cost = converted = None
                    conservative = self._worst_attempt_cost()
                    usage_complete = False
                    input_tokens = cached_tokens = output_tokens = reasoning_tokens = None
                else:
                    input_tokens, cached_tokens, output_tokens, reasoning_tokens = usage
                    provider_cost, converted, conservative = _cost(
                        self.pricing, input_tokens, cached_tokens, output_tokens)
                    usage_complete = True
                schema_status = "chat_completion_valid"
                api_error = None
                model_success = True
                if model_reported != self.cfg["model"]:
                    schema_status = "model_identity_mismatch"
                    api_error = "model_identity_mismatch"
                    model_success = False
                elif finish_reason == "length":
                    schema_status = "finish_reason_length"
                elif not content:
                    schema_status = "empty_content"
                finished = self._event(
                    "transport_attempt_finished", logical_id, attempt, context, body_hash,
                    request_start_utc=start_utc, latency_seconds=response.get("latency_seconds"),
                    http_status=status, api_error_type=api_error, finish_reason=finish_reason,
                    parse_schema_status=schema_status, input_tokens=input_tokens,
                    cached_input_tokens=cached_tokens, output_tokens=output_tokens,
                    reasoning_tokens=reasoning_tokens, model_reported=model_reported,
                    provider_cost=provider_cost, converted_cost_cny=converted,
                    conservative_cost_cny=conservative, usage_complete=usage_complete,
                    model_response_success=model_success)
                attempts.append(finished)
                self._append(finished)
                self.usage_complete = self.usage_complete and all(item.get("usage_complete") is True for item in attempts)
                self.used_tokens += ((input_tokens or self.cfg["max_input_tokens"])
                                     + (output_tokens or self.cfg["max_tokens"]))
                status_name = "LENGTH_LIMIT" if finish_reason == "length" else (
                    "EMPTY_RESPONSE" if not content else "COMPLETED")
                final_record = {
                    "call_id": logical_id, "logical_request_id": logical_id,
                    "messages_hash": body_hash, "status": status_name,
                    "model_requested": self.cfg["model"], "model_reported": model_reported,
                    "input_tokens": input_tokens, "cached_input_tokens": cached_tokens,
                    "output_tokens": output_tokens, "reasoning_tokens": reasoning_tokens,
                    "text": content, "attempts": attempts,
                    "latency_seconds": sum(item.get("latency_seconds") or 0 for item in attempts),
                }
                self.logical_contexts[logical_id] = (dict(context), body_hash, model_reported)
                if model_reported != self.cfg["model"]:
                    self.identity_mismatch = True
                    raise ModelIdentityMismatch("model_identity_mismatch_stop")
                break
            except (socket.timeout, TimeoutError, ConnectionError, http.client.HTTPException,
                    ssl.SSLError, OSError) as exc:
                transient = True
                if finished is None:
                    finished = self._event(
                        "transport_attempt_finished", logical_id, attempt, context, body_hash,
                        request_start_utc=start_utc, api_error_type=type(exc).__name__,
                        parse_schema_status="transport_failure", conservative_cost_cny=self._worst_attempt_cost(),
                        usage_complete=False)
            except APIBackendError as exc:
                if finished is None:
                    finished = self._event(
                        "transport_attempt_finished", logical_id, attempt, context, body_hash,
                        request_start_utc=start_utc, api_error_type=type(exc).__name__,
                        parse_schema_status="api_failure", conservative_cost_cny=self._worst_attempt_cost(),
                        usage_complete=False)
                if isinstance(exc, ModelIdentityMismatch):
                    transient = False
            if final_record is not None:
                if self.identity_mismatch:
                    self._failure(finished)
                break
            if not attempts or attempts[-1] is not finished:
                attempts.append(finished)
                self._append(finished)
            self._failure(finished)
            if transient and attempt <= self.cfg["max_transport_retries"]:
                self.sleep_fn(self.cfg["retry_backoff_seconds"])
                continue
            self.usage_complete = False
            self.used_tokens += self.cfg["max_input_tokens"] + self.cfg["max_tokens"]
            final_record = {
                "call_id": logical_id, "logical_request_id": logical_id,
                "messages_hash": body_hash, "status": "METHOD_FAILURE",
                "model_requested": self.cfg["model"], "model_reported": None,
                "input_tokens": None, "cached_input_tokens": None, "output_tokens": None,
                "reasoning_tokens": None, "text": None, "attempts": attempts,
                "latency_seconds": sum(item.get("latency_seconds") or 0 for item in attempts),
            }
            break
        self.records.append(final_record)
        completed = self._event(
            "logical_request_finished", logical_id, None, context, body_hash,
            parse_schema_status=final_record["status"], model_reported=final_record.get("model_reported"),
            usage_complete=all(item.get("usage_complete") is True for item in attempts),
            cumulative_budget_upper_bound_cny=self._shared_state()["conservative_cost_cny"])
        self._append(completed)
        if final_record["status"] == "METHOD_FAILURE":
            raise APIBackendError("api_request_failed_no_fallback")
        if self.identity_mismatch:
            raise ModelIdentityMismatch("model_identity_mismatch_stop")
        return final_record["text"], final_record

    def close(self):
        state = self._shared_state()
        state.update({
            "hard_budget_cny": self.cfg["hard_budget_cny"],
            "planned_budget_cny": self.cfg["planned_budget_cny"],
            "contingency_cny": self.cfg["contingency_cny"],
            "remaining_budget_cny": max(self.cfg["hard_budget_cny"] - state["conservative_cost_cny"], 0.0),
            "stopped_by_budget": state["conservative_cost_cny"] >= self.cfg["hard_budget_cny"],
            "reasoning_tokens_already_in_output_tokens": True,
            "shared_ledger_sha256": None,
        })
        self.log.flush()
        self.shared_log.flush()
        state["shared_ledger_sha256"] = file_hash(self.shared_path)
        write_json(self.call_path.parent / "api_budget_summary.json", state)
        self.log.close()
        self.shared_log.close()
        if self.failure_log is not None:
            self.failure_log.close()


def preflight_models(config, output, *, enabled, transport=None, environ=None):
    """Run direct TLS/authenticated GET /models without a chat completion."""
    from .artifacts import new_directory
    if not enabled:
        raise ValueError("API preflight requires --allow-model-execution")
    cfg = config.get("backend")
    if not isinstance(cfg, dict) or cfg.get("type") != "deepseek_chat_api":
        raise ValueError("DeepSeek backend configuration required")
    environ = os.environ if environ is None else environ
    direct = validate_direct_environment(cfg["base_url"], environ)
    key, key_name = _read_key(cfg, environ)
    root = new_directory(output)
    began = utc_now()
    try:
        resolved = sorted({item[4][0] for item in socket.getaddrinfo("api.deepseek.com", 443,
                                                                    type=socket.SOCK_STREAM)})
        result = (DirectHTTPTransport() if transport is None else transport).request_json(
            "GET", cfg["base_url"].rstrip("/") + "/models",
            {"Authorization": "Bearer " + key, "Accept": "application/json"}, None,
            cfg["connect_timeout_seconds"], cfg["read_timeout_seconds"])
        remote_ip = result.get("remote_ip")
        if not remote_ip or ipaddress.ip_address(remote_ip).is_loopback:
            raise APIBackendError("remote IP is missing or points to loopback")
        payload = json.loads(result["body"].decode("utf-8"))
        models = sorted(item.get("id") for item in payload.get("data", []) if isinstance(item, dict))
        if result["status"] != 200:
            raise APIBackendError(f"GET /models returned HTTP {result['status']}")
        if cfg["model"] not in models:
            raise ModelIdentityMismatch("deepseek-flash absent from GET /models")
        identity = {
            "schema_version": "deepseek-model-preflight-v1", "started_at_utc": began,
            "completed_at_utc": utc_now(), "base_url": cfg["base_url"],
            "model_requested": cfg["model"], "available_models": models,
            "api_key_environment": key_name, "api_key_recorded": False,
            "dns_addresses": resolved, "remote_ip": remote_ip,
            "remote_ip_loopback": False, "tls_verified": result.get("tls_verified") is True,
            "http_status": result["status"], **direct,
        }
        write_json(root / "api_identity.json", identity)
        return identity
    except Exception as exc:
        write_json(root / "preflight_failure.json", {
            "schema_version": "deepseek-model-preflight-failure-v1",
            "started_at_utc": began, "failed_at_utc": utc_now(),
            "error": _safe_error(exc, key), "api_key_recorded": False,
        })
        raise
