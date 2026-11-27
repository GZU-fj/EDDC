"""Offline-owned transport instrumentation; never logs credentials or headers."""
import time
from .response_diagnostics import response_diagnostics, exception_diagnostics

ERROR_RULE_VERSION = "backend-error-rules-v2.1"
CONNECTION_MARKERS = ("connection", "connecterror", "connecttimeout", "timeout", "timed out", "dns", "gaierror", "tcp", "tls", "ssl", "networkerror")


def connection_error(value):
    return any(marker in str(value).lower() for marker in CONNECTION_MARKERS)


def classify_failure(value, response_received=False):
    text = str(value).lower()
    if connection_error(value) or any(x in text for x in ("backend_error", "http", "apistatuserror", "authenticationerror", "ratelimiterror", "sdk")):
        return "FAILED_BACKEND"
    return "FAILED_SCHEMA" if response_received else "FAILED_BACKEND"


def usage_values(metadata, response_received=True):
    usage = metadata.get("usage") or {}
    prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
    completion = usage.get("completion_tokens", usage.get("output_tokens"))
    recorded = prompt is not None and completion is not None
    cache = usage.get("prompt_cache_hit_tokens", (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    return {"prompt_tokens": prompt if response_received else 0,
            "completion_tokens": completion if response_received else 0,
            "cache_hit_tokens": cache, "response_received": response_received,
            "usage_status": "RECORDED" if recorded else ("USAGE_NOT_RECORDED" if response_received else "NO_RESPONSE")}


def instrument_transport(backend, ledger):
    """Wrap only this offline instance's SDK create; capture compatibility retries too."""
    client = getattr(backend, "client", None)
    if client is None:
        return False
    completions = client.chat.completions
    if getattr(completions, "_offline_ledger", None) is ledger:
        return True
    original = completions.create

    def create(**kwargs):
        from .parameters import request_summary
        request = request_summary(kwargs)
        started = time.perf_counter()
        try:
            response = original(**kwargs)
        except Exception as exc:
            ledger.transport_finish({}, False, time.perf_counter() - started, type(exc).__name__, {**exception_diagnostics(exc), **request})
            raise
        usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
        if hasattr(usage, "model_dump"): usage = usage.model_dump()
        if usage is not None and not isinstance(usage, dict):
            usage = {k: getattr(usage, k, None) for k in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens")}
        ledger.transport_finish({"usage": usage or {}}, True, time.perf_counter() - started, diagnostics={**response_diagnostics(response), **request})
        return response
    completions.create = create
    completions._offline_ledger = ledger
    return True


def summarize_attempts(rows):
    from collections import Counter
    started = [r for r in rows if r.get("event") == "api_attempt_started"]
    done = [r for r in rows if r.get("event") == "api_usage"]
    missing = sum(r.get("usage_status") == "USAGE_NOT_RECORDED" for r in done)
    unfinished = sorted({r["global_api_attempt"] for r in started} - {r.get("global_api_attempt") for r in done})
    prompt = sum(r.get("prompt_tokens") or 0 for r in done)
    completion = sum(r.get("completion_tokens") or 0 for r in done)
    duplicates = {kind: sorted(k for k,v in Counter(r.get("global_api_attempt") for r in group).items() if v > 1)
                  for kind, group in (("started", started), ("finished", done))}
    foreign = sorted({r.get("global_api_attempt") for r in done} - {r["global_api_attempt"] for r in started})
    logical = [r for r in rows if r.get("event") == "logical_call_started"]
    logical_ids = [r.get("logical_call_id") for r in logical]
    identity_errors = []
    # Historical v2 rows lack these fields; their reconstruction belongs to a separate audit.
    if any(r.get("logical_call_id") for r in started):
        if len(logical_ids) != len(set(logical_ids)) or None in logical_ids:
            identity_errors.append("invalid_logical_call_ids")
        starts = {r["global_api_attempt"]: r for r in started}
        for row in started:
            if row.get("logical_call_id") not in logical_ids or row.get("schema_attempt") not in (1, 2) or row.get("transport_attempt") not in (1, 2):
                identity_errors.append("invalid_attempt_identity:" + str(row.get("global_api_attempt")))
        for row in done:
            other = starts.get(row.get("global_api_attempt"), {})
            if any(row.get(k) != other.get(k) for k in ("logical_call_id", "schema_attempt", "transport_attempt", "trial_id")):
                identity_errors.append("usage_identity_mismatch:" + str(row.get("global_api_attempt")))
    return {"api_attempts": len(started), "logical_calls": len([r for r in rows if r.get("event") == "logical_call_started"]),
            "retries": sum(bool(r.get("retry")) for r in started),
            "schema_retries": sum(bool(r.get("schema_retry")) for r in started),
            "transport_retries": sum(bool(r.get("transport_retry")) for r in started),
            "reasoning_tokens_recorded": sum(r.get("reasoning_tokens") or 0 for r in done),
            "reasoning_tokens_missing_attempts": sum(r.get("response_received") and r.get("reasoning_tokens") is None for r in done), "recorded_prompt_tokens": prompt,
            "recorded_completion_tokens": completion, "prompt_tokens": None if missing or unfinished else prompt,
            "completion_tokens": None if missing or unfinished else completion,
            "cache_hit_tokens_recorded": sum(r.get("cache_hit_tokens") or 0 for r in done),
            "cache_hit_tokens_missing_attempts": sum(r.get("response_received") and r.get("cache_hit_tokens") is None for r in done),
            "latency_sec": sum(r.get("latency_sec") or 0 for r in done),
            "responses_received": sum(bool(r.get("response_received")) for r in done),
            "usage_missing_attempts": missing, "unfinished_attempts": unfinished,
            "duplicate_attempt_ids": duplicates, "foreign_attempt_ids": foreign,
            "usage_status": "USAGE_NOT_RECORDED" if missing or unfinished else "RECORDED",
            "estimated_cost_usd_recorded_usage": (prompt * 0.44 + completion * 1.32) / 1_000_000,
            "cost_basis": "frozen protocol peak cache-miss estimate; incomplete if usage missing",
            "billing_status": "BILLING_UNVERIFIABLE", "identity_errors": identity_errors}
