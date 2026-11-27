"""Offline response diagnostics. Never repair content or serialize exception text."""
import hashlib
import json
import socket
import ssl

NOT_RECORDED = "NOT_RECORDED"
DIAGNOSTIC_VERSION = "response-diagnostics-v2.1"


def field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def content_diagnostics(content, present=True, finish_reason=NOT_RECORDED):
    is_text = isinstance(content, str)
    parsed = None
    error = None
    try:
        if not is_text:
            raise TypeError("content_not_text")
        parsed = json.loads(content)
        parse_status = "PARSED"
    except (ValueError, TypeError) as exc:
        parse_status, error = "FAILED_JSON", type(exc).__name__
    return {"diagnostic_version": DIAGNOSTIC_VERSION,
            "content_present": present, "content_type": type(content).__name__ if present else NOT_RECORDED,
            "content_length": len(content) if is_text else None,
            "content_utf8_bytes": len(content.encode("utf-8")) if is_text else None,
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest() if is_text else None,
            "finish_reason": finish_reason, "failure_category": classify_content(content, finish_reason),
            "json_parse_status": parse_status, "json_parse_error_type": error,
            "json_root_type": type(parsed).__name__ if parse_status == "PARSED" else None,
            "schema_validation_status": "NOT_EVALUATED"}


def response_diagnostics(response):
    choices = field(response, "choices") or []
    choice = choices[0] if choices else {}
    message = field(choice, "message") or {}
    marker = object()
    content = field(message, "content", marker)
    out = content_diagnostics(None if content is marker else content, content is not marker,
                              field(choice, "finish_reason", NOT_RECORDED))
    reasoning = {}
    for name in ("reasoning_content", "reasoning"):
        value = field(message, name, marker)
        reasoning[name] = {"present": value is not marker,
                           "length": len(value) if isinstance(value, str) else None,
                           "type": type(value).__name__ if value is not marker else NOT_RECORDED}
    usage = field(response, "usage")
    details = field(usage, "completion_tokens_details") or field(usage, "output_tokens_details")
    out.update(response_received=True, reasoning_fields=reasoning,
               reasoning_tokens=field(details, "reasoning_tokens", field(usage, "reasoning_tokens")))
    return out


def classify_content(raw, finish_reason=None):
    if finish_reason == "length":
        return "OUTPUT_TOKEN_LIMIT"
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "EMPTY_CONTENT"
    try:
        json.loads(raw)
    except (ValueError, TypeError):
        return "NON_JSON"
    return "JSON_PARSED"


def correction_instruction(category):
    reason = {"EMPTY_CONTENT": "Your preceding response had no usable content. Return the JSON in message content.",
              "NON_JSON": "Your preceding response was not complete valid JSON. Generate a fresh complete JSON object.",
              "OUTPUT_TOKEN_LIMIT": "Your preceding response was confirmed truncated (finish_reason=length). Return a shorter complete JSON object within the same output budget.",
              "SCHEMA_INVALID": "Your preceding JSON did not satisfy the explanation schema."}.get(category, "Return valid explanation JSON.")
    return (reason + ' Required fields: evidence_unit_ids (list of existing IDs), claims (list of objects with unit_id and proposition), explanation_text (string). '
            "Use concise explanations and cite existing common evidence IDs. All supplied common evidence remains available; there is no new citation-count limit. "
            "Do not copy the input, full observations, graph, or evidence objects. Do not change historical y or recommend actions. Return JSON only.")


def exception_diagnostics(exc):
    chain, seen, current, stages = [], set(), exc, []
    while current is not None and id(current) not in seen and len(chain) < 8:
        seen.add(id(current))
        name = type(current).__name__
        number = getattr(current, "errno", None)
        chain.append({"exception_type": name, "module": type(current).__module__,
                      "errno": number if isinstance(number, int) else None,
                      "relation": "root" if current is exc else relation})
        if isinstance(current, socket.gaierror): stages.append("DNS")
        elif isinstance(current, ssl.SSLError): stages.append("TLS")
        elif name == "ProxyError": stages.append("PROXY")
        elif name in {"ConnectTimeout", "ConnectError", "ConnectionRefusedError"}: stages.append("CONNECT")
        elif name == "ReadTimeout": stages.append("READ")
        relation = "cause" if current.__cause__ is not None else "context"
        current = current.__cause__ if current.__cause__ is not None else (None if current.__suppress_context__ else current.__context__)
    return {"diagnostic_version": DIAGNOSTIC_VERSION, "response_received": False,
            "exception_type": type(exc).__name__, "exception_chain": chain,
            "failure_stage": stages[-1] if stages else NOT_RECORDED,
            "cause_chain_status": "RECORDED" if len(chain) > 1 else NOT_RECORDED,
            "exception_message": "REDACTED", "reasoning_tokens": None,
            **content_diagnostics(None, False), "json_parse_status": "NOT_ATTEMPTED_NO_RESPONSE"}


def safe_error(value):
    """Keep only a category/type prefix; never persist backend-provided messages."""
    if value is None:
        return None
    import re
    parts = str(value).split(":")
    safe = [p.strip() for p in parts[:2] if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", p.strip())]
    return ":".join(safe) if safe else "ERROR_DETAIL_REDACTED"


def sanitize_errors(value):
    if isinstance(value, dict):
        return {k: safe_error(v) if k in {"exception", "parse_error", "first_parse_error", "final_parse_error", "fallback_reason"} and isinstance(v, str)
                else sanitize_errors(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_errors(v) for v in value]
    return value
