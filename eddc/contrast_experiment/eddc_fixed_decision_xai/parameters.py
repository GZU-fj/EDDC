"""Resolve offline generation policy from the protected online configuration."""
import copy
import json
from pathlib import Path
from urllib.parse import urlsplit

ONLINE_CONFIG = Path("eddc/configs/deepseek_api_v1_2_1.yml")
PARAMETER_RULE = "posthoc-inherit-eddc-audit-v2.1"


def effective_parameters(root=None, online=None):
    from .core import canonical_hash
    if online is None:
        import yaml
        root = Path(root) if root else Path(__file__).resolve().parents[3]
        online = yaml.safe_load((root / ONLINE_CONFIG).read_text(encoding="utf-8"))
    config = copy.deepcopy(online["backend"])
    if config["type"] != "openai_compatible":
        raise ValueError("unsupported configured backend type; offline adapter required")
    parsed = urlsplit(config["base_url"])
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("backend URL must be credential-free HTTPS without query or fragment")
    extra = copy.deepcopy(config.get("extra_generate_kwargs") or {})
    def check(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if any(term in key.lower() for term in ("api_key", "authorization", "password", "secret", "header", "credential")):
                    raise ValueError("credential-bearing generation config is forbidden")
                check(child)
        elif isinstance(value, list):
            for child in value: check(child)
    check(extra)
    # Do not allow extra kwargs to silently defeat the recorded parameters/bounds.
    if set(extra) & {"model", "messages", "temperature", "max_tokens", "max_completion_tokens", "response_format"}:
        raise ValueError("conflicting extra generation kwargs")
    if set(extra.get("extra_body") or {}) & {"model", "messages", "temperature", "max_tokens", "max_completion_tokens", "response_format"}:
        raise ValueError("conflicting extra_body generation kwargs")
    global_cap = config["max_tokens"]
    audit_cap = (config.get("stage_max_tokens") or {}).get("audit")
    if audit_cap is None:
        audit_cap = global_cap
    for cap in (global_cap, audit_cap):
        if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
            raise ValueError("explicit positive EDDC completion cap required")
    common = {"backend_type": config["type"], "model": config["model"], "base_url": config["base_url"],
              "temperature": config.get("temperature"), "response_format": copy.deepcopy(config.get("response_format")),
              "flatten_messages_for_api": bool(config.get("flatten_messages_for_api", False)),
              "extra_generate_kwargs": extra}
    result = {"rule_version": PARAMETER_RULE, "eddc_global": {**common, "max_tokens": global_cap},
              "eddc_audit": {**copy.deepcopy(common), "max_tokens": audit_cap},
              "posthoc": {**copy.deepcopy(common), "max_tokens": audit_cap},
              "posthoc_cap_source": "backend.stage_max_tokens.audit" if (config.get("stage_max_tokens") or {}).get("audit") is not None else "backend.max_tokens",
              "sdk_max_retries": 0, "transport_timeout_sec": 30.0,
              "preflight_completion_tokens": 64, "preflight_max_api_attempts": 2}
    result["effective_parameters_hash"] = canonical_hash(result)
    return result


def make_backend(config, client, byte_limit):
    """Injectable client permits exact SDK-kwargs tests without credentials."""
    from eddc.backends import OpenAICompatibleBackend
    from .runner import PromptBoundBackend
    return PromptBoundBackend(OpenAICompatibleBackend(
        model_name=config["model"], client=client, temperature=config["temperature"],
        max_tokens=config["max_tokens"], response_format=copy.deepcopy(config["response_format"]),
        flatten_messages_for_api=config["flatten_messages_for_api"],
        **copy.deepcopy(config["extra_generate_kwargs"])), byte_limit)


def real_factories(root, protocol):
    """Server-only boundary. Local verifier forbids entry and injects fake SDKs."""
    import os
    from openai import OpenAI
    from eddc import EDDCPipeline
    parameters = effective_parameters(root)
    credential = os.environ.get(protocol["credential_env"])
    if not credential:
        raise RuntimeError("CREDENTIAL_VARIABLE_ABSENT")

    def backend(key):
        config = parameters[key]
        client = OpenAI(api_key=credential, base_url=config["base_url"], max_retries=0,
                        timeout=parameters["transport_timeout_sec"])
        return make_backend(config, client, protocol["prompt_utf8_byte_limit"])

    def pipeline_factory(trace_callback):
        pipeline = EDDCPipeline.from_config(root / ONLINE_CONFIG, llm_backend=backend("eddc_global"),
                    step_backends={"audit": backend("eddc_audit")}, requested_backend_mode="config")
        pipeline.set_trace_callback(trace_callback)
        return pipeline
    return pipeline_factory, lambda: backend("posthoc")


def request_summary(kwargs):
    """Only allowlisted actual request parameters, never messages/headers."""
    from .core import canonical_hash
    summary = {k: copy.deepcopy(kwargs[k]) for k in ("model", "temperature", "max_tokens", "response_format") if k in kwargs}
    # Include thinking only, never an arbitrary provider body.
    if isinstance(kwargs.get("extra_body"), dict) and "thinking" in kwargs["extra_body"]:
        summary["thinking"] = copy.deepcopy(kwargs["extra_body"]["thinking"])
    return {"request_parameters": summary, "request_parameters_hash": canonical_hash(summary)}
