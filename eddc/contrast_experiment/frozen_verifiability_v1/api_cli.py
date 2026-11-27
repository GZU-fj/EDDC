"""CLI option helpers for the versioned DeepSeek backend."""
from pathlib import Path


def add_api_options(parser):
    parser.add_argument("--backend-type", choices=("local_files", "deepseek_chat_api"))
    parser.add_argument("--base-url")
    parser.add_argument("--api-model")
    parser.add_argument("--api-key-env")
    parser.add_argument("--thinking", choices=("disabled",))
    parser.add_argument("--response-format", choices=("json_object", "text"))
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--connect-timeout", type=float)
    parser.add_argument("--read-timeout", type=float)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--max-budget-cny", type=float)
    parser.add_argument("--max-transport-retries", type=int)
    parser.add_argument("--retry-backoff-seconds", type=float)
    parser.add_argument("--pricing-snapshot", type=Path)
    parser.add_argument("--shared-budget-ledger", type=Path)


def apply_api_options(config, args):
    backend = dict(config.get("backend") or {})
    mapping = {
        "backend_type": "type", "base_url": "base_url", "api_model": "model",
        "api_key_env": "api_key_env", "max_input_tokens": "max_input_tokens",
        "max_tokens": "max_tokens", "connect_timeout": "connect_timeout_seconds",
        "read_timeout": "read_timeout_seconds", "max_requests": "max_requests",
        "max_total_tokens": "max_total_tokens", "max_budget_cny": "hard_budget_cny",
        "max_transport_retries": "max_transport_retries",
        "retry_backoff_seconds": "retry_backoff_seconds",
    }
    for argument, key in mapping.items():
        value = getattr(args, argument, None)
        if value is not None:
            backend[key] = value
    if getattr(args, "thinking", None) is not None:
        backend["thinking"] = {"type": args.thinking}
    if getattr(args, "response_format", None) is not None:
        backend["response_format"] = ({"type": "json_object"}
                                      if args.response_format == "json_object" else None)
    for argument, key in (("pricing_snapshot", "pricing_snapshot_path"),
                          ("shared_budget_ledger", "shared_budget_ledger_path")):
        value = getattr(args, argument, None)
        if value is not None:
            backend[key] = str(value.resolve())
    if backend:
        config["backend"] = backend
