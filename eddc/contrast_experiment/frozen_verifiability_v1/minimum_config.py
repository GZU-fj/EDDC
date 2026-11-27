"""Freeze resource choices explicitly before using a minimum-protocol template."""
import argparse
import json
import math
from pathlib import Path


def validate_resources(config):
    if config.get("minimum_protocol") != "native-facts-v2.0" or config.get("resource_status") != "FROZEN":
        raise ValueError("minimum configuration resource parameters are PENDING; freeze after development review")
    if config.get("method") not in {"castro", "hammar"} or config.get("split") not in {"dev", "evaluation"}:
        raise ValueError("minimum generation only supports native Castro/Hammar dev/evaluation")
    if config.get("max_retries") != 0:
        raise ValueError("schema retries fixed to zero; do not pick the best generation")
    maximum = 10 if config["split"] == "dev" else 100
    if type(config.get("max_records")) is not int or not 1 <= config["max_records"] <= maximum:
        raise ValueError("invalid minimum source limit")
    backend = config.get("backend") or {}
    if backend.get("type") == "deepseek_chat_api":
        if config["method"] != "castro":
            raise ValueError("Hammar must retain the local fine-tuned model")
        required = ("max_input_tokens", "max_tokens", "max_requests", "max_total_tokens", "max_seconds", "connect_timeout_seconds", "read_timeout_seconds", "hard_budget_cny")
        values = backend
        if not backend.get("pricing_snapshot_path") or not backend.get("shared_budget_ledger_path"):
            raise ValueError("pricing snapshot and shared ledger paths must be frozen")
        if type(backend.get("max_transport_retries")) is not int or backend["max_transport_retries"] < 0:
            raise ValueError("transport retry bound required")
    else:
        required = ("max_input_tokens", "max_new_tokens", "max_requests", "max_total_tokens", "max_seconds")
        values = config
        if not config.get("model_path"):
            raise ValueError("local model path required")
    if any(type(values.get(k)) not in (int,float) or not math.isfinite(values[k]) or values[k] <= 0 for k in required):
        raise ValueError("positive frozen resource parameters required")
    if any(type(values.get(k)) is not int for k in required if k in {
            "max_input_tokens", "max_tokens", "max_new_tokens", "max_requests", "max_total_tokens"}):
        raise ValueError("request/token resource caps must be integers")
    if values["max_requests"] < config["max_records"]:
        raise ValueError("request budget cannot cover one request per assigned record")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    validate_resources(json.loads(args.config.read_text(encoding="utf-8")))
    print("RESOURCE_CONFIG_VALID_ONLY; no model, API or file writes")


if __name__ == "__main__":
    main()
