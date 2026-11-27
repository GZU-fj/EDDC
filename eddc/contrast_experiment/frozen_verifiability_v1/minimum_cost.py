"""All-attempt accounting; missing usage never becomes zero cost."""
from .artifacts import file_hash, read_jsonl
from .minimum_io import terminal_calls
from .scoring import measure


def sum_known(rows, key):
    values = [r.get(key) for r in rows]
    known = [v for v in values if type(v) in (int, float)]
    return {"status": "VALID" if len(known) == len(values) else "NOT_MEASURED",
            "value": sum(known) if len(known) == len(values) else None,
            "known_subtotal": sum(known), "measured_events": len(known), "all_events": len(rows)}


def api_attempts(events):
    attempts = {}
    for event in events:
        if event.get("event_type") not in {"transport_attempt_started", "transport_attempt_finished"}:
            continue
        key = (event["run_id"], event["logical_request_id"], event["transport_attempt"])
        previous = attempts.get(key)
        if previous and previous["event_type"] == "transport_attempt_finished":
            if event["event_type"] == "transport_attempt_finished" and event != previous:
                raise ValueError("conflicting attempt terminal records")
            continue
        attempts[key] = event
    return list(attempts.values())


def cost_report(root, assigned, applicable, completed):
    api = root / "raw/api_request_ledger.jsonl"
    local = root / "raw/calls.jsonl"
    if api.exists():
        rows = api_attempts(read_jsonl(api))
        total = {"backend": "api", "ledger_sha256": file_hash(api), "attempts": len(rows),
                 "logical_requests": len({(r["run_id"], r["logical_request_id"]) for r in rows}),
                 "unfinished_attempts": sum(r["event_type"] != "transport_attempt_finished" for r in rows),
                 "failed_attempts": sum(r.get("model_response_success") is not True for r in rows),
                 "totals": {k: sum_known(rows, k) for k in ("input_tokens", "output_tokens", "latency_seconds",
                     "converted_cost_cny", "conservative_cost_cny")},
                 "estimate_is_not_actual_bill": True}
    elif local.exists():
        rows = terminal_calls(root)
        total = {"backend": "local_model", "ledger_sha256": file_hash(local), "inference_calls": len(rows),
                 "unfinished_calls": sum(r["status"] == "STARTED" for r in rows),
                 "failed_calls": sum(r["status"] not in {"STARTED", "COMPLETED"} for r in rows),
                 "totals": {k: sum_known(rows, k) for k in ("input_tokens", "output_tokens", "latency_seconds")},
                 "hardware_time": "NOT_MEASURED", "compute_cost_is_not_zero": True}
    else:
        return {"status": "NOT_MEASURED", "reason": "generation_attempt_ledger_not_available",
                "additional_generation_calls_for_rescoring": 0}
    total["means"] = {scope: {k: measure(v["value"], n, f"{k}_per_{scope}", missing=v["status"] != "VALID")
        for k,v in total["totals"].items()} for scope,n in (("assigned",assigned),("applicable",applicable),("completed",completed))}
    return total
