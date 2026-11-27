"""Absolute-CNY-only accounting for offline-main v2.4 runs.

No prior v2.4 run, usage-completeness bit, stage attempt count, token count, or
implementation identity can stop a call.  The sole execution boundary is the
user's 50 CNY ceiling, including 4.18941248 CNY already committed by the prior exploratory profile.
"""
from __future__ import annotations

import copy
import fcntl
import math
import time
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

from eddc_fixed_decision_xai import runner as old
from eddc_fixed_decision_xai.response_diagnostics import sanitize_errors
from eddc_fixed_decision_xai.telemetry import connection_error, usage_values

from .common import PREFIX, ROOT, VERSION, WARNING, core, digest, guard, load, read_objects

POLICY = {
    "schema_version": "eddc-action-endpoint-xai-cny-budget-policy-v2.4",
    "execution_profile": "offline-main",
    "user_ceiling_cny": 50.0,
    "prior_profile_reservation_cny": 4.18941248,
    "available_for_offline_main_calls_cny": 45.81058752,
    "fx_guard_cny_per_usd": 8.0,
    "prompt_framing_allowance_bytes": 1024,
    "peak_cache_miss_input_usd_per_million": 0.44,
    "peak_output_usd_per_million": 1.32,
    "pricing_model_alias": "deepseek-v4-flash",
    "pricing_model_snapshot": "DeepSeek-V4-Flash-0731",
    "pricing_snapshot_utc_date": "2026-09-09",
    "reservation_policy": "PEAK_CACHE_MISS_EXACT_REQUEST_PARAMETERS",
    "missing_usage_charge": "MAX_COMPLETION_RESERVATION",
    "warning": WARNING,
}
POLICY_HASH = digest(POLICY)
MONETARY_EVENT_SCHEMA = "eddc-action-endpoint-xai-budget-event-v2.4"
LOCK_RELATIVE = PREFIX / ".eddc_action_endpoint_xai_v2_4_offline_main_budget.lock"
_LEDGER_TOTAL_CACHE: dict[
    Path, tuple[tuple[int, int, int, int], tuple[int, Decimal, int, int]]
] = {}


def _plain_nonnegative_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _money(value: Decimal | float | int | str) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.000000001")))


def reserved_cost_cny(prompt_utf8_bytes: int, max_completion_tokens: int) -> float:
    if not _plain_nonnegative_int(prompt_utf8_bytes):
        raise ValueError("PROMPT_UTF8_BYTES_INVALID")
    if not _plain_nonnegative_int(max_completion_tokens):
        raise ValueError("MAX_COMPLETION_TOKENS_INVALID")
    prompt_bound = prompt_utf8_bytes + POLICY["prompt_framing_allowance_bytes"]
    usd = (
        Decimal(prompt_bound)
        * Decimal(str(POLICY["peak_cache_miss_input_usd_per_million"]))
        + Decimal(max_completion_tokens)
        * Decimal(str(POLICY["peak_output_usd_per_million"]))
    ) / Decimal(1_000_000)
    return _money(usd * Decimal(str(POLICY["fx_guard_cny_per_usd"])))


def conservative_combined_cost_cny(reserved_tokens: int) -> float:
    if not _plain_nonnegative_int(reserved_tokens):
        raise ValueError("RESERVED_TOKENS_INVALID")
    usd = (
        Decimal(reserved_tokens)
        * Decimal(str(POLICY["peak_output_usd_per_million"]))
        / Decimal(1_000_000)
    )
    return _money(usd * Decimal(str(POLICY["fx_guard_cny_per_usd"])))


def actual_cost_cny(prompt_tokens: int, completion_tokens: int) -> float:
    if not _plain_nonnegative_int(prompt_tokens) or not _plain_nonnegative_int(completion_tokens):
        raise ValueError("RECORDED_USAGE_INVALID")
    usd = (
        Decimal(prompt_tokens)
        * Decimal(str(POLICY["peak_cache_miss_input_usd_per_million"]))
        + Decimal(completion_tokens)
        * Decimal(str(POLICY["peak_output_usd_per_million"]))
    ) / Decimal(1_000_000)
    return _money(usd * Decimal(str(POLICY["fx_guard_cny_per_usd"])))


def _event_hash(row: Mapping[str, Any]) -> str:
    return digest({key: copy.deepcopy(value) for key, value in row.items() if key != "event_hash"})


def _budget_files(root: Path) -> list[Path]:
    prefix = Path(root).resolve() / PREFIX
    if not prefix.is_dir():
        return []
    found = []
    for directory in prefix.iterdir():
        if not directory.is_dir() or "_v2_4_offline_main_" not in directory.name:
            continue
        path = directory / "budget_events.jsonl"
        if path.exists():
            if path.is_symlink() or not path.is_file():
                raise ValueError("BUDGET_LEDGER_REGULAR_FILE_REQUIRED")
            found.append(path)
    return sorted(found)


def _ledger_signature(path: Path) -> tuple[int, int, int, int]:
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _committed_from_events(
    path: Path, *, force: bool = False
) -> tuple[int, Decimal, int, int]:
    path = Path(path).resolve()
    signature = _ledger_signature(path)
    cached = _LEDGER_TOTAL_CACHE.get(path)
    if not force and cached is not None and cached[0] == signature:
        return cached[1]
    events = read_objects(path)
    reservations = {}
    settlements = {}
    for row in events:
        if row.get("event_hash") != _event_hash(row):
            raise ValueError("BUDGET_EVENT_HASH_MISMATCH")
        key = row.get("attempt_key")
        if row.get("event") == "budget_reservation":
            reservations[key] = row
        elif row.get("event") == "budget_settlement":
            settlements[key] = row
        else:
            raise ValueError("BUDGET_EVENT_TYPE_INVALID")
    cost = Decimal("0")
    tokens = 0
    unknown = 0
    for key, reservation in reservations.items():
        settlement = settlements.get(key)
        if settlement is None:
            cost += Decimal(str(reservation["reserved_cost_cny"]))
            tokens += int(reservation["reserved_tokens"])
            unknown += 1
        else:
            cost += Decimal(str(settlement["committed_cost_cny"]))
            tokens += int(settlement["committed_tokens"])
            unknown += int(settlement.get("usage_status") == "UNKNOWN")
    result = len(reservations), cost, tokens, unknown
    _LEDGER_TOTAL_CACHE[path] = (signature, result)
    return result


def audit_global_budget(root: Path = ROOT, *, force: bool = False) -> dict:
    sources = []
    attempts = tokens = unknown = 0
    new_cost = Decimal("0")
    for path in _budget_files(root):
        count, cost, used_tokens, missing = _committed_from_events(path, force=force)
        attempts += count
        tokens += used_tokens
        unknown += missing
        new_cost += cost
        sources.append({
            "path": path.relative_to(Path(root).resolve()).as_posix(),
            "api_attempts": count,
            "estimated_cost_cny": _money(cost),
            "accounted_tokens": used_tokens,
            "unknown_usage_attempts": missing,
            "sha256": core.sha256_file(path),
        })
    legacy = Decimal(str(POLICY["prior_profile_reservation_cny"]))
    ceiling = Decimal(str(POLICY["user_ceiling_cny"]))
    total = legacy + new_cost
    return {
        "schema_version": "eddc-action-endpoint-xai-global-budget-v2.4",
        "execution_profile": "offline-main",
        "prior_profile_reservation_cny": _money(legacy),
        "offline_main_estimated_cost_cny": _money(new_cost),
        "total_estimated_cost_cny": _money(total),
        "remaining_cny": _money(max(Decimal("0"), ceiling - total)),
        "api_attempts": attempts,
        "accounted_tokens_descriptive_only": tokens,
        "unknown_usage_attempts": unknown,
        "usage_complete": unknown == 0,
        "within_cny_cap": total <= ceiling,
        "stage_attempt_caps": None,
        "global_token_cap": None,
        "implementation_identity_limit": None,
        "sources": sources,
        "policy": copy.deepcopy(POLICY),
        "policy_hash": POLICY_HASH,
        "formal_allowed": True,
        "warning": WARNING,
    }


def authorize_stage(stage: str, requested_attempts=None, requested_tokens=None, identity=None, root: Path = ROOT) -> dict:
    if stage not in ("endpoint-exploratory", "panel-main100"):
        raise ValueError("UNRESTRICTED_EXECUTION_MODE_REQUIRED")
    # Stage startup always verifies every budget event and hash from disk.
    before = audit_global_budget(root, force=True)
    return {
        "schema_version": "eddc-action-endpoint-xai-stage-authorization-v2.4",
        "execution_profile": "offline-main",
        "stage": stage,
        "policy": copy.deepcopy(POLICY),
        "policy_hash": POLICY_HASH,
        "used_before": before,
        "authorized_this_run": {
            "api_attempts": None,
            "total_tokens": None,
            "only_boundary": "ABSOLUTE_50_CNY",
        },
        "formal_allowed": True,
        "warning": WARNING,
    }


@contextmanager
def _locked(root: Path):
    lock_path = Path(root).resolve() / LOCK_RELATIVE
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class CostBudget:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root).resolve()
        self._signature = None
        self._total = Decimal("0")
        self._refresh(force=True)

    def _files_signature(self):
        return tuple(
            (path, _ledger_signature(path)) for path in _budget_files(self.root)
        )

    def _refresh(self, *, force: bool = False) -> None:
        signature = self._files_signature()
        if not force and signature == self._signature:
            return
        total = Decimal(str(POLICY["prior_profile_reservation_cny"]))
        for path, _ in signature:
            total += _committed_from_events(path, force=force)[1]
        self._total = total
        self._signature = signature

    def note_write(self) -> None:
        self._signature = self._files_signature()

    def settle(self, reserved_cost: float, committed_cost: float) -> None:
        self._total += Decimal(str(committed_cost)) - Decimal(str(reserved_cost))

    def snapshot(self) -> dict:
        self._refresh()
        return {"total_estimated_cost_cny": _money(self._total)}

    def reserve(self, reserved_cost: float) -> dict:
        self._refresh()
        before = self.snapshot()
        projected = (
            Decimal(str(before["total_estimated_cost_cny"]))
            + Decimal(str(reserved_cost))
        )
        if projected > Decimal(str(POLICY["user_ceiling_cny"])):
            raise old.BudgetStopped("absolute_cny_limit")
        self._total = projected
        return before


class BudgetedAttemptLedger(old.AttemptLedger):
    def __init__(
        self,
        path: Path,
        max_api_attempts=None,
        max_total_tokens=None,
        *,
        stage: str,
        identity: Mapping[str, Any],
        root: Path = ROOT,
        version: str = VERSION,
        budget_path: Path | None = None,
        default_max_completion_tokens: int | None = None,
    ) -> None:
        if stage not in ("endpoint-exploratory", "panel-main100"):
            raise ValueError("UNRESTRICTED_EXECUTION_MODE_REQUIRED")
        self.root = Path(root).resolve()
        parent = guard(Path(path).resolve().parent, self.root, stage)
        if identity.get("formal_allowed") is not True or identity.get("warning") != WARNING:
            raise ValueError("UNRESTRICTED_RUN_IDENTITY_INVALID")
        self.stage = stage
        self.identity = copy.deepcopy(dict(identity))
        self.run_identity_hash = digest(identity)
        self.implementation_identity_hash = identity.get("implementation_identity_hash")
        self.budget_path = Path(budget_path or (parent / "budget_events.jsonl")).resolve()
        if self.budget_path != parent / "budget_events.jsonl":
            raise ValueError("BUDGET_LEDGER_PATH_MISMATCH")
        self.default_max_completion_tokens = default_max_completion_tokens
        self._next_exact_split = None
        self._pending = {}
        self.unknown_usage_attempts = set()
        super().__init__(Path(path), 0, 0, version=version)
        # Legacy AttemptLedger uses this global bit as a hard stop.  This
        # profile tracks unknown attempts explicitly and never uses it as one.
        self.usage_missing = False
        if not self.budget_path.exists():
            core.write_jsonl(self.budget_path, [])
        # Number events incrementally instead of re-reading the growing file on
        # every reservation and settlement. Full validation still runs at the
        # beginning and end of each stage.
        self._budget_event_sequence = len(read_objects(self.budget_path))
        self._cost_budget = CostBudget(self.root)

    def snapshot(self) -> dict:
        return {
            "limits": {"api_attempts": None, "total_tokens": None, "absolute_cny": 50.0},
            "used": {
                "api_attempts": self.api_attempts,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "unknown_usage_attempts": len(self.unknown_usage_attempts),
            },
        }

    def _append_budget_event(self, row: dict) -> dict:
        sequence = self._budget_event_sequence + 1
        row = {
            "schema_version": MONETARY_EVENT_SCHEMA,
            "event_sequence": sequence,
            "policy_hash": POLICY_HASH,
            **row,
        }
        row["event_hash"] = _event_hash(row)
        old.append_jsonl(self.budget_path, row)
        self._budget_event_sequence = sequence
        _LEDGER_TOTAL_CACHE.pop(self.budget_path, None)
        return row

    def pause_after_connection_streak(self) -> bool:
        if self.connection_streak < 3:
            return False
        old.append_jsonl(self.path, {
            "schema_version": self.schema_version,
            "event": "connection_pause",
            "consecutive_connection_errors": self.connection_streak,
            "pause_seconds": 30,
            **self.context,
        })
        time.sleep(30)
        self.connection_streak = 0
        return True

    def before_api_attempt_split(self, prompt_utf8_bytes: int, max_completion_tokens: int) -> None:
        self._next_exact_split = (prompt_utf8_bytes, max_completion_tokens)
        self.before_api_attempt(
            prompt_utf8_bytes
            + POLICY["prompt_framing_allowance_bytes"]
            + max_completion_tokens
        )

    def before_api_attempt(self, reserved_tokens: int = 0) -> None:
        if not _plain_nonnegative_int(reserved_tokens):
            raise old.BudgetStopped("reserved_tokens_invalid")
        if self.generation_index == 0 or (not self.scope_active and reserved_tokens == 0):
            self.generation_start()
        self.pause_after_connection_streak()
        split = self._next_exact_split
        self._next_exact_split = None
        if split is not None:
            prompt_bytes, completion_cap = split
            reserved_cost = reserved_cost_cny(prompt_bytes, completion_cap)
            basis = "PEAK_CACHE_MISS_EXACT_REQUEST_PARAMETERS"
        elif type(self.default_max_completion_tokens) is int:
            completion_cap = self.default_max_completion_tokens
            prompt_bytes = max(
                0,
                reserved_tokens - POLICY["prompt_framing_allowance_bytes"] - completion_cap,
            )
            reserved_cost = reserved_cost_cny(prompt_bytes, completion_cap)
            basis = "PEAK_CACHE_MISS_WITH_BOUND_COMPLETION_CAP"
        else:
            prompt_bytes = completion_cap = None
            reserved_cost = conservative_combined_cost_cny(reserved_tokens)
            basis = "CONSERVATIVE_ALL_RESERVED_TOKENS_AT_OUTPUT_RATE"
        with _locked(self.root):
            self._cost_budget.reserve(reserved_cost)
            self.api_attempts += 1
            self.logical_attempts += 1
            self.generation_attempts += 1
            old.append_jsonl(self.path, {
                "schema_version": self.schema_version,
                "event": "api_attempt_started",
                "global_api_attempt": self.api_attempts,
                **self.attempt_identity(),
                "retry": self.logical_attempts > 1,
                "schema_retry": self.generation_index > 1 and self.generation_attempts == 1,
                "transport_retry": self.generation_attempts > 1,
                "generation_index": self.generation_index,
                "generation_api_attempt": self.generation_attempts,
                "reserved_tokens": reserved_tokens,
                **self.context,
            })
            self.generation_transports[self.generation_index] = (
                self.api_attempts,
                self.generation_attempts,
            )
            key = digest({
                "ledger": self.path.relative_to(self.root).as_posix(),
                "global_api_attempt": self.api_attempts,
                "run_identity_hash": self.run_identity_hash,
            })
            self._pending[self.api_attempts] = self._append_budget_event({
                "event": "budget_reservation",
                "attempt_key": key,
                "ledger": self.path.relative_to(self.root).as_posix(),
                "stage": self.stage,
                "run_identity_hash": self.run_identity_hash,
                "implementation_identity_hash": self.implementation_identity_hash,
                "global_api_attempt": self.api_attempts,
                "reserved_tokens": reserved_tokens,
                "prompt_utf8_bytes": prompt_bytes,
                "max_completion_tokens": completion_cap,
                "reserved_cost_cny": reserved_cost,
                "reservation_basis": basis,
            })
            self._cost_budget.note_write()

    def transport_finish(self, metadata, received, latency, exception_type=None, diagnostics=None):
        attempt = self.api_attempts
        already_finished = attempt in self.finished_attempts
        with _locked(self.root):
            super().transport_finish(
                metadata, received, latency, exception_type, diagnostics
            )
            if already_finished or attempt not in self._pending:
                return
            reservation = self._pending.pop(attempt)
            values = usage_values(metadata or {}, received)
            recorded = bool(
                values.get("usage_status") == "RECORDED"
                and _plain_nonnegative_int(values.get("prompt_tokens"))
                and _plain_nonnegative_int(values.get("completion_tokens"))
            )
            if recorded:
                committed_tokens = values["prompt_tokens"] + values["completion_tokens"]
                committed_cost = actual_cost_cny(
                    values["prompt_tokens"], values["completion_tokens"]
                )
                usage_status = "RECORDED"
                reservation_retained = committed_cost > reservation["reserved_cost_cny"]
                if reservation_retained:
                    committed_cost = max(committed_cost, reservation["reserved_cost_cny"])
                    committed_tokens = max(committed_tokens, reservation["reserved_tokens"])
            else:
                committed_tokens = reservation["reserved_tokens"]
                committed_cost = reservation["reserved_cost_cny"]
                usage_status = "UNKNOWN"
                reservation_retained = True
                self.unknown_usage_attempts.add(attempt)
            self._append_budget_event({
                "event": "budget_settlement",
                "attempt_key": reservation["attempt_key"],
                "ledger": reservation["ledger"],
                "stage": self.stage,
                "run_identity_hash": self.run_identity_hash,
                "implementation_identity_hash": self.implementation_identity_hash,
                "global_api_attempt": attempt,
                "usage_status": usage_status,
                "response_received": bool(values.get("response_received")),
                "prompt_tokens": values.get("prompt_tokens"),
                "completion_tokens": values.get("completion_tokens"),
                "committed_tokens": committed_tokens,
                "committed_cost_cny": committed_cost,
                "reservation_retained": reservation_retained,
            })
            self._cost_budget.settle(
                reservation["reserved_cost_cny"], committed_cost
            )
            self._cost_budget.note_write()
        self.usage_missing = False


def _backend_completion_cap(backend: Any) -> int:
    configured = getattr(getattr(backend, "backend", None), "max_tokens", None)
    if type(configured) is not int or configured <= 0:
        raise ValueError("BACKEND_EXACT_COMPLETION_CAP_REQUIRED")
    return configured


class _ExactGuardLedgerProxy(old.AttemptLedger):
    def __init__(self, ledger: Any, backend: Any) -> None:
        self._ledger = ledger
        self._backend = backend

    def __getattr__(self, name):
        return getattr(self._ledger, name)

    def before_api_attempt(self, reserved_tokens: int = 0) -> None:
        cap = _backend_completion_cap(self._backend)
        fixed = POLICY["prompt_framing_allowance_bytes"] + cap
        if reserved_tokens < fixed:
            raise old.BudgetStopped("split_reservation_mismatch")
        self._ledger.before_api_attempt_split(reserved_tokens - fixed, cap)

    def generation_start(self):
        return self._ledger.generation_start()

    def transport_finish(self, *args, **kwargs):
        return self._ledger.transport_finish(*args, **kwargs)


def install_exact_guard_adapter(backend: Any) -> Any:
    if getattr(backend, "_v2_4_unrestricted_exact_guard_adapter", False):
        return backend
    original_setter = getattr(backend, "set_api_attempt_guard", None)
    if not callable(original_setter):
        raise ValueError("BACKEND_EXACT_ATTEMPT_GUARD_REQUIRED")

    def set_exact_guard(callback):
        owner = getattr(callback, "__self__", None)
        if not isinstance(owner, BudgetedAttemptLedger):
            return original_setter(callback)
        proxy = _ExactGuardLedgerProxy(owner, backend)
        return original_setter(proxy.before_api_attempt)

    backend.set_api_attempt_guard = set_exact_guard
    backend._v2_4_unrestricted_exact_guard_adapter = True
    return backend


def adapt_pipeline_factory(factory):
    def adapted(*args, **kwargs):
        pipeline = factory(*args, **kwargs)
        candidates = [
            getattr(pipeline, "llm_backend", None),
            *list((getattr(pipeline, "step_backends", None) or {}).values()),
        ]
        for backend in candidates:
            if backend is not None:
                install_exact_guard_adapter(backend)
        return pipeline
    return adapted


def adapt_backend_factory(factory):
    def adapted(*args, **kwargs):
        return install_exact_guard_adapter(factory(*args, **kwargs))
    return adapted


def create_attempt_ledger(path: Path, stage: str, identity: Mapping[str, Any], **kwargs):
    kwargs.pop("max_api_attempts", None)
    kwargs.pop("max_total_tokens", None)
    if Path(path).exists():
        raise FileExistsError("ATTEMPT_LEDGER_OVERWRITE_FORBIDDEN")
    return BudgetedAttemptLedger(
        path=path,
        stage=stage,
        identity=identity,
        root=kwargs.pop("root", ROOT),
        version=kwargs.pop("version", VERSION),
        max_api_attempts=None,
        max_total_tokens=None,
        **kwargs,
    )


def mark_unknown_usage(payload: Mapping[str, Any], ledger: BudgetedAttemptLedger, attempt_before: int) -> dict:
    result = copy.deepcopy(dict(payload))
    affected = sorted(item for item in ledger.unknown_usage_attempts if item > attempt_before)
    if affected:
        cost = dict(result.get("cost") or {})
        cost.update(
            usage_status="UNKNOWN",
            prompt_tokens=None,
            completion_tokens=None,
            unknown_usage_attempt_ids=affected,
        )
        result["cost"] = cost
        if result.get("status") == "VALID":
            result["status"] = "FAILED_BACKEND"
            result["reason"] = "USAGE_UNKNOWN"
    return result


def audit_run_budget(output: Path, identity: Mapping[str, Any], attempts=None, root: Path = ROOT) -> dict:
    output = guard(output, root, identity.get("mode"))
    path = output / "budget_events.jsonl"
    # Run/final validation always re-reads and verifies every event hash.
    count, cost, tokens, unknown = _committed_from_events(path, force=True)
    return {
        "status": "PASS",
        "api_attempts": count,
        "estimated_cost_cny": _money(cost),
        "accounted_tokens_descriptive_only": tokens,
        "unknown_usage_attempts": unknown,
        "usage_complete": unknown == 0,
        "absolute_cny_only": True,
        "formal_allowed": True,
        "warning": WARNING,
    }

