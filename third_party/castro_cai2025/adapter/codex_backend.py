# Paper release, 2026-11-26: English presentation or artifact portability update.
"""Codex CLI backend using an existing subscription. The launcher starts it on demand."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time

MODELS = (
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6-luna",
)
# Require controls for every model-visible tool and stop on unsupported CLI versions.
# Recent clients may keep the unified execution backend enabled.
# Disabling shell_tool removes the model-visible shell independently.
REQUIRED_OFF = {"shell_tool", "apps", "plugins", "memories", "multi_agent", "hooks"}
OPTIONAL_OFF = {
    "browser_use", "browser_use_external", "browser_use_full_cdp_access", "computer_use",
    "image_generation", "in_app_browser", "in_app_chat", "in_app_dictation",
    "in_app_local_automation", "code_mode", "code_mode_host", "code_mode_only",
    "multi_agent_v2", "remote_plugin", "recommended_plugins", "skill_search",
    "skill_mcp_dependency_install", "tool_suggest", "workspace_dependencies", "goals",
    "sleep_tool", "view_image", "shell_snapshot", "shell_snapshot_v2", "chronicle",
    "external_agent_memory_import", "step_model_switching", "unbounded_connection_retries",
}
MAX_LOG_BYTES = 16 * 1024 * 1024
MAX_DIAGNOSTIC_CHARS = 4096


def skill_inventory(env):
    """List known skill directories without opening skill or authentication files."""
    home = Path(env.get("HOME", str(Path.home())))
    codex_home = Path(env.get("CODEX_HOME", str(home / ".codex")))
    roots = [home / ".agents/skills", codex_home / "skills", Path("/etc/codex/skills"),
             Path("/tmp/.agents/skills"), Path("/.agents/skills")]
    paths, visited = set(), set()
    def failed(_):
        raise CodexFailure("codex_skill_inventory_unreadable")
    for root in roots:
        if not root.exists():
            if root.is_symlink():
                raise CodexFailure("codex_skill_inventory_broken_link")
            continue
        for folder, dirs, files in os.walk(root, followlinks=True, onerror=failed):
            resolved = Path(folder).resolve()
            if resolved in visited:
                dirs[:] = []
                continue
            visited.add(resolved)
            if len(visited) > 10000:
                raise CodexFailure("codex_skill_inventory_too_large")
            if "SKILL.md" in files:
                # Explicitly disable both the file and directory forms documented by the CLI.
                paths.update([str(resolved), str(resolved / "SKILL.md")])
                paths.update([str(Path(folder).absolute()), str(Path(folder).absolute() / "SKILL.md")])
    return sorted(paths)


def config_value(value):
    if isinstance(value, list):
        return "[" + ",".join("{path=" + json.dumps(p) + ",enabled=false}" for p in value) + "]"
    return json.dumps(value)


class CodexFailure(RuntimeError):
    """Use fixed reason codes to keep third-party error payloads out of diagnostics."""


class CodexGenerationFailure(CodexFailure):
    """Generation failed after event isolation checks. The caller selects the default action."""
    def __init__(self, reason, call_id):
        super().__init__(reason)
        self.call_id = call_id


GENERATION_FAILURE_REASONS = frozenset({
    "codex_error_event", "codex_timeout", "codex_process_failed",
    "codex_usage_or_rate_limit", "codex_auth_failed", "codex_model_unavailable",
    "codex_missing_or_multiple_threads", "codex_missing_or_multiple_turns",
    "codex_missing_or_multiple_final_messages", "codex_usage_missing", "codex_usage_invalid",
})


def sha(data):
    return hashlib.sha256(data).hexdigest()


def diagnostic_text(data):
    """Create bounded diagnostics without recording raw standard streams."""
    text = data.decode("utf-8", errors="replace")
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    text = re.sub(r"(?i)\b(authorization|proxy-authorization|cookie|set-cookie)\s*:\s*\S+",
                  r"\1: [REDACTED]", text)
    text = re.sub(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+", r"\1 [REDACTED]", text)
    text = re.sub(r"(?i)(api[_-]?key|access[_-]?token|refresh[_-]?token|password)\s*[=:]\s*[^\s,;]+",
                  r"\1=[REDACTED]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED]", text)
    text = re.sub(r"\beyJ[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){1,2}\b", "[REDACTED]", text)
    text = re.sub(r"(https?://)([^/@\s]+)@", r"\1[REDACTED]@", text)
    text = "".join(ch for ch in text if ch in "\n\r\t" or ord(ch) >= 32)
    if len(text) > MAX_DIAGNOSTIC_CHARS:
        text = text[:MAX_DIAGNOSTIC_CHARS] + "\n[TRUNCATED]"
    return text


def failure_details(code, stdout, stderr, failure, include_diagnostics=True):
    """Return sanitized subprocess failure details suitable for persistence."""
    details = {
        "exit_code": code,
        "invoke_failure": failure,
        "stdout_bytes": len(stdout),
        "stderr_bytes": len(stderr),
        "stdout_sha256": sha(stdout),
        "stderr_sha256": sha(stderr),
    }
    if include_diagnostics:
        details.update({"stdout_diagnostic": diagnostic_text(stdout),
                        "stderr_diagnostic": diagnostic_text(stderr)})
    return details


def safe_environment():
    # Inherit only variables required by the CLI, login session and transport.
    allowed = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TZ", "CODEX_HOME",
               "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR",
               "DBUS_SESSION_BUS_ADDRESS", "SSL_CERT_FILE", "SSL_CERT_DIR",
               "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
               "https_proxy", "http_proxy", "all_proxy", "no_proxy"}
    env = {k: v for k, v in os.environ.items() if k in allowed}
    env.update({"NO_COLOR": "1", "TERM": "dumb"})
    # Exclude provider keys and parent session identifiers.
    return env


def terminate_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def invoke(command, cwd, env, timeout, stdin=""):
    """Run without a shell, terminate the process group on timeout and bound the logs."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE,
                                stdout=out, stderr=err, start_new_session=True)
        started = time.monotonic()
        failure = None
        try:
            pending_input = stdin.encode("utf-8")
            while True:
                if time.monotonic() - started >= timeout:
                    failure = "codex_timeout"
                    break
                if os.fstat(out.fileno()).st_size + os.fstat(err.fileno()).st_size > MAX_LOG_BYTES:
                    failure = "codex_log_size_limit"
                    break
                try:
                    proc.communicate(input=pending_input, timeout=max(0.001, min(0.5, timeout - (time.monotonic() - started))))
                    break
                except subprocess.TimeoutExpired:
                    # communicate retains pending input between calls.
                    pending_input = None
        except BaseException:
            terminate_group(proc)
            raise
        finally:
            if proc.poll() is None:
                terminate_group(proc)
        out.seek(0)
        err.seek(0)
        stdout = out.read(MAX_LOG_BYTES + 1)
        stderr = err.read(MAX_LOG_BYTES + 1)
        if len(stdout) + len(stderr) > MAX_LOG_BYTES:
            failure = "codex_log_size_limit"
        return proc.returncode, stdout, stderr, failure


def parse_events(raw):
    """Require JSONL events on stdout."""
    events = []
    try:
        for line in raw.decode("utf-8").splitlines():
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict) or not isinstance(value.get("type"), str):
                    raise ValueError()
                events.append(value)
    except (ValueError, UnicodeError):
        raise CodexFailure("codex_stdout_not_jsonl") from None
    return events


def check_event_isolation(events, requested_model):
    """Audit the entire event stream before applying a fallback."""
    allowed = {"thread.started", "turn.started", "turn.completed", "item.started",
               "item.updated", "item.completed", "error", "turn.failed"}
    completed = False
    for event in events:
        kind = event["type"]
        if kind not in allowed:
            raise CodexFailure("codex_unexpected_event_type")
        if kind == "error" and completed:
            # A later error cannot recover an earlier terminal result.
            raise CodexFailure("codex_unexpected_event_type")
        item = event.get("item", {})
        if kind.startswith("item."):
            if not isinstance(item, dict):
                raise CodexFailure("codex_tool_or_unexpected_item")
            # Allow a completed error before termination subject to the existing item allowlist.
            pending_error_item = (
                kind == "item.completed" and item.get("type") == "error" and not completed
            )
            if item.get("type") not in {"agent_message", "reasoning"} and not pending_error_item:
                raise CodexFailure("codex_tool_or_unexpected_item")
        for container in [event, item]:
            if (isinstance(container, dict) and isinstance(container.get("model"), str)
                    and container["model"] != requested_model):
                raise CodexFailure("codex_reported_model_mismatch")
        if kind == "turn.completed":
            completed = True


def check_events(events, requested_model):
    # Keep the original reason code and audit isolation separately.
    if any(event["type"] == "turn.failed" for event in events):
        raise CodexFailure("codex_error_event")
    check_event_isolation(events, requested_model)
    messages, usage, threads, models = [], [], [], set()
    for event in events:
        kind = event["type"]
        item = event.get("item", {})
        if kind == "item.completed" and item["type"] == "agent_message":
            messages.append(item.get("text"))
        if kind == "thread.started":
            threads.append(event.get("thread_id"))
        if kind == "turn.completed":
            usage.append(event.get("usage"))
        for container in [event, item]:
            if isinstance(container, dict) and isinstance(container.get("model"), str):
                models.add(container["model"])
    if len(threads) != 1 or not isinstance(threads[0], str) or not threads[0]:
        raise CodexFailure("codex_missing_or_multiple_threads")
    if sum(e["type"] == "turn.started" for e in events) != 1 or len(usage) != 1:
        raise CodexFailure("codex_missing_or_multiple_turns")
    if len(messages) != 1 or not isinstance(messages[0], str) or not messages[0].strip():
        raise CodexFailure("codex_missing_or_multiple_final_messages")
    if models and models != {requested_model}:
        # Require the requested model identity.
        raise CodexFailure("codex_reported_model_mismatch")
    counts = usage[0]
    if not isinstance(counts, dict):
        raise CodexFailure("codex_usage_missing")
    for key in ["input_tokens", "output_tokens"]:
        if type(counts.get(key)) is not int or counts[key] < 0:
            raise CodexFailure("codex_usage_invalid")
    # Record missing cache or reasoning counters as unavailable.
    for key in ["cached_input_tokens", "reasoning_output_tokens"]:
        if key in counts and (type(counts[key]) is not int or counts[key] < 0):
            raise CodexFailure("codex_usage_invalid")
    return messages[0], counts, threads[0], sorted(models)


class CodexBackend:
    def __init__(self, args, output, append, utc):
        self.args, self.output, self.append, self.utc = args, output, append, utc
        self.calls = 0
        self.successful_calls = 0
        self.reported_input_tokens = 0
        self.reported_output_tokens = 0
        self.usage_complete = True
        self.env = safe_environment()
        self.binary = None
        self.config_args = []
        self.preflight = None
        self.skill_paths = None

    def prepare(self):
        if os.name != "posix" or not __import__("sys").platform.startswith("linux"):
            raise CodexFailure("codex_experiment_requires_linux")
        found = shutil.which(self.args.codex_bin, path=self.env.get("PATH"))
        if not found:
            raise CodexFailure("codex_binary_not_found")
        self.binary = str(Path(found).resolve())
        # Use a temporary directory outside the project to avoid inheriting project instructions.
        with tempfile.TemporaryDirectory(prefix="castro_codex_preflight_", dir="/tmp") as scratch:
            def inspect_cli(tail):
                code, out, err, failure = invoke([self.binary] + tail, scratch, self.env, 30)
                if failure or code != 0:
                    details_path = self.output / "codex_preflight_failure.json"
                    details_path.write_text(json.dumps(failure_details(code, out, err, failure),
                                                       ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
                    raise CodexFailure("codex_preflight_command_failed")
                return out.decode("utf-8", errors="replace"), err.decode("utf-8", errors="replace")
            version, _ = inspect_cli(["--version"])
            help_text, _ = inspect_cli(["exec", "--help"])
            for flag in ["--ignore-user-config", "--strict-config", "--ephemeral", "--json", "--model"]:
                if flag not in help_text:
                    raise CodexFailure("codex_cli_missing_required_flag")
            listing, _ = inspect_cli(["features", "list"])
            available = {}
            for line in listing.splitlines():
                match = re.fullmatch(r"(\w+)\s+(.+?)\s+(true|false)", line.strip())
                if match and match[2] != "removed":
                    available[match[1]] = match[3] == "true"
            missing = sorted(REQUIRED_OFF - available.keys())
            if missing:
                raise CodexFailure("codex_cli_missing_isolation_features:" + ",".join(missing))
            has_skip_skills = "skip_host_skill_discovery" in available
            disabled = sorted((REQUIRED_OFF | OPTIONAL_OFF) & available.keys())
            settings = {
                "forced_login_method": "chatgpt", "model_provider": "openai",
                "model_reasoning_effort": self.args.reasoning_effort,
                "web_search": "disabled", "project_doc_max_bytes": 0,
                "approval_policy": "never",
                "history.persistence": "none",
            }
            if has_skip_skills:
                settings["features.skip_host_skill_discovery"] = True
            else:
                # Some CLI versions lack the build-specific skip_host_skill_discovery setting.
                # Use the documented per-skill disable controls on those versions.
                self.skill_paths = skill_inventory(self.env)
                settings["skills.config"] = self.skill_paths
            settings.update({"features." + name: False for name in disabled})
            self.config_args = [part for key, value in settings.items()
                                for part in ["-c", key + "=" + config_value(value)]]
            if sum(len(x.encode("utf-8")) for x in self.config_args) > 65536:
                raise CodexFailure("codex_skill_config_too_large")
            effective, _ = inspect_cli([*self.config_args, "features", "list"])
            observed = {}
            for line in effective.splitlines():
                match = re.fullmatch(r"(\w+)\s+(.+?)\s+(true|false)", line.strip())
                if match:
                    observed[match[1]] = match[3] == "true"
            if any(observed.get(name) is not False for name in disabled) or (has_skip_skills and observed.get("skip_host_skill_discovery") is not True):
                raise CodexFailure("codex_feature_overrides_not_effective")
            auth_out, auth_err = inspect_cli(["-c", 'forced_login_method="chatgpt"', "login", "status"])
            # Check login status through the CLI without opening its credential file.
            if "logged in using chatgpt" not in (auth_out + auth_err).lower():
                raise CodexFailure("codex_chatgpt_login_not_confirmed")
            self.preflight = {
                "cli_version": version.strip(), "cli_path": self.binary,
                "cli_sha256": sha(Path(self.binary).read_bytes()),
                "authentication": "chatgpt_login_status_confirmed",
                "config_overrides": {**settings, **({"skills.config": [{"path": p, "enabled": False} for p in self.skill_paths]} if self.skill_paths is not None else {})}, "disabled_features": disabled,
                "working_directory_policy": "fresh_private_system_tmp_per_decision",
                "source_context_policy": "host_skill_discovery_skipped" if has_skip_skills else "known_skill_paths_disabled_context_not_independently_verified",
                "skill_control": "skip_host_skill_discovery" if has_skip_skills else "documented_per_skill_overrides",
                "skill_paths": self.skill_paths,
                "skill_control_limitations": "Per-skill fallback covers enumerated local paths only; bundled or managed sources and effective prompt are not independently verified.",
                "model_identity_status": "requested_id_not_independent_snapshot_verification",
                "model_access": "not_probed_until_first_decision",
                "isolation_evidence": "requested_configuration_plus_JSONL_tool_event_audit",
                "limitations": "Not OS-level file isolation; built-in and managed Codex instructions may remain.",
            }
        return self.preflight

    def generate(self, messages, context):
        if self.binary is None:
            raise CodexFailure("codex_preflight_not_completed")
        if self.calls >= self.args.max_decisions:
            raise CodexFailure("codex_decision_limit")
        flattened = self.serialize_messages(messages)
        self.calls += 1
        self.usage_complete = False
        started = time.monotonic()
        base = {**context, "call_id": self.calls, "time": self.utc(), "model_requested": self.args.model}
        self.append(self.output / "codex_io.jsonl", {
            **base, "event": "request_started", "messages": messages,
            "serialized_prompt": flattened, "prompt_sha256": sha(flattened.encode("utf-8")),
            "reasoning_effort": self.args.reasoning_effort,
        })
        events_audited = False
        try:
            if self.skill_paths is not None and skill_inventory(self.env) != self.skill_paths:
                raise CodexFailure("codex_skill_inventory_changed")
            with tempfile.TemporaryDirectory(prefix="castro_codex_decision_", dir="/tmp") as scratch:
                command = [self.binary, "exec", "--ignore-user-config", "--strict-config",
                           "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                           "--color", "never", "--json", "--model", self.args.model,
                           *self.config_args, "-"]
                code, out, err, failure = invoke(command, scratch, self.env, self.args.timeout, flattened)
            if self.skill_paths is not None and skill_inventory(self.env) != self.skill_paths:
                raise CodexFailure("codex_skill_inventory_changed")
            # Exclude raw stderr from persisted diagnostics.
            # Record event types and usage without persisting hidden reasoning.
            self.append(self.output / "codex_io.jsonl", {
                **base, "event": "process_finished", "exit_code": code,
                "failure": failure, "stdout_bytes": len(out), "stderr_bytes": len(err),
                "elapsed_seconds": time.monotonic() - started,
            })
            if failure or code != 0:
                details_path = self.output / f"codex_failure_{self.calls}.json"
                details = {**base, **failure_details(code, out, err, failure, include_diagnostics=False)}
                details_path.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
            if re.search(rb"unknown (?:config|feature)|unrecognized|unsupported.*config|ignored.*config", err.lower()):
                raise CodexFailure("codex_configuration_warning")
            events = parse_events(out)
            # Audit tool and model identities before handling a failed process.
            self.append(self.output / "codex_events.jsonl", {
                **base, "events": [{"type": e["type"],
                                    "item_type": e.get("item", {}).get("type") if isinstance(e.get("item"), dict) else None}
                                   for e in events],
            })
            check_event_isolation(events, self.args.model)
            events_audited = True
            if failure:
                raise CodexFailure(failure)
            if code != 0:
                lowered = (out + err).lower()
                reason = "codex_process_failed"
                if any(x in lowered for x in [b"usage limit", b"rate limit", b"quota", b"insufficient"]):
                    reason = "codex_usage_or_rate_limit"
                elif any(x in lowered for x in [b"unauthorized", b"not logged", b"authentication", b"token expired"]):
                    reason = "codex_auth_failed"
                elif any(x in lowered for x in [b"model is not supported", b"model not found", b"model_not_found"]):
                    reason = "codex_model_unavailable"
                raise CodexFailure(reason)
            raw, counts, thread_id, models = check_events(events, self.args.model)
            self.append(self.output / "codex_io.jsonl", {
                **base, "event": "response_received", "response": raw, "usage": counts,
                "thread_id": thread_id, "reported_models": models,
                "model_identity_status": "reported_id_matches" if models else "requested_id_only",
                "elapsed_seconds": time.monotonic() - started,
            })
            self.successful_calls += 1
            self.reported_input_tokens += counts["input_tokens"]
            self.reported_output_tokens += counts["output_tokens"]
            # Retain incomplete cumulative usage after any failed request.
            self.usage_complete = self.successful_calls == self.calls
            return raw, "codex_turn_completed", self.calls
        except BaseException as exc:
            self.append(self.output / "codex_io.jsonl", {
                **base, "event": "request_failed",
                "reason": str(exc) if isinstance(exc, CodexFailure) else type(exc).__name__,
                "elapsed_seconds": time.monotonic() - started,
            })
            if (events_audited and isinstance(exc, CodexFailure)
                    and str(exc) in GENERATION_FAILURE_REASONS):
                raise CodexGenerationFailure(str(exc), self.calls) from None
            raise

    def usage_summary(self):
        return {"logical_decisions": self.calls, "successful_decisions": self.successful_calls,
                "reported_input_tokens": self.reported_input_tokens,
                "reported_output_tokens": self.reported_output_tokens,
                "usage_complete": self.usage_complete,
                "cost_usd": None, "cost_cny": None, "cost_status": "not_measurable_from_subscription",
                "transport_retries": "CLI_internal_attempts_not_fully_observable",
                "adapter_automatic_retries": 0}
