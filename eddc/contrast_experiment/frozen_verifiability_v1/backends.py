"""Explicit local/API backend selection for the independent frozen experiment."""
from __future__ import annotations

import os
import time
from pathlib import Path

from .artifacts import file_hash
from .contracts import canonical_bytes, digest


class BudgetStop(RuntimeError):
    pass


def directory_identity(path):
    path = Path(path).resolve()
    if not path.is_dir():
        raise ValueError("an existing local model/weights directory is required")
    entries = {str(p.relative_to(path)): file_hash(p) for p in sorted(path.rglob("*")) if p.is_file()}
    if not entries:
        raise ValueError("empty model directory")
    return {"path": str(path), "files": entries, "hash": digest(entries)}

def bind_chat_template(tokenizer, token_path):
    current = getattr(tokenizer, "chat_template", None)
    if current:
        return {"source": "tokenizer_config", "sha256": digest(current)}
    template_path = Path(token_path) / "chat_template.jinja"
    if not template_path.is_file():
        raise ValueError("local tokenizer has no chat template")
    template = template_path.read_text(encoding="utf-8")
    tokenizer.chat_template = template
    return {"source": "chat_template.jinja", "sha256": file_hash(template_path)}


class LocalModel:
    """No HTTP implementation or fallback. Budget state is persisted per call."""
    def __init__(self, config, call_log, *, enabled):
        if not enabled:
            raise ValueError("model execution requires --allow-model-execution")
        self.config = config
        for name in ("max_requests", "max_new_tokens", "max_total_tokens", "max_input_tokens"):
            if type(config.get(name)) is not int or config[name] < 1:
                raise ValueError(f"positive integer budget required: {name}")
        self.identity = directory_identity(config["model_path"])
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = self.identity["path"]
        base = config.get("base_model_path")
        if base:
            self.identity["base"] = directory_identity(base)
        dtype_name = config.get("torch_dtype")
        if dtype_name not in {None, "float16", "bfloat16", "float32"}:
            raise ValueError("torch_dtype must be float16, bfloat16, or float32")
        model_kwargs = {}
        if dtype_name:
            import torch
            model_kwargs["torch_dtype"] = {
                "float16": torch.float16, "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            }[dtype_name]
        self.identity["runtime"] = {"device_map": config.get("device_map", "auto"),
                                    "torch_dtype": dtype_name}
        token_path = path if (Path(path) / "tokenizer_config.json").exists() else base
        if not token_path:
            raise ValueError("local tokenizer files or explicit local base path required")
        self.tokenizer = AutoTokenizer.from_pretrained(token_path, local_files_only=True, trust_remote_code=False)
        self.identity["runtime"]["chat_template"] = bind_chat_template(self.tokenizer, token_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            base or path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            device_map=config.get("device_map", "auto"), **model_kwargs)
        if base:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, path, local_files_only=True, is_trainable=False)
        self.model.eval()
        self.used, self.requests = 0, 0
        self.started = time.monotonic()
        self.log = call_log.open("x", encoding="utf-8")
        self.records = []

    def generate(self, messages, context):
        if self.requests >= self.config["max_requests"]:
            raise BudgetStop("logical_request_limit")
        if time.monotonic() - self.started >= self.config.get("max_seconds", 86400):
            raise BudgetStop("between_requests_deadline")
        tokens = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                    return_tensors="pt", tokenize=True)
        n_input = int(tokens.shape[-1])
        if n_input > self.config["max_input_tokens"]:
            raise BudgetStop("input_too_long_no_silent_truncation")
        if self.used + n_input + self.config["max_new_tokens"] > self.config["max_total_tokens"]:
            raise BudgetStop("total_token_reservation_limit")
        self.requests += 1
        self.used += n_input + self.config["max_new_tokens"]
        record = {"call_id": self.requests, "context": context, "messages_hash": digest(messages),
                  "messages": messages, "model_identity_hash": digest(self.identity), "status": "STARTED",
                  "input_tokens": n_input, "output_tokens": None, "text": None}
        self.log.write(canonical_bytes(record).decode("utf-8") + "\n")
        self.log.flush()
        started = time.monotonic()
        try:
            import torch
            with torch.no_grad():
                output = self.model.generate(tokens.to(self.model.device), do_sample=False,
                          max_new_tokens=self.config["max_new_tokens"],
                          pad_token_id=self.tokenizer.eos_token_id)
            generated = output[0, n_input:]
            count = int(generated.numel())
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            record.update(text=text, output_tokens=count,
                          status="LENGTH_LIMIT" if count >= self.config["max_new_tokens"] else "COMPLETED")
            self.used -= self.config["max_new_tokens"] - count
            return text, record
        except Exception as exc:
            record.update(status="METHOD_FAILURE", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            record["latency_seconds"] = time.monotonic() - started
            self.records.append(record)
            self.log.write(canonical_bytes(record).decode("utf-8") + "\n")
            self.log.flush()

    def close(self):
        self.log.close()


def call_cost(records):
    input_known = all(r.get("input_tokens") is not None for r in records)
    output_known = all(r.get("output_tokens") is not None for r in records)
    cached_known = all(r.get("cached_input_tokens") is not None for r in records)
    return {"logical_requests": len(records),
            "transport_attempts": sum(len(r.get("attempts", [])) or 1 for r in records),
            "successful_responses": sum(r["status"] == "COMPLETED" for r in records),
            "input_tokens": sum(r["input_tokens"] for r in records) if input_known else None,
            "output_tokens": sum(r["output_tokens"] for r in records) if output_known else None,
            "cached_input_tokens": sum(r["cached_input_tokens"] for r in records) if cached_known else None,
            "latency_seconds": sum(r.get("latency_seconds", 0) for r in records)}


def build_model_backend(config, call_log, *, enabled, **test_hooks):
    """Select a backend explicitly; old local configurations remain local."""
    backend_type = (config.get("backend") or {}).get("type", "local_files")
    if backend_type == "local_files":
        if test_hooks:
            raise ValueError("test hooks are only available for the API backend")
        return LocalModel(config, call_log, enabled=enabled)
    if backend_type == "deepseek_chat_api":
        from .deepseek_backend import DeepSeekChatAPI
        return DeepSeekChatAPI(config, Path(call_log).with_name("api_request_ledger.jsonl"), enabled=enabled, **test_hooks)
    raise ValueError(f"unsupported explicit backend type: {backend_type}")
