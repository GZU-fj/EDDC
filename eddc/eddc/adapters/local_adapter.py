# -*- coding: utf-8 -*-
"""
HuggingFace local model adapter for EDDC.

The kimhammar/LLMIncidentResponse checkpoint is a PEFT/LoRA adapter.  Loading it
with AutoModelForCausalLM directly can build a default LoRA shape and then fail
with rank-size mismatches.  This adapter therefore prefers
peft.AutoPeftModelForCausalLM and falls back to AutoModelForCausalLM only for
plain causal language models.
"""
from __future__ import annotations

import gc
import os
from typing import Any, Dict, List, Optional, Tuple


class LocalModelAdapter:
    """Local HuggingFace model wrapper exposing generate_response(messages)."""

    def __init__(
        self,
        model_id: str,
        device: Optional[str] = None,
        max_tokens: int = 256,
        max_input_tokens: Optional[int] = None,
        temperature: float = 0.01,
        repetition_penalty: float = 1.0,
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "transformers and torch required for local models: "
                "pip install transformers torch"
            ) from e

        try:
            from peft import AutoPeftModelForCausalLM
        except ImportError:
            AutoPeftModelForCausalLM = None

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_id = model_id
        self.device = device
        self.max_tokens = max_tokens
        self.max_input_tokens = max_input_tokens
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self._torch = torch

        print(f"[LocalModelAdapter] Loading {model_id} on {device} ...")

        tokenizer_kwargs: Dict[str, Any] = {"trust_remote_code": True}
        local_files_only = self._env_flag("CAGE4_LOCAL_FILES_ONLY")
        if local_files_only:
            tokenizer_kwargs["local_files_only"] = True

        tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)
        self._ensure_chat_template(tokenizer)
        is_peft_checkpoint = self._is_peft_checkpoint(model_id, local_files_only)

        model_kwargs = self._build_model_kwargs(
            torch=torch,
            device=device,
            local_files_only=local_files_only,
            load_in_8bit=load_in_8bit,
            load_in_4bit=load_in_4bit,
        )
        quantized = "quantization_config" in model_kwargs

        model, used_device_map, loader_name = self._load_model(
            model_id=model_id,
            peft_model_cls=AutoPeftModelForCausalLM,
            causal_model_cls=AutoModelForCausalLM,
            model_kwargs=model_kwargs,
            device=device,
            quantized=quantized,
            is_peft_checkpoint=is_peft_checkpoint,
        )

        self._model = model
        self._tokenizer = tokenizer
        self._used_device_map = used_device_map
        self._input_device = self._resolve_input_device(model, device)

        quant_info = "INT4" if load_in_4bit else ("INT8" if load_in_8bit else "FP16")
        print(
            f"[LocalModelAdapter] Model loaded with {loader_name}: {model_id} | "
            f"quantization={quant_info} | max_tokens={max_tokens}"
        )

    @staticmethod
    def _env_flag(name: str) -> bool:
        return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _ensure_chat_template(tokenizer: Any) -> None:
        if getattr(tokenizer, "chat_template", None):
            return
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{% if message['role'] == 'system' %}### System:\n{{ message['content'] }}\n\n{% endif %}"
            "{% if message['role'] == 'user' %}### User:\n{{ message['content'] }}\n\n{% endif %}"
            "{% if message['role'] == 'assistant' %}### Assistant:\n{{ message['content'] }}\n\n{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}### Assistant:\n{% endif %}"
        )
        print("[LocalModelAdapter] chat_template not set; injected Alpaca template")

    @staticmethod
    def _build_model_kwargs(
        torch: Any,
        device: str,
        local_files_only: bool,
        load_in_8bit: bool,
        load_in_4bit: bool,
    ) -> Dict[str, Any]:
        model_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "device_map": "auto",
        }
        if local_files_only:
            model_kwargs["local_files_only"] = True

        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                print("[LocalModelAdapter] INT4 NF4 quantization enabled")
            except ImportError:
                print("[LocalModelAdapter] bitsandbytes unavailable; skipping INT4 quantization")
        elif load_in_8bit:
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                print("[LocalModelAdapter] INT8 quantization enabled")
            except ImportError:
                print("[LocalModelAdapter] bitsandbytes unavailable; skipping INT8 quantization")
        else:
            model_kwargs["torch_dtype"] = torch.float16 if str(device).startswith("cuda") else torch.float32

        return model_kwargs

    @staticmethod
    def _is_peft_checkpoint(model_id: str, local_files_only: bool) -> bool:
        if os.path.isdir(model_id) and os.path.isfile(os.path.join(model_id, "adapter_config.json")):
            return True
        try:
            from peft import PeftConfig
        except ImportError:
            return False
        try:
            kwargs: Dict[str, Any] = {}
            if local_files_only:
                kwargs["local_files_only"] = True
            PeftConfig.from_pretrained(model_id, **kwargs)
            return True
        except Exception:
            return False

    def _load_model(
        self,
        model_id: str,
        peft_model_cls: Any,
        causal_model_cls: Any,
        model_kwargs: Dict[str, Any],
        device: str,
        quantized: bool,
        is_peft_checkpoint: bool,
    ) -> Tuple[Any, bool, str]:
        loaders: List[Tuple[str, Any]] = []
        errors: List[str] = []
        if peft_model_cls is not None:
            loaders.append(("peft.AutoPeftModelForCausalLM", peft_model_cls))
        elif is_peft_checkpoint:
            errors.append("peft is required for PEFT adapter checkpoints")
        else:
            print("[LocalModelAdapter] peft not installed; PEFT adapter checkpoints may not load")

        if not is_peft_checkpoint:
            loaders.append(("transformers.AutoModelForCausalLM", causal_model_cls))

        for loader_name, loader_cls in loaders:
            for attempt_name, attempt_kwargs, used_device_map in self._load_attempts(
                model_kwargs=model_kwargs,
                device=device,
                quantized=quantized,
            ):
                try:
                    print(f"[LocalModelAdapter] Trying {loader_name} ({attempt_name})...")
                    model = None
                    model = loader_cls.from_pretrained(model_id, **attempt_kwargs)
                    model.eval()
                    self._assert_no_meta_tensors(model, f"{loader_name} {attempt_name}")
                    if not used_device_map and not quantized and str(device) != "cpu":
                        model.to(device)
                    return model, used_device_map, loader_name
                except Exception as exc:
                    errors.append(f"{loader_name} {attempt_name}: {exc}")
                    if model is not None:
                        del model
                    self._cleanup_after_failed_load()

        joined = "\n".join(f"- {err}" for err in errors)
        raise RuntimeError(f"Failed to load local model {model_id}. Attempts:\n{joined}")

    def _cleanup_after_failed_load(self) -> None:
        gc.collect()
        cuda = getattr(self._torch, "cuda", None)
        if cuda is None or not hasattr(cuda, "empty_cache"):
            return
        try:
            cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _meta_tensor_names(model: Any, limit: int = 8) -> List[str]:
        names: List[str] = []
        for iterator_name in ("named_parameters", "named_buffers"):
            iterator = getattr(model, iterator_name, None)
            if not callable(iterator):
                continue
            try:
                values = iterator()
            except Exception:
                continue
            for name, tensor in values:
                device = getattr(tensor, "device", None)
                if getattr(tensor, "is_meta", False) or str(device) == "meta":
                    names.append(str(name))
                    if len(names) >= limit:
                        return names
        return names

    def _assert_no_meta_tensors(self, model: Any, attempt_name: str) -> None:
        meta_names = self._meta_tensor_names(model)
        if not meta_names:
            return
        sample = ", ".join(meta_names)
        raise RuntimeError(
            f"{attempt_name} left tensors on the meta device ({sample}); "
            "refusing this load attempt because generation would fail with "
            "'Cannot copy out of meta tensor; no data'."
        )

    @staticmethod
    def _load_attempts(
        model_kwargs: Dict[str, Any],
        device: str,
        quantized: bool,
    ) -> List[Tuple[str, Dict[str, Any], bool]]:
        attempts: List[Tuple[str, Dict[str, Any], bool]] = [
            ("device_map=auto", dict(model_kwargs), True),
        ]

        if model_kwargs.get("device_map") == "auto" and str(device).startswith("cuda"):
            target_device = "cuda:0" if device == "cuda" else device
            single_device_kwargs = dict(model_kwargs)
            single_device_kwargs["device_map"] = {"": target_device}
            attempts.append(("device_map=single_cuda", single_device_kwargs, True))

        if not quantized:
            no_device_map_kwargs = dict(model_kwargs)
            no_device_map_kwargs.pop("device_map", None)
            no_device_map_kwargs["low_cpu_mem_usage"] = False
            attempts.append(("no_device_map", no_device_map_kwargs, False))

        return attempts

    @staticmethod
    def _resolve_input_device(model: Any, preferred_device: str) -> str:
        device_map = getattr(model, "hf_device_map", None)
        if isinstance(device_map, dict):
            for value in device_map.values():
                if isinstance(value, int):
                    return f"cuda:{value}"
                if isinstance(value, str) and value.startswith("cuda"):
                    return value
            if any(str(value) == "cpu" for value in device_map.values()):
                return "cpu"

        model_device = getattr(model, "device", None)
        if model_device is not None and str(model_device) != "meta":
            return str(model_device)
        return preferred_device

    def generate_response(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """Generate a response for an OpenAI-style message list."""
        if max_new_tokens is None:
            max_new_tokens = self.max_tokens

        try:
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            parts = []
            for message in messages:
                role = message.get("role", "user")
                content = message.get("content", "")
                parts.append(f"{role.upper()}: {content}")
            prompt = "\n".join(parts) + "\nASSISTANT:"

        try:
            inputs = self._tokenizer(prompt, return_tensors="pt")
            if self.max_input_tokens:
                input_len = inputs["input_ids"].shape[-1]
                if input_len > self.max_input_tokens:
                    inputs["input_ids"] = inputs["input_ids"][:, -self.max_input_tokens:]
                    if "attention_mask" in inputs:
                        inputs["attention_mask"] = inputs["attention_mask"][:, -self.max_input_tokens:]

            input_len = inputs["input_ids"].shape[-1]
            inputs = {key: value.to(self._input_device) for key, value in inputs.items()}

            eos_token_id = self._tokenizer.eos_token_id
            pad_token_id = self._tokenizer.pad_token_id or eos_token_id
            generation_kwargs: Dict[str, Any] = {
                **inputs,
                "max_new_tokens": max_new_tokens,
                "do_sample": self.temperature > 0.01,
                "eos_token_id": eos_token_id,
                "pad_token_id": pad_token_id,
                "repetition_penalty": self.repetition_penalty,
                "use_cache": True,
            }
            if self.temperature > 0.01:
                generation_kwargs["temperature"] = self.temperature

            with self._torch.inference_mode():
                output_ids = self._model.generate(**generation_kwargs)

            new_tokens = output_ids[0][input_len:]
            return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        except Exception as e:
            return f"ERROR: {e}"
