from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Protocol


Message = Dict[str, str]


class LLMBackend(Protocol):
    def generate(self, messages: List[Message]) -> str:
        """Return model response text for chat-style messages."""


class MessageFormattingMixin:
    """ChatML-style formatting used by local adapters and optional API flattening."""

    @staticmethod
    def format_messages_history(messages: List[Message]) -> str:
        formatted = ""
        for message in messages:
            role = message["role"]
            content = message["content"]
            if role == "system":
                formatted += f"<|system|>{content}"
            elif role == "user":
                formatted += f"<|user|>{content}"
            elif role == "assistant":
                formatted += f"<|assistant|>{content}"
        return formatted + "<|assistant|>"

    @staticmethod
    def format_response(response: str) -> str:
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1].strip()
            if "<|user|>" in response:
                response = response.split("<|user|>")[0].strip()
        return response


class DisabledLLMBackend:
    """Non-network default; callers must explicitly inject or configure a backend."""

    backend_type = "disabled"
    model_name = None

    def generate(self, messages: List[Message]) -> str:
        raise RuntimeError(
            "No LLM backend configured. Inject a backend or configure backend/local_model."
        )


class OpenAICompatibleBackend(MessageFormattingMixin):
    """Chat-completions backend for OpenAI-compatible endpoints."""

    def __init__(
        self,
        model_name: str,
        client: Any = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        flatten_messages_for_api: bool = False,
        **extra_generate_kwargs: Any,
    ) -> None:
        if client is None:
            from openai import OpenAI

            kwargs: Dict[str, Any] = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            client = OpenAI(**kwargs)
        self.client = client
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.response_format = response_format
        self.flatten_messages_for_api = bool(flatten_messages_for_api)
        self.extra_generate_kwargs = extra_generate_kwargs
        self.last_formatted_prompt: Optional[str] = None
        self.last_response_metadata: Dict[str, Any] = {}
        self.backend_type = "openai_compatible"
        self._before_api_attempt: Optional[Callable[[], None]] = None

    def set_api_attempt_guard(
        self, before_api_attempt: Optional[Callable[[], None]]
    ) -> None:
        """Install a caller-owned guard immediately before each API request."""
        self._before_api_attempt = before_api_attempt

    def _create_completion(self, **kwargs: Any) -> Any:
        if self._before_api_attempt is not None:
            self._before_api_attempt()
        return self.client.chat.completions.create(**kwargs)

    def generate(self, messages: List[Message]) -> str:
        if self.flatten_messages_for_api:
            api_messages = [
                {"role": "user", "content": self.format_messages_history(messages)}
            ]
            self.last_formatted_prompt = api_messages[0]["content"]
        else:
            api_messages = messages
            self.last_formatted_prompt = None
        kwargs: Dict[str, Any] = {"model": self.model_name, "messages": api_messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        if self.response_format is not None:
            kwargs["response_format"] = self.response_format
        kwargs.update(self.extra_generate_kwargs)
        self.last_response_metadata = {
            "model": self.model_name,
            "response_format_enabled": self.response_format is not None,
            "response_format_configured": self.response_format is not None,
            "flatten_messages_for_api": self.flatten_messages_for_api,
            "backend_type": self.backend_type,
        }
        try:
            response = self._create_completion(**kwargs)
        except Exception as exc:
            if (
                self.response_format is not None
                and _is_response_format_unsupported_error(exc)
            ):
                kwargs.pop("response_format", None)
                warning = "response_format_unsupported_retry_without_json_mode"
                warnings.warn(warning, RuntimeWarning, stacklevel=2)
                response = self._create_completion(**kwargs)
                self.last_response_metadata.update(
                    {
                        "response_format_enabled": False,
                        "warnings": [warning],
                    }
                )
            else:
                self.last_response_metadata.update(
                    {
                        "exception": f"{type(exc).__name__}: {exc}",
                    }
                )
                raise
        metadata = _extract_openai_metadata(response)
        if not metadata.get("model"):
            metadata["model"] = self.model_name
        metadata.setdefault("response_format_enabled", kwargs.get("response_format") is not None)
        metadata["response_format_configured"] = self.response_format is not None
        metadata["flatten_messages_for_api"] = self.flatten_messages_for_api
        metadata["backend_type"] = self.backend_type
        existing_warnings = list(self.last_response_metadata.get("warnings") or [])
        if existing_warnings:
            metadata["warnings"] = existing_warnings
        self.last_response_metadata = metadata
        return self.format_response(_extract_openai_content(response))


class LocalModelBackend(MessageFormattingMixin):
    """Backend for callables that accept the flattened local-model prompt."""

    def __init__(self, generator: Callable[..., str], **generate_kwargs: Any) -> None:
        self.generator = generator
        self.generate_kwargs = generate_kwargs
        self.last_formatted_prompt: Optional[str] = None
        self.last_response_metadata: Dict[str, Any] = {}
        self.backend_type = "local_model"

    def generate(self, messages: List[Message]) -> str:
        prompt = self.format_messages_history(messages)
        self.last_formatted_prompt = prompt
        self.last_response_metadata = {"backend_type": self.backend_type}
        return self.format_response(str(self.generator(prompt, **self.generate_kwargs)))


class GenerateResponseBackend(MessageFormattingMixin):
    """Bridge existing adapters exposing ``generate_response(messages)``."""

    def __init__(self, model_manager: Any) -> None:
        self.model_manager = model_manager
        self.model_name = getattr(model_manager, "model_id", None)
        self.last_formatted_prompt: Optional[str] = None
        self.last_response_metadata: Dict[str, Any] = {}
        self.backend_type = "local_model_generate_response"

    def generate(self, messages: List[Message]) -> str:
        prompt = self.format_messages_history(messages)
        self.last_formatted_prompt = prompt
        self.last_response_metadata = {"backend_type": self.backend_type}
        response = self.model_manager.generate_response(
            [{"role": "user", "content": prompt}]
        )
        return self.format_response(str(response))


def describe_backend(backend: Any) -> Dict[str, Any]:
    """Return a credential-free description of an instantiated backend."""
    raw_type = str(
        getattr(backend, "backend_type", backend.__class__.__name__)
    ).strip()
    if isinstance(backend, (LocalModelBackend, GenerateResponseBackend)):
        effective_type = "local"
    elif isinstance(backend, OpenAICompatibleBackend):
        effective_type = "openai_compatible"
    elif isinstance(backend, DisabledLLMBackend):
        effective_type = "disabled"
    else:
        effective_type = "custom"

    model = getattr(backend, "model_name", None)
    if model is None:
        manager = getattr(backend, "model_manager", None)
        model = getattr(manager, "model_id", None)
    return {
        "effective_backend_type": effective_type,
        "effective_model": None if model is None else str(model),
        "backend_implementation": raw_type,
    }


def _extract_openai_content(response: Any) -> str:
    if isinstance(response, dict):
        choices = response.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        return str(message.get("content", ""))
    choices = getattr(response, "choices", None)
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", "")
    return "" if content is None else str(content)


def _extract_openai_metadata(response: Any) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "finish_reason": "unknown",
        "model": None,
        "usage": {},
        "response_id": None,
    }
    if isinstance(response, dict):
        choices = response.get("choices") or []
        first_choice = choices[0] if choices else {}
        metadata["finish_reason"] = str(first_choice.get("finish_reason") or "unknown")
        metadata["model"] = response.get("model")
        metadata["response_id"] = response.get("id")
        usage = response.get("usage") or {}
        if isinstance(usage, dict):
            metadata["usage"] = {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
        return metadata

    choices = getattr(response, "choices", None) or []
    first_choice = choices[0] if choices else None
    finish_reason = getattr(first_choice, "finish_reason", None)
    metadata["finish_reason"] = str(finish_reason or "unknown")
    metadata["model"] = getattr(response, "model", None)
    metadata["response_id"] = getattr(response, "id", None)
    usage = getattr(response, "usage", None)
    if usage is not None:
        metadata["usage"] = {
            "prompt_tokens": _usage_value(usage, "prompt_tokens"),
            "completion_tokens": _usage_value(usage, "completion_tokens"),
            "total_tokens": _usage_value(usage, "total_tokens"),
        }
    return metadata


def _usage_value(usage: Any, key: str) -> Any:
    if isinstance(usage, dict):
        return usage.get(key)
    return getattr(usage, key, None)


def _is_response_format_unsupported_error(exc: Exception) -> bool:
    text = str(exc).lower()
    if "response_format" not in text:
        return False
    unsupported_markers = (
        "not support",
        "not supported",
        "unsupported",
        "invalid",
        "unknown parameter",
        "unrecognized",
    )
    return any(marker in text for marker in unsupported_markers)
