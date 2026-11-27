# -*- coding: utf-8 -*-
"""
eddc.adapters.openai_adapter — OpenAI-compatible API adapter.

Supports GPT-4, GPT-3.5-turbo, and any OpenAI-compatible local server
(e.g., vLLM, LM Studio, Ollama with OpenAI-compatible mode).

Config YAML keys (model_config):
  api_key:      str  (or set OPENAI_API_KEY env var)
  base_url:     str  (optional, for local servers)
  model:        str  (e.g. "gpt-4o-mini")
  temperature:  float (default 0.0)
  max_tokens:   int  (default 512)
  timeout:      int  (default 30)
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List


class OpenAIAdapter:
    """
    Thin wrapper around openai.OpenAI (v1.x SDK).

    Retries up to 3 times on transient errors (rate limit, timeout).
    """

    MAX_RETRIES = 3
    RETRY_DELAY = 2.0  # seconds

    def __init__(self, config: Dict[str, Any]):
        try:
            import openai
        except ImportError as e:
            raise ImportError("openai package required: pip install openai") from e

        api_key = config.get("api_key") or os.environ.get("OPENAI_API_KEY", "")
        base_url = config.get("base_url") or None

        self.model = config.get("model", "gpt-4o-mini")
        self.temperature = float(config.get("temperature", 0.0))
        self.max_tokens = int(config.get("max_tokens", 512))
        self.timeout = int(config.get("timeout", 30))

        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url

        self._client = openai.OpenAI(**kwargs)

    def generate_response(self, messages: List[Dict[str, str]]) -> str:
        """
        Call the OpenAI chat completion API.

        Args:
            messages: list of {"role": ..., "content": ...}

        Returns:
            model response text (str), or error string on failure
        """
        last_exc = None
        for attempt in range(self.MAX_RETRIES):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=self.timeout,
                )
                content = resp.choices[0].message.content
                return content.strip() if content else ""
            except Exception as e:
                last_exc = e
                err_str = str(e).lower()
                if any(kw in err_str for kw in ("rate", "timeout", "connection", "503", "429")):
                    wait = self.RETRY_DELAY * (attempt + 1)
                    print(f"[OpenAIAdapter] Retry {attempt+1}/{self.MAX_RETRIES} after {wait}s: {e}")
                    time.sleep(wait)
                else:
                    break
        return f"ERROR: {last_exc}"
