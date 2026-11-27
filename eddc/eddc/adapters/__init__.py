# -*- coding: utf-8 -*-
"""
eddc.adapters — LLM backend adapter layer.

Provides a unified interface for different LLM backends:
  - OpenAIAdapter:     OpenAI-compatible API (GPT-4, local vLLM, etc.)
  - LocalModelAdapter: HuggingFace local model
  - AdapterConfigLoader: YAML config + prompt loader
"""
from eddc.adapters.openai_adapter import OpenAIAdapter
from eddc.adapters.local_adapter import LocalModelAdapter
from eddc.adapters.config_loader import AdapterConfigLoader

__all__ = ["OpenAIAdapter", "LocalModelAdapter", "AdapterConfigLoader"]
