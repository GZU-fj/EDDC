# -*- coding: utf-8 -*-
"""
eddc.adapters.config_loader — YAML config and prompt loader.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

import yaml


class AdapterConfigLoader:
    """Load model config and prompt YAML files."""

    @staticmethod
    def load(path: str) -> Dict[str, Any]:
        """Load a YAML file and return as dict."""
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    @staticmethod
    def load_prompts(path: str) -> List[Dict[str, str]]:
        """
        Load a prompt YAML file.

        Expected YAML format:
          - role: system
            content: "You are ..."
          - role: user
            content: "..."   # optional template message

        Returns a list of {"role": ..., "content": ...} dicts.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if isinstance(data, list):
            return [{"role": str(m["role"]), "content": str(m["content"])} for m in data]
        if isinstance(data, dict):
            # Support flat format: {system: "...", user: "..."}
            msgs = []
            for role in ("system", "user", "assistant"):
                if role in data:
                    msgs.append({"role": role, "content": str(data[role])})
            return msgs
        return []
