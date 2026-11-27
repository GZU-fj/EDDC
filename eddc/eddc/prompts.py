from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Union


Message = Dict[str, str]


def load_prompt_messages(prompt_path: Union[str, Path]) -> List[Message]:
    """Load prompt YAML from a message list or a ``prompts`` mapping."""
    with Path(prompt_path).open("r", encoding="utf-8") as handle:
        import yaml

        parsed = yaml.safe_load(handle)
    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, dict):
        items = parsed.get("prompts", [])
    else:
        items = []
    messages = []
    for item in items:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip()
        content = str(item.get("content", "")).strip()
        if role and content:
            messages.append({"role": role, "content": content})
    return messages


def build_agent_system_prompt(agent_name: str, prompt_messages: Iterable[Message]) -> str:
    prefix = (
        f"AGENT_NAME: {agent_name}\n"
        "Return exactly the structured format requested below. "
        "For JSON tasks, return only one valid JSON object.\n"
        "# INSTRUCTIONS\n"
    )
    body = "\n\n".join(
        message.get("content", "").strip()
        for message in prompt_messages
        if message.get("content", "").strip()
    )
    return prefix + body


def resolve_config_path(config_path: Union[str, Path], raw_path: Union[str, Path]) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return Path(config_path).resolve().parent / path
