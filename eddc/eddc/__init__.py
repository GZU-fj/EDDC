"""Canonical EDDC package.

The formal workflow is local kill-chain interpretation, impact analysis,
action audit, optional strategy generation, and strategy audit.
"""

from .backends import (
    DisabledLLMBackend,
    GenerateResponseBackend,
    LocalModelBackend,
    OpenAICompatibleBackend,
)
from .action_semantics import ActionSemanticsProvider, load_action_semantics
from .observation import (
    build_defender_kill_chain_input,
    build_defender_visible_evidence,
    decode_commvector,
    format_defender_visible_evidence,
    obs_to_dict,
)
from .pipeline import (
    EDDCPipeline,
    NewEDDCPipeline,
    parse_executable_action,
    parse_json_response,
    validate_kill_chain_context,
)
from .schema import E2CPResult, EDDCResult, normalize_kill_chain_context

__all__ = [
    "EDDCPipeline",
    "EDDCResult",
    "NewEDDCPipeline",
    "E2CPResult",
    "DisabledLLMBackend",
    "GenerateResponseBackend",
    "LocalModelBackend",
    "OpenAICompatibleBackend",
    "ActionSemanticsProvider",
    "load_action_semantics",
    "build_defender_kill_chain_input",
    "build_defender_visible_evidence",
    "decode_commvector",
    "format_defender_visible_evidence",
    "obs_to_dict",
    "parse_executable_action",
    "parse_json_response",
    "validate_kill_chain_context",
    "normalize_kill_chain_context",
]
