# Paper release, 2026-11-26: English presentation or artifact portability update.

from CybORG.Agents.LLMAgents.config.config_vars import (
    CONFIG_MODEL_PATH, ENV_VAR_MODEL, DEBUG_MODE, BLUE_AGENT_NAME,
    ALL_LLM_AGENTS, NO_LLM_AGENTS
)
import os

print("CONFIG_MODEL_PATH =", CONFIG_MODEL_PATH)
print("ENV_VAR_MODEL    =", ENV_VAR_MODEL)
print("CAGE4_MODEL_CONFIG =", os.getenv(ENV_VAR_MODEL))
print("BLUE_AGENT_NAME  =", BLUE_AGENT_NAME)
print("ALL_LLM_AGENTS   =", ALL_LLM_AGENTS)
print("NO_LLM_AGENTS    =", NO_LLM_AGENTS)
print("DEBUG_MODE       =", DEBUG_MODE)
