# Modified by the EDDC project. Configuration settings.
# Source: r4wd3r/llms-are-acd, revision 4f5be259847dfcb512b904efd0e054cc4783324e.
# See docs/THIRD_PARTY.md for the upstream Apache-2.0 license and component notices.
# Paper release, 2026-11-26: English presentation or artifact portability update.
# =====================================================================
# Submission information.
# =====================================================================
SUB_NAME = "LLM and RL Agent + explanation"                        # Submitter.
SUB_TEAM = "GZU"        # Team.
SUB_TECHNIQUE = "LLM+RL"                              # Technique.

# =====================================================================
# LLM agent selection.
# =====================================================================
# Name of the blue agent controlled by the language model.
# Supported values range from blue_agent_0 to blue_agent_4.
# Applies when ALL_LLM_AGENTS is False.
BLUE_AGENT_NAME = "blue_agent_4"

# =====================================================================
# LLM switches.
# =====================================================================

# Enable LLM action selection.
# True delegates blue action selection to the LLM.
# False uses the non-LLM policy.
ENABLE_LLM_ACTION_DECISION = False

# Enable action explanations.
# True enables analysis, audit, kill-chain and EDDC explanations.
# False performs action selection only.
ENABLE_LLM_ACTION_EXPLANATION = False

# Using the LLM for every blue agent can increase inference time fivefold.
# True uses the LLM for all five blue agents.
# False uses the LLM only for BLUE_AGENT_NAME.
# Mutually exclusive with NO_LLM_AGENTS.
ALL_LLM_AGENTS = False

# Use only non-LLM agents, including DRL or Sleep policies.
# True disables LLM action selection.
# Mutually exclusive with ALL_LLM_AGENTS.
NO_LLM_AGENTS = False

# =====================================================================
# Action model configuration.
# =====================================================================

# Action model configuration relative to LLMAgents/.
CONFIG_MODEL_PATH = "config/model/deepseek-v3-Action.yml"

# Load the strategy prompt last so it can override base prompts.
STRATEGY_PROMPT_PATH = "config/prompts/fyj_prompts/fyj_Action_Prompts.yml"

# Environment variables for overriding model and prompt paths.
ENV_VAR_MODEL = "CAGE4_MODEL_CONFIG"     # Override CONFIG_MODEL_PATH.
ENV_VAR_PROMPT = "CAGE4_PROMPTS_CONFIG"  # Override STRATEGY_PROMPT_PATH.

# =====================================================================
# Auditor model configuration.
# =====================================================================

# Auditor model configuration path.
CONFIG_MODEL_Auditor_PATH = "config/model/deepseek-v3-Auditor.yml"

# Auditor strategy prompt path.
STRATEGY_PROMPT_Auditor_PATH = "config/prompts/fyj_prompts/fyj_Auditor_Prompt.yml"

# Auditor environment variables.
ENV_VAR_MODEL_AUDITOR = "CAGE4_AUDITOR_MODEL_CONFIG"
ENV_VAR_PROMPT_AUDITOR = "CAGE4_AUDITOR_PROMPT_PATH"

# =====================================================================
# Analysis model configuration.
# =====================================================================

# Analysis model configuration, currently shared with the auditor.
CONFIG_MODEL_Analysis_PATH = "config/model/deepseek-v3-Auditor.yml"

# Analysis strategy prompt.
STRATEGY_PROMPT_Analysis_PATH = "config/prompts/fyj_prompts/fyj_Analysis_Prompt.yml"

# Analysis environment variables.
ENV_VAR_MODEL_ANALYSIS = "CAGE4_ANALYSIS_MODEL_CONFIG"
ENV_VAR_PROMPT_ANALYSIS = "CAGE4_ANALYSIS_PROMPT_PATH"

# =====================================================================
# Kill-chain model configuration.
# =====================================================================

# Kill-chain model configuration, currently shared with the auditor.
CONFIG_MODEL_Killing_PATH = "config/model/deepseek-v3-Auditor.yml"

# Kill-chain strategy prompt.
STRATEGY_PROMPT_Killing_PATH = "config/prompts/fyj_prompts/fyj_Killing_Prompt.yml"

# Kill-chain environment variables.
ENV_VAR_MODEL_Killing = "CAGE4_KILLING_MODEL_CONFIG"
ENV_VAR_PROMPT_Killing = "CAGE4_KILLING_PROMPT_PATH"

# =====================================================================
# Legacy prompt controls retained for compatibility.
# =====================================================================

# Legacy switch for CAGE-4 rules in prompts.
INCLUDE_PROMPT_CAGE4_RULES = False

# Legacy switch for communication-vector rules.
INCLUDE_PROMPT_COMMVECTOR_RULES = False

# Legacy communication-vector rules prompt.
COMMVECTOR_RULES_PROMPT_PATH = "config/prompts/env_rules/commvector_rules.yml"

# Legacy CAGE-4 rules prompt, originally loaded first.
CAGE4_RULES_PROMPT_PATH = "config/prompts/env_rules/cage4_rules_v2.yml"

# =====================================================================
# EDDC configuration for this integration.
# =====================================================================

# Enable the closed-loop decision gate.
EDDC_ENABLED = False

# Enable LIME semantic translation for high-risk actions.
EDDC_USE_LIME = False

# Enable combined kill-chain, counterfactual and verdict auditing.
EDDC_USE_AUDIT = False

# EDDC model and prompt paths relative to LLMAgents/.
CONFIG_MODEL_EDDC_PATH = "config/model/deepseek-v3-EDDC.yml"                                   # EDDC model configuration.
EDDC_TRANSLATOR_PROMPT_PATH = "config/prompts/eddc/eddc_semantic_translator_prompt.yml"        # Semantic translation prompt.
EDDC_UNIFIED_AUDIT_PROMPT_PATH = "config/prompts/eddc/eddc_unified_audit_prompt.yml"           # Unified audit prompt.

# Environment variable for enabling EDDC.
ENV_VAR_EDDC_ENABLED = "CAGE4_EDDC_ENABLED"

# High-risk action types that trigger LIME translation.
EDDC_HIGH_RISK_ACTIONS = {"Restore", "BlockTrafficZone"}

# Safe fallback for a veto or downgrade.
EDDC_SAFE_FALLBACK = "Analyse"

# Logical consistency score threshold for automatic approval.
# Approve when logical_consistency_score reaches this threshold.
# A sufficiently high score retains the DRL action after a downgrade recommendation.
EDDC_AUTO_APPROVE_LCS_THRESHOLD = 0.5

# Approve low-risk actions without an LLM audit.
EDDC_LOW_RISK_AUTO_APPROVE = {"Monitor", "Analyse", "DeployDecoy", "Sleep"}

# EDDC inference backend.
# True uses the local Hugging Face GPU model named by EDDC_LOCAL_MODEL_ID.
# False uses the API backend.
EDDC_USE_LOCAL_MODEL = True

# Hugging Face model ID or local directory.
EDDC_LOCAL_MODEL_ID = "kimhammar/LLMIncidentResponse"

# =====================================================================
# Local action model.
# =====================================================================

# Use a local model for action selection.
# True selects the local model instead of the API in CONFIG_MODEL_PATH.
# False uses the API backend.
ACTION_USE_LOCAL_MODEL = True

# Default to the EDDC local model to share GPU memory.
# Accept a Hugging Face model ID or local directory.
ACTION_LOCAL_MODEL_ID = EDDC_LOCAL_MODEL_ID

# =====================================================================
# Debugging and progress display.
# =====================================================================

# Enable verbose debug output.
DEBUG_MODE = True

# Total steps shown in the progress bar.
TOTAL_STEPS_PROGRESS_BAR = 1000
