# Modified by the EDDC project. Policy, logging and review integration.
# Source: r4wd3r/llms-are-acd, revision 4f5be259847dfcb512b904efd0e054cc4783324e.
# See docs/THIRD_PARTY.md for the upstream Apache-2.0 license and component notices.
# Paper release, 2026-11-26: English presentation or artifact portability update.
import os

from ray.rllib.policy.policy import Policy
import tqdm
import wandb
import json
import re

def safe_wandb_log(action_log):
    try:
        if wandb.run is None:
            return
        wandb.log(action_log)
    except Exception as e:
        print(f"[safe_wandb_log] wandb.log error: {e}")


def _extract_reason(response: str) -> str:
    if not response:
        return "NA"

    t = response.strip()
    t = re.sub(r"```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = t.replace("```", "").strip()

    # Try parsing the complete JSON response.
    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "reason" in obj:
                r = str(obj["reason"]).strip()
                return r if r else "NA"
        except Exception:
            pass

    # Recover from truncated JSON.
    mr = re.search(r'"reason"\s*:\s*"([^"]*)"', t, flags=re.IGNORECASE | re.DOTALL)
    if mr:
        r = mr.group(1).strip()
        return r if r else "NA"

    return "NA"

def _parse_audit_json(text: str) -> dict:
    """Parse auditor output. Always returns dict with keys reasonable(bool), audit_reason(str)."""
    fallback = {"reasonable": False, "audit_reason": "insufficient evidence"}
    if not text:
        return fallback

    t = text.strip()
    t = re.sub(r"```(?:json)?\s*", "", t, flags=re.IGNORECASE).replace("```", "").strip()

    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if not m:
        return fallback

    try:
        obj = json.loads(m.group(0))
        if not isinstance(obj, dict):
            return fallback
        if "reasonable" not in obj or "audit_reason" not in obj:
            return fallback
        # normalize
        val = obj["reasonable"]
        if isinstance(val, bool):
            reasonable = val
        elif isinstance(val, str):
            reasonable = val.strip().lower() == "true"
        else:
            reasonable = False

        audit_reason = str(obj["audit_reason"]).strip()[:120]
        if not audit_reason:
            audit_reason = "insufficient evidence"
        return {"reasonable": reasonable, "audit_reason": audit_reason}
    except Exception:
        return fallback


def _build_audit_user_msg(agent_name: str, obs_message: str, action_str: str, reason: str) -> str:
    decision = {"action": action_str, "reason": reason if reason else "NA"}
    return (
        f"AGENT_NAME: {agent_name}\n\n"
        f"# OBSERVATION\n{obs_message}\n\n"
        f"# PROPOSED_DECISION_JSON\n{json.dumps(decision, ensure_ascii=True)}"
    )

def _action_to_str(a) -> str:
    if a is None:
        return "NA"
    if isinstance(a, str):
        return a
    name = a.__class__.__name__

    host = getattr(a, "hostname", None)
    if host:
        return f"{name} host:{host}"

    # Try alternate subnet field names.
    for k in ["to_subnet", "subnet", "target_subnet", "dest_subnet"]:
        v = getattr(a, k, None)
        if v:
            return f"{name} subnet:{v}"

    return name


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


from CybORG.Simulator.Actions import (
    Sleep, Remove, Restore, DeployDecoy, Analyse
)
from CybORG.Simulator.Actions.ConcreteActions.ControlTraffic import (
    BlockTrafficZone, AllowTrafficZone
)
from CybORG.Agents.LLMAgents.llm_adapter.config_loader import ConfigLoader
from CybORG.Agents.LLMAgents.llm_adapter.utils.constants import CAGE4_SUBNETS
from CybORG.Agents.LLMAgents.llm_adapter.model_manager import ModelManager

from CybORG.Agents.LLMAgents.llm_adapter.utils.logger import Logger
from CybORG.Agents.LLMAgents.llm_adapter import obs_formatter

from CybORG.Agents.LLMAgents.config.config_vars import (
    CONFIG_MODEL_PATH, CAGE4_RULES_PROMPT_PATH, COMMVECTOR_RULES_PROMPT_PATH, STRATEGY_PROMPT_PATH,
    ENV_VAR_MODEL, ENV_VAR_PROMPT, DEBUG_MODE, BLUE_AGENT_NAME, TOTAL_STEPS_PROGRESS_BAR, 
    INCLUDE_PROMPT_CAGE4_RULES, INCLUDE_PROMPT_COMMVECTOR_RULES, CONFIG_MODEL_Auditor_PATH, STRATEGY_PROMPT_Auditor_PATH,
    ENV_VAR_MODEL_AUDITOR, ENV_VAR_PROMPT_AUDITOR,
    ACTION_USE_LOCAL_MODEL, ACTION_LOCAL_MODEL_ID,
)

# ----------------------------
# Configuration initialization
# ----------------------------
base_path = os.path.dirname(__file__)
default_config_path = os.path.join(base_path, CONFIG_MODEL_PATH)
cage4_rules_path = os.path.join(base_path, CAGE4_RULES_PROMPT_PATH)
commvector_rules_path = os.path.join(base_path, COMMVECTOR_RULES_PROMPT_PATH)
default_prompts_path = os.path.join(base_path, STRATEGY_PROMPT_PATH)
model_config = os.environ.get(ENV_VAR_MODEL, default_config_path)
strategy_prompt_path = os.environ.get(ENV_VAR_PROMPT, default_prompts_path)

# Auditor defaults
default_audit_config_path = os.path.join(base_path, CONFIG_MODEL_Auditor_PATH)
default_audit_prompts_path = os.path.join(base_path, STRATEGY_PROMPT_Auditor_PATH)

# Optional env override
audit_model_config = os.environ.get(ENV_VAR_MODEL_AUDITOR, default_audit_config_path)
audit_prompt_path = os.environ.get(ENV_VAR_PROMPT_AUDITOR, default_audit_prompts_path)


Logger.set_debug_mode(DEBUG_MODE)

_SHARED_LOCAL_MM = None


def _get_shared_local_model_manager():
    """Load the local model once and reuse it across action/audit inside this process."""
    global _SHARED_LOCAL_MM
    if _SHARED_LOCAL_MM is None:
        from CybORG.Agents.LLMAgents.eddc.local_model import LocalModelManager
        _SHARED_LOCAL_MM = LocalModelManager(ACTION_LOCAL_MODEL_ID)
    return _SHARED_LOCAL_MM


class LLMDefenderPolicy(Policy):
    def __init__(self, observation_space, action_space, config={}):
        super().__init__(observation_space, action_space, {})
        self.name = config.get("agent_name", None) 
        self.subnet = (CAGE4_SUBNETS)[int(self.name[-1])]
        self.prompts = []
        self.cage4_rules_prompt = []
        self.commvector_rules_prompt = []
        self.current_episode_messages = []
        self.last_action: str = None
        
        self._load_all_prompts()
        
        # TODO: Fix this progress bar with the correct number of steps
        self.step = 0
        self.progress_bar = tqdm.tqdm(total=TOTAL_STEPS_PROGRESS_BAR, desc="Steps")

        action_model_loaded_config = ConfigLoader.load_model_configuration(model_config)
        audit_model_loaded_config = ConfigLoader.load_model_configuration(audit_model_config)

        if ACTION_USE_LOCAL_MODEL:
            try:
                local_mm = _get_shared_local_model_manager()
                self.model_manager = local_mm
                self.audit_model_manager = local_mm
                Logger.info(f"[LOCAL] {self.name} action/audit model switched to local model: {ACTION_LOCAL_MODEL_ID}")
            except Exception as e:
                Logger.error(f"[LOCAL] Failed to initialize local action model ({ACTION_LOCAL_MODEL_ID}): {e}")
                Logger.info("[LOCAL] Falling back to configured model backends for action/audit.")
                self.model_manager = ModelManager(action_model_loaded_config)
                self.audit_model_manager = ModelManager(audit_model_loaded_config)
        else:
            self.model_manager = ModelManager(action_model_loaded_config)
            self.audit_model_manager = ModelManager(audit_model_loaded_config)

        self.audit_prompts = ConfigLoader.load_prompts(audit_prompt_path)

    """Policy extension."""
    def extract_action(self, response: str):
        """Extract and create the appropriate action from the LLM's response.

        Expected structure (ideal):
          {"action":"ActionName host:<hostname>","reason":"...","reasonable":true}

        This function is robust to:
        - ```json fences
        - extra text before/after JSON
        - missing fields (e.g., no reasonable)
        - partially truncated JSON (falls back to regex extraction)
        """

        actions = [
            "action_invalid", "error_action_extraction", "remove", "restore",
            "blocktrafficzone", "allowtrafficzone", "deploydecoy", "analyse", "sleep"
        ]
        action_log = {f"{self.name}_{action}": 0 for action in actions}

        def _log_and_sleep(kind: str, msg: str):
            Logger.debug(msg)
            self.last_action = "Sleep"
            action_log[f"{self.name}_{kind}"] = 1
            safe_wandb_log(action_log)
            return Sleep()

        try:
            Logger.debug(f"Processing response: {response}")

            # 1) Normalize / strip code fences
            text = response.strip()
            # remove ```json ... ``` fences
            text = re.sub(r"```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = text.replace("```", "").strip()

            # 2) Try to extract a JSON object substring {...}
            obj = None
            m = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if m:
                candidate = m.group(0)
                try:
                    obj = json.loads(candidate)
                except json.JSONDecodeError:
                    obj = None

            # 3) If JSON parse failed, fall back to regex extraction
            action_str = None
            if isinstance(obj, dict):
                action_str = obj.get("action")
            if not action_str:
                # try to extract "action":"...." even from partial text
                m2 = re.search(r'"action"\s*:\s*"([^"]+)"', text, flags=re.IGNORECASE | re.DOTALL)
                if m2:
                    action_str = m2.group(1)

            if not action_str:
                return _log_and_sleep("error_action_extraction",
                                      "Could not extract action field; defaulting to Sleep")

            lower_action = str(action_str).lower()

            # 4) Extract parameters from action string (robust to newlines/spaces)
            hostname = None
            target_subnet = None

            m_host = re.search(r"host:\s*([A-Za-z0-9_\-]+)", lower_action)
            if m_host:
                hostname = m_host.group(1).strip()
                Logger.debug(f"Extracted hostname: {hostname}")

            m_subnet = re.search(r"subnet:\s*([A-Za-z0-9_\-]+)", lower_action)
            if m_subnet:
                target_subnet = m_subnet.group(1).strip()
                Logger.debug(f"Extracted subnet: {target_subnet}")

            # 5) (Optional) Ensure reasonable exists for downstream eval/logging
            # Not used for environment action execution, but prevents "missing reasonable" issues.
            # If JSON exists and lacks reasonable, add a conservative default.
            if isinstance(obj, dict) and "reasonable" not in obj:
                # conservative default: high-impact actions default to False, others True
                if ("restore" in lower_action) or ("blocktrafficzone" in lower_action):
                    obj["reasonable"] = False
                else:
                    obj["reasonable"] = True

            # 6) Map actions to environment action objects
            if "remove" in lower_action and hostname:
                action_log[f"{self.name}_remove"] = 1
                safe_wandb_log(action_log)
                Logger.debug(f"Creating Remove action with hostname: {hostname}")
                self.last_action = f"Remove host:{hostname}"
                return Remove(session=0, agent=self.name, hostname=hostname)

            if "restore" in lower_action and hostname:
                action_log[f"{self.name}_restore"] = 1
                safe_wandb_log(action_log)
                Logger.debug(f"Creating Restore action with hostname: {hostname}")
                self.last_action = f"Restore host:{hostname}"
                return Restore(session=0, agent=self.name, hostname=hostname)

            if "blocktrafficzone" in lower_action and target_subnet:
                action_log[f"{self.name}_blocktrafficzone"] = 1
                safe_wandb_log(action_log)
                Logger.debug(f"Creating BlockTrafficZone action with subnet: {target_subnet}")
                self.last_action = f"BlockTrafficZone subnet:{target_subnet}"
                return BlockTrafficZone(session=0, agent=self.name, from_subnet=self.subnet,
                                        to_subnet=target_subnet)

            if "allowtrafficzone" in lower_action and target_subnet:
                action_log[f"{self.name}_allowtrafficzone"] = 1
                safe_wandb_log(action_log)
                Logger.debug(f"Creating AllowTrafficZone action with subnet: {target_subnet}")
                self.last_action = f"AllowTrafficZone subnet:{target_subnet}"
                return AllowTrafficZone(session=0, agent=self.name, from_subnet=self.subnet,
                                        to_subnet=target_subnet)

            if "deploydecoy" in lower_action and hostname:
                action_log[f"{self.name}_deploydecoy"] = 1
                safe_wandb_log(action_log)
                Logger.debug(f"Creating DeployDecoy action with hostname: {hostname}")
                self.last_action = f"DeployDecoy host:{hostname}"
                return DeployDecoy(session=0, agent=self.name, hostname=hostname)

            if "analyse" in lower_action and hostname:
                action_log[f"{self.name}_analyse"] = 1
                safe_wandb_log(action_log)
                Logger.debug(f"Creating Analyse action with hostname: {hostname}")
                self.last_action = f"Analyse host:{hostname}"
                return Analyse(session=0, agent=self.name, hostname=hostname)

            if "sleep" in lower_action:
                self.last_action = "Sleep"
                action_log[f"{self.name}_sleep"] = 1
                safe_wandb_log(action_log)
                Logger.debug("Creating Sleep action")
                return Sleep()

            # 7) No valid action pattern found / missing parameters
            return _log_and_sleep("action_invalid",
                                  "No valid action pattern or missing required parameters; defaulting to Sleep")

        except Exception as e:
            Logger.error(f"Error extracting action: {e}. Defaulting to Sleep.")
            self.last_action = "Sleep"
            action_log[f"{self.name}_error_action_extraction"] = 1
            safe_wandb_log(action_log)
            return Sleep()


    def _load_all_prompts(self):
        """
        1. Load strategy prompt
        2. If rules, add additional context messages
        2. Load rule prompts 
        """
        strategy_prompt = ConfigLoader.load_prompts(strategy_prompt_path)
        
        self.prompts = self._init_strategy_prompt(strategy_prompt)
        if INCLUDE_PROMPT_CAGE4_RULES:
            self.cage4_rules_prompt = ConfigLoader.load_prompts(cage4_rules_path)
        if INCLUDE_PROMPT_COMMVECTOR_RULES:
            self.commvector_rules_prompt = ConfigLoader.load_prompts(commvector_rules_path)

    def _init_strategy_prompt(self, prompt: list[dict]):
        msg = f"AGENT_NAME: {self.name}\n"
        # The following works if we decide to use different prompts to describe rules and instructions
        if INCLUDE_PROMPT_CAGE4_RULES:
            msg += f"You will find the rules of the environment under `# ENVIRONMENT RULES`. "
        if INCLUDE_PROMPT_COMMVECTOR_RULES:
            msg += f"You will find the structure of the communication vectors under `# COMMVECTOR FORMAT`. "
        msg += "Prioritize this `# DESCRIPTION` section to generate your answer. Remember your `AGENT_NAME` is the BLUE AGENT you are. \n"
        msg += "IMPORTANT: Return ONLY ONE action from `## AVAILABLE ACTIONS`\n"
        msg += "# INSTRUCTIONS\n"
        
        prompt[0]["content"] = msg + prompt[0].get("content")
        return prompt

    def audit_decision(self, obs_message: str, action_str: str, reason: str) -> dict:
        try:
            if not self.audit_prompts:
                return {"reasonable": False, "audit_reason": "insufficient evidence"}

            user_msg = _build_audit_user_msg(self.name, obs_message, action_str, reason)
            messages = list(self.audit_prompts) + [{"role": "user", "content": user_msg}]


            audit_raw = self.audit_model_manager.generate_response(messages)  # Generate the audit response.
            audit_obj = _parse_audit_json(audit_raw)
            audit_obj["audit_raw"] = audit_raw
            return audit_obj
        except Exception as e:
            Logger.error(f"Audit failed: {e}")
            return {"reasonable": False, "audit_reason": "insufficient evidence"}

    def get_audit_decision(self, obs: dict, action_obj, reason: str = "NA") -> dict:
        """
        obs is the observation dictionary used by compute_single_action.
        action_obj is a simulator Action or its string representation.
        reason is optional and usually NA for DRL.
        """
        try:
            obs_message = obs_formatter.format_observation(obs, self.last_action, self.name)

            # Prefer the readable action string with its arguments.
            action_str = None
            action_str = _action_to_str(action_obj)

            audit = self.audit_decision(obs_message, action_str, reason or "NA")
            return audit
        except Exception as e:
            Logger.error(f"get_audit_decision failed: {e}")
            return {"reasonable": False, "audit_reason": "insufficient evidence"}

    # def extract_action(self, response: str):
    #     """Extract and create the appropriate action from the LLM's response.
    #
    #     Args:
    #         response (str): The response from the LLM.
    #             Expected structure is {"action": "action_name host:<hostname>", "reason": "reason_for_action"}
    #     """
    #
    #     actions = [
    #         "action_invalid", "error_action_extraction", "remove", "restore",
    #         "blocktrafficzone", "allowtrafficzone", "deploydecoy", "analyse", "sleep"
    #     ]
    #
    #     action_log = {f"{self.name}_{action}": 0 for action in actions}
    #
    #     try:
    #         Logger.debug(f"Processing response: {response}")
    #         lower_response = response.lower()
    #
    #         # Extract the action from the response
    #
    #         response_action = lower_response.split("action\":")[1].split(",")[0].strip().strip('"')
    #         lower_response_action = response_action.lower()
    #
    #         # Initialize parameters
    #         hostname = None
    #         target_subnet = None
    #
    #         # Extract hostname parameter
    #         if "host:" in lower_response_action:
    #             hostname = lower_response_action.split("host:")[1].split()[0].strip().strip('"')
    #             Logger.debug(f"Extracted hostname: {hostname}")
    #
    #         # Extract subnet parameter
    #         if "subnet:" in lower_response_action:
    #             target_subnet = lower_response_action.split("subnet:")[1].split()[0].strip().strip('"')
    #             Logger.debug(f"Extracted subnet: {target_subnet}")
    #
    #         # Map actions to their required parameters
    #         if "remove" in lower_response_action and hostname:
    #             action_log[f"{self.name}_remove"] = 1
    #             safe_wandb_log(action_log)
    #             Logger.debug(f"Creating Remove action with hostname: {hostname}")
    #             self.last_action = f"Remove host:{hostname}"
    #             return Remove(session=0, agent=self.name, hostname=hostname)
    #
    #         elif "restore" in lower_response_action and hostname:
    #             action_log[f"{self.name}_restore"] = 1
    #             safe_wandb_log(action_log)
    #             Logger.debug(f"Creating Restore action with hostname: {hostname}")
    #             self.last_action = f"Restore host:{hostname}"
    #             return Restore(session=0, agent=self.name, hostname=hostname)
    #
    #         elif "blocktrafficzone" in lower_response_action and target_subnet:
    #             action_log[f"{self.name}_blocktrafficzone"] = 1
    #             safe_wandb_log(action_log)
    #             Logger.debug(f"Creating BlockTrafficZone action with subnet: {target_subnet}")
    #             self.last_action = f"BlockTrafficZone subnet:{target_subnet}"
    #             return BlockTrafficZone(session=0, agent=self.name, from_subnet=self.subnet, to_subnet=target_subnet)
    #
    #         elif "allowtrafficzone" in lower_response_action and target_subnet:
    #             action_log[f"{self.name}_allowtrafficzone"] = 1
    #             safe_wandb_log(action_log)
    #             Logger.debug(f"Creating AllowTrafficZone action with subnet: {target_subnet}")
    #             self.last_action = f"AllowTrafficZone subnet:{target_subnet}"
    #             return AllowTrafficZone(session=0, agent=self.name, from_subnet=self.subnet, to_subnet=target_subnet)
    #
    #         elif "deploydecoy" in lower_response_action and hostname:
    #             action_log[f"{self.name}_deploydecoy"] = 1
    #             safe_wandb_log(action_log)
    #             Logger.debug(f"Creating DeployDecoy action with hostname: {hostname}")
    #             self.last_action = f"DeployDecoy host:{hostname}"
    #             return DeployDecoy(session=0, agent=self.name, hostname=hostname)
    #
    #         elif "analyse" in lower_response_action and hostname:
    #             action_log[f"{self.name}_analyse"] = 1
    #             safe_wandb_log(action_log)
    #             Logger.debug(f"Creating Analyse action with hostname: {hostname}")
    #             self.last_action = f"Analyse host:{hostname}"
    #             return Analyse(session=0, agent=self.name, hostname=hostname)
    #         elif "sleep" in lower_response_action:
    #             #FIXME: Add logging for sleep action
    #             self.last_action = "Sleep"
    #             action_log[f"{self.name}_sleep"] = 1
    #             safe_wandb_log(action_log)
    #             Logger.debug("Creating Sleep action")
    #             return Sleep()
    #         # If no valid action found or missing required parameters
    #         action_log[f"{self.name}_action_invalid"] = 1
    #         safe_wandb_log(action_log)
    #         Logger.debug("No valid action pattern found or missing required parameters, defaulting to Sleep")
    #         self.last_action = "Sleep"
    #         return Sleep()
    #
    #     except Exception as e:
    #         Logger.error(f"Error extracting action: {e}. Defaulting to Sleep.")
    #         self.last_action = "Sleep"
    #         action_log[f"{self.name}_error_action_extraction"] = 1
    #         safe_wandb_log(action_log)
    #
    #         return Sleep()

    # Use 512 tokens for action selection and 4096 for audit and explanation by default.
    _ACTION_MAX_NEW_TOKENS = _env_int("CAGE4_ACTION_MAX_NEW_TOKENS", 512)

    def generate_response(self, messages):
        """Generate a response from the LLM based on the conversation history."""
        response = self.model_manager.generate_response(
            messages,
            max_new_tokens=self._ACTION_MAX_NEW_TOKENS,
        )

        return response

    def compute_single_action(self, obs=None, prev_action=None, **kwargs):
        """Process a single observation and return corresponding action."""
        #TODO: This is currently sending all the prompts in the config file every episode. 
        Logger.new_episode()
        obs_message = obs_formatter.format_observation(obs, self.last_action, self.name)
        self.current_episode_messages = []
        response = ""
        
        if self.prompts:
            self.current_episode_messages.append(self.prompts[0])
            if INCLUDE_PROMPT_CAGE4_RULES:
                self.current_episode_messages.append(self.cage4_rules_prompt[0])
            if INCLUDE_PROMPT_COMMVECTOR_RULES:
                self.current_episode_messages.append(self.commvector_rules_prompt[0])
            self.current_episode_messages.append({"role": "user", "content": obs_message})
            response = self.generate_response(self.current_episode_messages)

        # If there are multiple prompts, continue the conversation
        if len(self.prompts) > 1 and not INCLUDE_PROMPT_CAGE4_RULES and not INCLUDE_PROMPT_COMMVECTOR_RULES:
            Logger.info("Continuing conversation with additional prompts")
            for prompt in self.prompts[1:]:
                assistant_response = {"role": "assistant", "content": response} # Save the previous assistant response
                self.current_episode_messages.append(assistant_response)
                self.current_episode_messages.append(prompt)
                response = self.generate_response(self.current_episode_messages)

        # Save the final assistant response
        # Invoke the audit when needed.
        self._save_prompt_to_file(self.current_episode_messages)

        assistant_response = {"role": "assistant", "content": response} # Save the previous assistant response
        self.current_episode_messages.append(assistant_response)
        
        # Log the complete conversation for debugging
        Logger.success("Conversation:")
        for msg in self.current_episode_messages:
            if INCLUDE_PROMPT_CAGE4_RULES:
                if msg == self.cage4_rules_prompt[0]:
                    Logger.conversation_message(msg["role"], "[CAGE4_RULES PROMPT]")
                    continue
            if INCLUDE_PROMPT_COMMVECTOR_RULES:
                if msg == self.commvector_rules_prompt[0]:
                    Logger.conversation_message(msg["role"], "[COMMUNICATION VECTOR RULES PROMPT]")
                    continue
            Logger.conversation_message(msg["role"], msg["content"])
        Logger.success("Conversation complete")
        Logger.success(f"Final Assistant response:\n[ASSISTANT] {response}")


        reason = "NA"
        try:
            action = self.extract_action(response)
            reason = _extract_reason(response)
        except Exception as e:
            Logger.error(f"Error extracting action, defaulting to Sleep: {e}")
            action = Sleep()


        # Log the final action
        Logger.success(f"Final action: {action.__class__.__name__}")

        self.step += 1
        self.progress_bar.update(1)

        info = {
            "reason": reason,
            "raw_response": response,  # Keep the raw response to diagnose truncation.
        }

        return action, [], info

    def compute_actions(self, obs_batch, state_batches=None, prev_action_batch=None,
                       prev_reward_batch=None, info_batch=None, episodes=None, **kwargs):
        """Process multiple observations and return corresponding actions."""
        actions = []
        state_out = []
        info_out = {}

        print(f"\nProcessing batch of {len(obs_batch)} observations")

        for i, obs in enumerate(obs_batch):
            action, state, info = self.compute_single_action(
                obs,
                state_batches[i] if state_batches else None,
                prev_action_batch[i] if prev_action_batch is not None else None,
                prev_reward_batch[i] if prev_reward_batch is not None else None,
                info_batch[i] if info_batch else None
            )
            actions.append(action)
            if state:
                state_out.append(state)
            if info:
                for k, v in info.items():
                    if k not in info_out:
                        info_out[k] = []
                    info_out[k].append(v)

        print(f"Batch processing complete. Actions generated: {len(actions)}")
        return actions, state_out, info_out

    def _save_prompt_to_file(self, messages, filename="debug_prompt.txt"):
        """Save the prompt to a file."""
        with open(filename, 'w', encoding='utf-8') as f:
            for i, msg in enumerate(messages):
                f.write(f"\n{'=' * 60}\n")
                f.write(f"Message {i} - Role: {msg['role']}\n")
                f.write(f"{'=' * 60}\n")
                f.write(msg['content'])
                f.write("\n\n")
        print(f"Prompt saved to {filename}")


# TODO: Are we using these methods?
    def get_weights(self):
        return None

    def set_weights(self, weights):
        pass
