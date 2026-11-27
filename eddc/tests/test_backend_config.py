from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[2]
EDDC_ROOT = ROOT / "eddc"
if str(EDDC_ROOT) not in sys.path:
    sys.path.insert(0, str(EDDC_ROOT))

from eddc.backends import OpenAICompatibleBackend  # noqa: E402
from eddc.pipeline import (  # noqa: E402
    EDDCPipeline,
    STEP_AUDIT,
    _backend_from_config,
    _stage_backends_from_config,
)


class RecordingCompletions:
    def __init__(self) -> None:
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "id": "test-response",
            "model": kwargs["model"],
            "choices": [
                {
                    "message": {"content": "{}"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }


class OpenAICompatibleBackendConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.completions = RecordingCompletions()
        self.client = SimpleNamespace(
            chat=SimpleNamespace(completions=self.completions)
        )
        openai_module = ModuleType("openai")
        openai_module.OpenAI = mock.Mock(return_value=self.client)
        self.openai_patch = mock.patch.dict(sys.modules, {"openai": openai_module})
        self.openai_patch.start()

    def tearDown(self) -> None:
        self.openai_patch.stop()

    def test_unconfigured_extra_generate_kwargs_preserves_old_behavior(self):
        backend = _backend_from_config(
            {"type": "openai_compatible", "model": "test-model"}
        )

        self.assertIsInstance(backend, OpenAICompatibleBackend)
        self.assertEqual(backend.extra_generate_kwargs, {})

    def test_mapping_is_expanded_into_openai_compatible_backend(self):
        backend = _backend_from_config(
            {
                "type": "openai_compatible",
                "model": "test-model",
                "extra_generate_kwargs": {
                    "top_p": 0.8,
                    "extra_body": {"provider_option": True},
                },
            }
        )

        self.assertEqual(
            backend.extra_generate_kwargs,
            {"top_p": 0.8, "extra_body": {"provider_option": True}},
        )

    def test_deepseek_config_sends_thinking_disabled(self):
        with (EDDC_ROOT / "configs" / "deepseek_api.yml").open(
            "r", encoding="utf-8"
        ) as handle:
            config = yaml.safe_load(handle)

        backend = _backend_from_config(config["backend"])
        backend.generate([{"role": "user", "content": "test"}])

        self.assertEqual(
            self.completions.calls[0]["extra_body"],
            {"thinking": {"type": "disabled"}},
        )

    def test_audit_stage_copy_inherits_extra_kwargs_and_token_override(self):
        with (EDDC_ROOT / "configs" / "deepseek_api.yml").open(
            "r", encoding="utf-8"
        ) as handle:
            backend_config = yaml.safe_load(handle)["backend"]

        primary = _backend_from_config(backend_config)
        stage_backends = _stage_backends_from_config(backend_config, primary)
        audit = stage_backends[STEP_AUDIT]

        self.assertEqual(set(stage_backends), {STEP_AUDIT})
        self.assertEqual(primary.max_tokens, 3072)
        self.assertEqual(audit.max_tokens, 4096)
        self.assertIs(audit.extra_generate_kwargs, primary.extra_generate_kwargs)
        self.assertEqual(
            audit.extra_generate_kwargs["extra_body"]["thinking"]["type"],
            "disabled",
        )

    def test_non_mapping_extra_generate_kwargs_raises_value_error(self):
        with self.assertRaisesRegex(
            ValueError,
            "backend.extra_generate_kwargs must be a YAML mapping",
        ):
            _backend_from_config(
                {
                    "type": "openai_compatible",
                    "model": "test-model",
                    "extra_generate_kwargs": ["not", "a", "mapping"],
                }
            )

    def test_local_model_config_is_unaffected(self):
        config = {
            "backend": {
                "type": "openai_compatible",
                "extra_generate_kwargs": {"extra_body": {"provider_option": True}},
            },
            "local_model": {
                "enabled": True,
                "model_id": "local/test-model",
                "max_new_tokens": 1024,
            },
        }
        manager = object()

        with mock.patch(
            "eddc.adapters.local_adapter.LocalModelAdapter",
            return_value=manager,
        ) as adapter:
            result = EDDCPipeline._local_model_from_config(config)

        self.assertIs(result, manager)
        adapter.assert_called_once_with(
            "local/test-model",
            device=None,
            max_tokens=1024,
            max_input_tokens=None,
            temperature=0.0,
            repetition_penalty=1.05,
            load_in_8bit=False,
            load_in_4bit=False,
        )


if __name__ == "__main__":
    unittest.main()
