#!/usr/bin/env python3
"""Exercise standalone draft-model method selection without GPUs or vLLM."""

import importlib
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest


MOD = Path(__file__).resolve().parents[1] / "mods/qwen35-draft-model/run.sh"

# The qwen3_5 normalization section and the draft-override selection from the
# installed vLLM artifact. The surrounding stub supplies only the configuration
# objects those sections need.
SOURCE = '''\
import functools
from collections.abc import Callable
from typing import Any, Literal, get_args

MTPModelTypes = Literal[
    "qwen3_5_mtp",
    "qwen3_5_moe_mtp",
    "deepseek_mtp",
    "inkling_mtp",
]

HfOverrides = Any


class PretrainedConfig:
    """CPU-only stand-in for transformers.PretrainedConfig."""

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def update(self, values):
        for key, value in dict(values).items():
            setattr(self, key, value)


def get_hf_text_config(config):
    return getattr(config, "text_config", config)


class SpeculativeConfig:
    @staticmethod
    def hf_config_override(hf_config: PretrainedConfig) -> PretrainedConfig:
        initial_architecture = hf_config.architectures[0]
        if hf_config.model_type in (
            "qwen3_5",
            "qwen3_5_moe",
            "qwen3_5_text",
            "qwen3_5_moe_text",
        ):
            # Checkpoints ship only the text config with the same
            # mtp_num_hidden_layers field the multimodal ones carry.
            is_moe = hf_config.model_type in ("qwen3_5_moe", "qwen3_5_moe_text")
            hf_config.model_type = "qwen3_5_mtp"
            n_predict = getattr(hf_config, "mtp_num_hidden_layers", None)
            if n_predict is None:
                text_config = get_hf_text_config(hf_config)
                n_predict = getattr(text_config, "mtp_num_hidden_layers", None)
            hf_config.update(
                {
                    "n_predict": n_predict,
                    "architectures": ["Qwen3_5MoeMTP" if is_moe else "Qwen3_5MTP"],
                }
            )
        return hf_config

    @staticmethod
    def _apply_composed_hf_override(
        target_hf_overrides: Callable[[PretrainedConfig], PretrainedConfig],
        hf_config: PretrainedConfig,
    ) -> PretrainedConfig:
        """Apply draft normalization before the target config transform."""
        hf_config = SpeculativeConfig.hf_config_override(hf_config)
        return target_hf_overrides(hf_config)

    @staticmethod
    def _apply_mtp_dict_hf_override(
        target_hf_overrides: dict[str, Any],
        hf_config: PretrainedConfig,
        *,
        require_mtp: bool = False,
    ) -> PretrainedConfig:
        """Apply target patches without replacing the MTP discriminator."""
        hf_config = SpeculativeConfig.hf_config_override(hf_config)
        if require_mtp and hf_config.model_type not in get_args(MTPModelTypes):
            return hf_config
        for key, value in target_hf_overrides.items():
            if key in {"architectures", "model_type"}:
                continue
            target = getattr(hf_config, key, None)
            if isinstance(value, dict) and target is not None:
                if isinstance(target, dict):
                    target.update(value)
                    continue
                if hasattr(target, "__dict__"):
                    for nested_key, nested_value in value.items():
                        setattr(target, nested_key, nested_value)
                    continue
            setattr(hf_config, key, value)
        return hf_config

    @staticmethod
    def compose_draft_hf_overrides(
        target_hf_overrides: HfOverrides | None,
    ) -> Callable[[PretrainedConfig], PretrainedConfig]:
        """Build the ``hf_overrides`` for the draft ``ModelConfig``.

        The composed override must stay picklable: the draft ``ModelConfig``
        is sent to spawned engine-core processes, so a local closure would
        fail with ``Can't get local object`` during pickling.
        """
        if not callable(target_hf_overrides):
            return SpeculativeConfig.hf_config_override

        return functools.partial(
            SpeculativeConfig._apply_composed_hf_override, target_hf_overrides
        )

    @staticmethod
    def get_draft_hf_overrides(
        method: str,
        target_hf_overrides: HfOverrides | None,
    ) -> HfOverrides:
        """Return overrides appropriate for the selected draft method."""
        if method == "medusa":
            return {"model_type": "medusa"}
        if method == "mtp" and isinstance(target_hf_overrides, dict):
            return functools.partial(
                SpeculativeConfig._apply_mtp_dict_hf_override,
                target_hf_overrides,
            )
        if method == "draft_model" and isinstance(target_hf_overrides, dict):
            return functools.partial(
                SpeculativeConfig._apply_mtp_dict_hf_override,
                target_hf_overrides,
                require_mtp=True,
            )
        return SpeculativeConfig.compose_draft_hf_overrides(target_hf_overrides)
'''

# The exact draft_model arm the mod replaces; used to build corrupted
# fixtures whose anchors no longer match.
DRAFT_MODEL_BRANCH = '''\
        if method == "draft_model" and isinstance(target_hf_overrides, dict):
            return functools.partial(
                SpeculativeConfig._apply_mtp_dict_hf_override,
                target_hf_overrides,
                require_mtp=True,
            )
'''


class Qwen35DraftModelTests(unittest.TestCase):
    def fixture(self, source=SOURCE):
        """Materialize a vllm.config.speculative package tree on disk."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        package = root / "vllm/config"
        package.mkdir(parents=True)
        (root / "vllm/__init__.py").touch()
        (package / "__init__.py").touch()
        path = package / "speculative.py"
        path.write_text(source)
        return root, path

    def run_mod(self, root, activate=True):
        env = {**os.environ, "PYTHONPATH": str(root)}
        env.pop("QWEN35_DRAFT_MODEL", None)
        if activate:
            env["QWEN35_DRAFT_MODEL"] = "1"
        return subprocess.run(
            ["bash", str(MOD)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    def load(self, root):
        """Import the fixture as a real package so partials stay picklable."""
        text = str(root)
        for name in ("vllm.config.speculative", "vllm.config", "vllm"):
            sys.modules.pop(name, None)
        sys.path.insert(0, text)

        def restore():
            for name in ("vllm.config.speculative", "vllm.config", "vllm"):
                sys.modules.pop(name, None)
            if text in sys.path:
                sys.path.remove(text)

        self.addCleanup(restore)
        return importlib.import_module("vllm.config.speculative")

    def patch_twice(self, source=SOURCE):
        root, path = self.fixture(source)
        original = path.read_bytes()
        for _ in range(2):
            result = self.run_mod(root)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotEqual(path.read_bytes(), original)
        return root

    def draft(self, module):
        return module.PretrainedConfig(
            model_type="qwen3_5_text",
            architectures=["Qwen3_5ForCausalLM"],
            mtp_num_hidden_layers=1,
            hidden_size=2560,
            vocab_size=248320,
        )

    def test_second_application_is_idempotent(self):
        root, path = self.fixture()
        original = path.read_bytes()
        first = self.run_mod(root)
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertNotIn("inert", first.stdout)
        patched = path.read_bytes()
        self.assertNotEqual(patched, original)
        second = self.run_mod(root)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertIn("already applied", second.stdout)
        self.assertEqual(path.read_bytes(), patched)

    def test_draft_model_keeps_standalone_config_shape(self):
        root = self.patch_twice()
        module = self.load(root)
        config = module.SpeculativeConfig.get_draft_hf_overrides("draft_model", {})(
            self.draft(module)
        )
        self.assertEqual(config.model_type, "qwen3_5_text")
        self.assertEqual(config.architectures, ["Qwen3_5ForCausalLM"])
        self.assertFalse(hasattr(config, "n_predict"))

    def test_mtp_arm_still_normalizes(self):
        root = self.patch_twice()
        module = self.load(root)
        config = module.SpeculativeConfig.get_draft_hf_overrides("mtp", {})(
            self.draft(module)
        )
        self.assertEqual(config.model_type, "qwen3_5_mtp")
        self.assertEqual(config.architectures, ["Qwen3_5MTP"])
        self.assertEqual(config.n_predict, 1)

    def test_draft_model_still_applies_target_patches(self):
        root = self.patch_twice()
        module = self.load(root)
        override = module.SpeculativeConfig.get_draft_hf_overrides(
            "draft_model", {"rope_theta": 9000000}
        )
        config = override(self.draft(module))
        self.assertEqual(config.rope_theta, 9000000)
        self.assertEqual(config.model_type, "qwen3_5_text")

        ignored = module.SpeculativeConfig.get_draft_hf_overrides(
            "draft_model", {"architectures": ["Nope"], "model_type": "nope"}
        )(self.draft(module))
        self.assertEqual(ignored.architectures, ["Qwen3_5ForCausalLM"])
        self.assertEqual(ignored.model_type, "qwen3_5_text")

        nested = module.SpeculativeConfig.get_draft_hf_overrides(
            "draft_model", {"text_config": {"rope_theta": 7000000}}
        )
        config = self.draft(module)
        config.text_config = module.PretrainedConfig(rope_theta=1000000)
        self.assertIs(nested(config).text_config.rope_theta, 7000000)

    def test_draft_model_override_survives_pickle(self):
        root = self.patch_twice()
        module = self.load(root)
        override = module.SpeculativeConfig.get_draft_hf_overrides(
            "draft_model", {"rope_theta": 9000000}
        )
        restored = pickle.loads(pickle.dumps(override))
        config = restored(self.draft(module))
        self.assertEqual(config.rope_theta, 9000000)
        self.assertEqual(config.model_type, "qwen3_5_text")

    def test_inert_without_the_flag(self):
        root, path = self.fixture()
        original = path.read_bytes()
        result = self.run_mod(root, activate=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("inert", result.stdout)
        self.assertEqual(path.read_bytes(), original)

    def test_fail_closed_on_unmatched_anchor(self):
        broken = SOURCE.replace(
            DRAFT_MODEL_BRANCH,
            DRAFT_MODEL_BRANCH.replace(
                "_apply_mtp_dict_hf_override", "_apply_draft_hf_override_renamed"
            ),
        )
        self.assertEqual(broken.count(DRAFT_MODEL_BRANCH), 0)
        root, path = self.fixture(broken)
        result = self.run_mod(root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "incompatible or partially patched anchors",
            result.stdout + result.stderr,
        )
        self.assertEqual(path.read_text(), broken)


if __name__ == "__main__":
    unittest.main()
