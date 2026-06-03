"""Regression tests: adapter configs stay importable without acestep.training.

The CUDA/API container deletes ``acestep/ui`` and ``acestep/training`` to keep
the image slim. These tests guard the invariant that the inference LoRA/LoKr
lifecycle can be imported and used with the ``acestep.training`` package fully
absent, simulating the stripped runtime image.
"""

import importlib
import sys
import unittest


class _BlockTrainingFinder:
    """Meta-path finder that simulates ``acestep.training`` being deleted."""

    def find_spec(self, fullname, path=None, target=None):
        """Raise ImportError for any acestep.training import attempt."""
        if fullname == "acestep.training" or fullname.startswith("acestep.training."):
            raise ImportError(f"simulated stripped runtime: {fullname} removed")
        return None


class TrainingAbsentImportTests(unittest.TestCase):
    """Verify adapter configs and lifecycle survive without acestep.training."""

    def setUp(self):
        """Evict cached training/lifecycle modules and block training imports."""
        self._saved_modules = {
            name: module
            for name, module in list(sys.modules.items())
            if name == "acestep.training" or name.startswith("acestep.training.")
        }
        for name in self._saved_modules:
            sys.modules.pop(name, None)
        self._finder = _BlockTrainingFinder()
        sys.meta_path.insert(0, self._finder)

    def tearDown(self):
        """Restore the import system and previously cached modules."""
        try:
            sys.meta_path.remove(self._finder)
        except ValueError:
            pass
        sys.modules.update(self._saved_modules)

    def test_adapter_configs_import_without_training(self):
        """The slim config module must not depend on acestep.training."""
        module = importlib.import_module("acestep.adapters.configs")
        config = module.LoKRConfig()
        self.assertIn("linear_dim", config.to_dict())

    def test_training_package_is_actually_blocked(self):
        """Sanity check that the simulated strip is in effect."""
        with self.assertRaises(ImportError):
            importlib.import_module("acestep.training.configs")

    def test_lokr_config_loader_works_without_training(self):
        """lifecycle._load_lokr_config falls back to defaults with no training pkg."""
        sys.modules.pop("acestep.core.generation.handler.lora.lifecycle", None)
        lifecycle = importlib.import_module(
            "acestep.core.generation.handler.lora.lifecycle"
        )
        config = lifecycle._load_lokr_config("/nonexistent/path.safetensors")
        self.assertEqual(config.linear_dim, lifecycle.LoKRConfig().linear_dim)


if __name__ == "__main__":
    unittest.main()
