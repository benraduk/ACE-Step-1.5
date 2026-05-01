"""Tests for API runtime profile selection."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from acestep.api.runtime_profile import get_api_runtime_profile


class RuntimeProfileTests(unittest.TestCase):
    """Verify API profile environment mapping."""

    def test_platform_profile_disables_non_runtime_surfaces(self) -> None:
        """Platform profile should default to the native async inference API only."""

        with patch.dict("os.environ", {"ACESTEP_API_PROFILE": "platform"}, clear=False):
            profile = get_api_runtime_profile()

        self.assertEqual(profile.name, "platform")
        self.assertFalse(profile.sample_helpers)
        self.assertFalse(profile.lora)
        self.assertTrue(profile.reinitialize)

    def test_sample_and_lora_routes_are_explicit_opt_ins(self) -> None:
        """Non-core API helpers should be opt-in for the API-only fork."""

        with patch.dict(
            "os.environ",
            {
                "ACESTEP_ENABLE_SAMPLE_ROUTES": "true",
                "ACESTEP_ENABLE_LORA_ROUTES": "true",
            },
            clear=False,
        ):
            profile = get_api_runtime_profile()

        self.assertTrue(profile.sample_helpers)
        self.assertTrue(profile.lora)


if __name__ == "__main__":
    unittest.main()
