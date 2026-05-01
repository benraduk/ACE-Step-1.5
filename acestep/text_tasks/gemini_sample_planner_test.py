"""Tests for Gemini-backed sample planning."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from acestep.text_tasks.gemini_sample_planner import (
    GeminiSamplePlannerError,
    create_sample_with_gemini,
    should_use_gemini_sample_planner,
)


class _FakeResponse:
    """Minimal context-manager HTTP response stub."""

    def __init__(self, payload: dict):
        self._payload = payload

    def read(self) -> bytes:
        """Return encoded response payload."""

        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        """Return self for context-manager use."""

        return self

    def __exit__(self, exc_type, exc, tb):
        """Do not suppress exceptions."""

        return False


class GeminiSamplePlannerTests(unittest.TestCase):
    """Verify Gemini planner configuration and response parsing."""

    def test_should_use_gemini_sample_planner_reads_env(self) -> None:
        """Planner selection should be opt-in through ACESTEP_SAMPLE_PLANNER."""

        with patch.dict("os.environ", {"ACESTEP_SAMPLE_PLANNER": "gemini"}, clear=False):
            self.assertTrue(should_use_gemini_sample_planner())

        with patch.dict("os.environ", {"ACESTEP_SAMPLE_PLANNER": "local"}, clear=False):
            self.assertFalse(should_use_gemini_sample_planner())

    def test_create_sample_with_gemini_parses_metadata(self) -> None:
        """Gemini JSON should be normalized into ACE-Step metadata keys."""

        provider_plan = {
            "caption": "Dark progressive metal with low-tuned guitars.",
            "lyrics": "[Verse]\nShadows move in shifting time",
            "bpm": 92,
            "duration": 240,
            "keyscale": "F# minor",
            "timesignature": "7/8",
            "vocal_language": "en",
            "instrumental": False,
        }
        response_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(provider_plan),
                            }
                        ]
                    }
                }
            ]
        }

        with patch.dict(
            "os.environ",
            {
                "ACESTEP_GEMINI_API_KEY": "test-key",
                "ACESTEP_GEMINI_MODEL": "gemini-3-flash",
            },
            clear=False,
        ), patch(
            "acestep.text_tasks.gemini_sample_planner.request.urlopen",
            return_value=_FakeResponse(response_payload),
        ) as urlopen_mock:
            plan = create_sample_with_gemini(
                query="Progressive metal similar to Sleep Token",
                instrumental=False,
                vocal_language="en",
            )

        self.assertEqual(plan.metadata["caption"], provider_plan["caption"])
        self.assertEqual(plan.metadata["lyrics"], provider_plan["lyrics"])
        self.assertEqual(plan.metadata["language"], "en")
        self.assertEqual(plan.metadata["timesignature"], "7/8")
        urlopen_mock.assert_called_once()

    def test_create_sample_with_gemini_requires_api_key(self) -> None:
        """Gemini planner should fail clearly when the API key is missing."""

        with patch.dict("os.environ", {"ACESTEP_GEMINI_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(GeminiSamplePlannerError, "ACESTEP_GEMINI_API_KEY"):
                create_sample_with_gemini(query="ambient metal")


if __name__ == "__main__":
    unittest.main()
