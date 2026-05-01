"""Tests for job persistence adapters."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from acestep.api.persistence import LocalJobPersistence, build_job_persistence


class LocalJobPersistenceTests(unittest.TestCase):
    """Verify local persistence manifests and artifact copies."""

    def test_persist_success_writes_manifest_and_copies_audio(self) -> None:
        """Successful jobs should persist a manifest and copied audio artifacts."""

        with tempfile.TemporaryDirectory() as tmpdir:
            source_audio = Path(tmpdir) / "source.wav"
            source_audio.write_bytes(b"audio")
            storage_dir = Path(tmpdir) / "storage"
            persistence = LocalJobPersistence(storage_dir)

            persisted = persistence.persist_success(
                job_id="job-1",
                request_payload={"prompt": "test"},
                result={"raw_audio_paths": [str(source_audio)], "prompt": "test"},
            )

            manifest = Path(persisted.manifest_path)
            self.assertTrue(manifest.is_file())
            self.assertEqual(len(persisted.audio_paths), 1)
            self.assertTrue(Path(persisted.audio_paths[0]).is_file())
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "succeeded")
            self.assertEqual(payload["request"]["prompt"], "test")

    def test_build_job_persistence_uses_local_backend(self) -> None:
        """Factory should create local persistence when configured."""

        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(
            "os.environ",
            {
                "ACESTEP_STORAGE_BACKEND": "local",
                "ACESTEP_STORAGE_DIR": tmpdir,
            },
            clear=False,
        ):
            persistence = build_job_persistence()

        self.assertIsInstance(persistence, LocalJobPersistence)


if __name__ == "__main__":
    unittest.main()
