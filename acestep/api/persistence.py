"""Persistence hooks for platform-oriented inference jobs."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass(frozen=True)
class PersistenceResult:
    """Metadata describing persisted job artifacts."""

    backend: str
    manifest_path: str
    audio_paths: list[str]


class JobPersistence:
    """Base persistence boundary for completed generation jobs."""

    backend = "none"

    def persist_success(self, *, job_id: str, request_payload: dict[str, Any], result: dict[str, Any]):
        """Persist a successful job result and return optional metadata."""

        return None

    def persist_failure(self, *, job_id: str, request_payload: dict[str, Any], error: str):
        """Persist a failed job result and return optional metadata."""

        return None


class LocalJobPersistence(JobPersistence):
    """Persist job manifests and generated audio under a local directory."""

    backend = "local"

    def __init__(self, storage_dir: str | os.PathLike[str]) -> None:
        """Initialize local storage root."""

        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def persist_success(
        self,
        *,
        job_id: str,
        request_payload: dict[str, Any],
        result: dict[str, Any],
    ) -> PersistenceResult:
        """Copy generated audio and write a success manifest."""

        job_dir = self.storage_dir / job_id
        audio_dir = job_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        persisted_audio_paths = self._copy_audio_files(result.get("raw_audio_paths", []), audio_dir)
        manifest_path = job_dir / "manifest.json"
        self._write_manifest(
            manifest_path,
            {
                "job_id": job_id,
                "status": "succeeded",
                "request": request_payload,
                "result": result,
                "artifacts": {"audio_paths": persisted_audio_paths},
            },
        )
        return PersistenceResult(
            backend=self.backend,
            manifest_path=str(manifest_path),
            audio_paths=persisted_audio_paths,
        )

    def persist_failure(
        self,
        *,
        job_id: str,
        request_payload: dict[str, Any],
        error: str,
    ) -> PersistenceResult:
        """Write a failure manifest."""

        job_dir = self.storage_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = job_dir / "manifest.json"
        self._write_manifest(
            manifest_path,
            {
                "job_id": job_id,
                "status": "failed",
                "request": request_payload,
                "error": error,
            },
        )
        return PersistenceResult(
            backend=self.backend,
            manifest_path=str(manifest_path),
            audio_paths=[],
        )

    def _copy_audio_files(self, raw_audio_paths: list[Any], audio_dir: Path) -> list[str]:
        """Copy generated audio files into the local artifact directory."""

        copied_paths: list[str] = []
        for raw_path in raw_audio_paths:
            source = Path(str(raw_path))
            if not source.is_file():
                continue
            target = audio_dir / source.name
            if source.resolve() != target.resolve():
                shutil.copy2(source, target)
            copied_paths.append(str(target))
        return copied_paths

    def _write_manifest(self, manifest_path: Path, payload: dict[str, Any]) -> None:
        """Write a JSON manifest."""

        manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_job_persistence() -> JobPersistence:
    """Create the configured job persistence backend."""

    backend = os.getenv("ACESTEP_STORAGE_BACKEND", "none").strip().lower()
    if backend in {"", "none", "disabled"}:
        return JobPersistence()
    if backend == "local":
        storage_dir = os.getenv("ACESTEP_STORAGE_DIR", ".cache/acestep/storage")
        return LocalJobPersistence(storage_dir)
    logger.warning("Unknown ACESTEP_STORAGE_BACKEND={!r}; persistence disabled", backend)
    return JobPersistence()


def request_to_payload(req: Any) -> dict[str, Any]:
    """Convert a request object into JSON-serializable metadata."""

    if hasattr(req, "model_dump"):
        return req.model_dump()
    if hasattr(req, "dict"):
        return req.dict()
    if isinstance(req, dict):
        return dict(req)
    return {"repr": repr(req)}
