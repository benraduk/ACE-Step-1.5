"""Runtime profile helpers for API route selection."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ApiRuntimeProfile:
    """Feature switches controlling which API surfaces are registered."""

    name: str
    sample_helpers: bool
    lora: bool
    reinitialize: bool


def get_api_runtime_profile() -> ApiRuntimeProfile:
    """Return the API runtime profile selected by environment variables."""

    return ApiRuntimeProfile(
        name=os.getenv("ACESTEP_API_PROFILE", "platform").strip().lower() or "platform",
        sample_helpers=_env_bool("ACESTEP_ENABLE_SAMPLE_ROUTES", False),
        lora=_env_bool("ACESTEP_ENABLE_LORA_ROUTES", False),
        reinitialize=_env_bool("ACESTEP_ENABLE_REINITIALIZE_ROUTE", True),
    )


def _env_bool(name: str, default: bool) -> bool:
    """Parse common truthy/falsy environment values."""

    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}
