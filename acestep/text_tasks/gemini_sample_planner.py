"""Gemini-backed sample planning for ACE-Step Simple mode."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from urllib import error, request


DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_GEMINI_MODEL = "gemini-3-flash"


class GeminiSamplePlannerError(RuntimeError):
    """Raised when Gemini sample planning cannot produce usable metadata."""


@dataclass(frozen=True)
class GeminiSamplePlan:
    """Structured music plan returned by Gemini."""

    metadata: dict[str, Any]
    status_message: str


def should_use_gemini_sample_planner() -> bool:
    """Return whether Simple-mode sample creation should use Gemini."""

    planner = os.getenv("ACESTEP_SAMPLE_PLANNER", "").strip().lower()
    return planner in {"gemini", "google", "google-gemini"}


def create_sample_with_gemini(
    *,
    query: str,
    instrumental: bool = False,
    vocal_language: str | None = None,
    temperature: float = 0.85,
) -> GeminiSamplePlan:
    """Create ACE-Step caption, lyrics, and metadata with Gemini.

    Raises GeminiSamplePlannerError when configuration, HTTP, or JSON parsing fails.
    """
    api_key = os.getenv("ACESTEP_GEMINI_API_KEY", "").strip()
    if not api_key:
        raise GeminiSamplePlannerError(
            "ACESTEP_GEMINI_API_KEY is required when ACESTEP_SAMPLE_PLANNER=gemini."
        )

    prompt = _build_planning_prompt(
        query=query,
        instrumental=instrumental,
        vocal_language=vocal_language,
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": float(temperature),
            "responseMimeType": "application/json",
        },
    }
    response_payload = _post_gemini_payload(payload=payload, api_key=api_key)
    text = _extract_response_text(response_payload)
    metadata = _normalize_plan(_parse_json_object(text), instrumental=instrumental)
    return GeminiSamplePlan(
        metadata=metadata,
        status_message=f"Gemini sample planner created fields: {sorted(metadata.keys())}",
    )


def _build_planning_prompt(
    *,
    query: str,
    instrumental: bool,
    vocal_language: str | None,
) -> str:
    """Build the Gemini instruction for ACE-Step sample planning."""
    vocal_guidance = ""
    if vocal_language and vocal_language.strip().lower() != "unknown":
        vocal_guidance = f"Use vocal language: {vocal_language.strip()}."
    instrumental_guidance = (
        "The track must be instrumental with no vocals or sung lyrics."
        if instrumental
        else "Generate structured lyrics unless the request explicitly says instrumental."
    )
    return f"""
You are a music planning assistant for ACE-Step local music generation.
Create an ACE-Step-ready plan from the user request.
Return only valid JSON with these keys:
caption, lyrics, bpm, duration, keyscale, timesignature, vocal_language, instrumental.
Rules:
- Preserve the user's genre and mood exactly; do not substitute a nearby genre.
- Caption must be a concise production brief under 180 words.
- Lyrics should use section tags like [Intro], [Verse], [Chorus], [Bridge], [Outro].
- If the request names a style reference, describe musical traits without claiming to copy it.
- Include negative constraints in the caption when they prevent common genre drift.
- Use numeric bpm and duration in seconds.
- Use keyscale like "F# minor" and timesignature like "4/4" or "7/8".
- Set instrumental as a JSON boolean.
- {instrumental_guidance}
- {vocal_guidance}
Special genre-drift guard:
If the user asks for progressive metal, alternative metal, djent, or Sleep Token-like
music, do not rewrite it as power metal. Avoid heroic, fantasy, operatic, galloping,
anthemic, and shred-solo language unless the user explicitly asked for it.
User request:
{query or "NO USER INPUT"}
""".strip()


def _post_gemini_payload(*, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    """Send a JSON request to Gemini and return the decoded response."""
    base_url = os.getenv("ACESTEP_GEMINI_BASE_URL", DEFAULT_GEMINI_BASE_URL).rstrip("/")
    model = os.getenv("ACESTEP_GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    url = f"{base_url}/v1beta/models/{model}:generateContent"
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise GeminiSamplePlannerError(
            f"Gemini request failed with HTTP {exc.code}: {detail}"
        ) from exc
    except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise GeminiSamplePlannerError(f"Gemini request failed: {exc}") from exc


def _extract_response_text(response_payload: dict[str, Any]) -> str:
    """Extract the first text part from a Gemini generateContent response."""
    try:
        parts = response_payload["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError) as exc:
        raise GeminiSamplePlannerError("Gemini response did not contain text output.") from exc
    text_parts = [part.get("text", "") for part in parts if isinstance(part, dict)]
    text = "\n".join(part for part in text_parts if part).strip()
    if not text:
        raise GeminiSamplePlannerError("Gemini returned an empty planning response.")
    return text


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating fenced provider responses."""
    normalized = text.strip()
    if normalized.startswith("```"):
        normalized = normalized.strip("`").strip()
        if normalized.lower().startswith("json"):
            normalized = normalized[4:].strip()
    try:
        payload = json.loads(normalized)
    except json.JSONDecodeError as exc:
        raise GeminiSamplePlannerError(f"Gemini returned invalid JSON: {text[:500]}") from exc
    if not isinstance(payload, dict):
        raise GeminiSamplePlannerError("Gemini returned JSON, but not an object.")
    return payload


def _normalize_plan(payload: dict[str, Any], *, instrumental: bool) -> dict[str, Any]:
    """Normalize provider field names to ACE-Step metadata keys."""
    metadata = {
        "caption": str(payload.get("caption", "")).strip(),
        "lyrics": str(payload.get("lyrics", "")).strip(),
        "bpm": payload.get("bpm"),
        "duration": payload.get("duration"),
        "keyscale": str(payload.get("keyscale", payload.get("key_scale", ""))).strip(),
        "timesignature": str(
            payload.get("timesignature", payload.get("time_signature", ""))
        ).strip(),
        "language": str(
            payload.get("vocal_language", payload.get("language", ""))
        ).strip(),
        "instrumental": bool(payload.get("instrumental", instrumental)),
    }
    if not metadata["caption"]:
        raise GeminiSamplePlannerError("Gemini response did not include a caption.")
    if metadata["instrumental"] and not metadata["lyrics"]:
        metadata["lyrics"] = "[Instrumental]"
    return metadata
