"""API-safe generation information formatting."""

from __future__ import annotations

from typing import Any


def build_generation_info(
    lm_metadata: dict[str, Any] | None,
    time_costs: dict[str, float],
    seed_value: str,
    inference_steps: int,
    num_audios: int,
    audio_format: str = "flac",
) -> str:
    """Build a compact, UI-independent generation timing summary."""

    del lm_metadata, seed_value, inference_steps
    if not time_costs or num_audios <= 0:
        return ""

    songs_label = f"({num_audios} song{'s' if num_audios > 1 else ''})"
    info_parts: list[str] = []

    lm_total = time_costs.get("lm_total_time", 0.0)
    dit_total = time_costs.get("dit_total_time_cost", 0.0)
    generation_total = lm_total + dit_total
    if generation_total > 0:
        lines = [f"Total generation time {songs_label}: {generation_total:.2f}s"]
        lines.append(f"- {generation_total / num_audios:.2f}s per song")
        if lm_total > 0:
            lines.append(f"- LM phase {songs_label}: {lm_total:.2f}s")
        if dit_total > 0:
            lines.append(f"- DiT phase {songs_label}: {dit_total:.2f}s")
        info_parts.append("\n".join(lines))

    conversion_time = time_costs.get("audio_conversion_time", 0.0)
    score_time = time_costs.get("auto_score_time", 0.0)
    lrc_time = time_costs.get("auto_lrc_time", 0.0)
    processing_total = conversion_time + score_time + lrc_time
    if processing_total > 0:
        format_label = audio_format.upper() if audio_format != "wav32" else "WAV 32-bit"
        lines = [f"Total processing time {songs_label}: {processing_total:.2f}s"]
        if conversion_time > 0:
            lines.append(f"- to {format_label} {songs_label}: {conversion_time:.2f}s")
        if score_time > 0:
            lines.append(f"- scoring {songs_label}: {score_time:.2f}s")
        if lrc_time > 0:
            lines.append(f"- LRC detection {songs_label}: {lrc_time:.2f}s")
        info_parts.append("\n".join(lines))

    return "\n\n".join(info_parts)
