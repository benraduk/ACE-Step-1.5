"""Diffusion-related handler helpers."""

from typing import Any, Dict, Optional

import torch


class DiffusionMixin:
    """Mixin containing diffusion execution helpers.

    Required host attributes:
    - ``mlx_decoder``: MLX decoder object passed to ``mlx_generate_diffusion``.
    - ``device``: torch device string used for output tensor placement.
    - ``dtype``: torch dtype used for output tensor conversion.
    """

    def _mlx_run_diffusion(
        self,
        encoder_hidden_states,
        encoder_attention_mask,
        context_latents,
        src_latents,
        seed,
        infer_method: str = "ode",
        shift: float = 3.0,
        timesteps=None,
        infer_steps: Optional[int] = None,
        guidance_scale: float = 1.0,
        null_condition_emb: Optional[torch.Tensor] = None,
        cfg_interval_start: float = 0.0,
        cfg_interval_end: float = 1.0,
        audio_cover_strength: float = 1.0,
        encoder_hidden_states_non_cover=None,
        encoder_attention_mask_non_cover=None,
        context_latents_non_cover=None,
        retake_seed: Optional[object] = None,
        retake_variance: float = 0.0,
        disable_tqdm: bool = False,
        sampler_mode: str = "euler",
        velocity_norm_threshold: float = 0.0,
        velocity_ema_factor: float = 0.0,
        dcw_enabled: bool = True,
        dcw_mode: str = "double",
        dcw_scaler: float = 0.05,
        dcw_high_scaler: float = 0.02,
        dcw_wavelet: str = "haar",
    ) -> Dict[str, Any]:
        """Raise because MLX diffusion is removed from the API-only CUDA fork."""

        raise RuntimeError("MLX diffusion is not available in the API-only CUDA runtime.")
