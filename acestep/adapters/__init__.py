"""Lightweight adapter configuration package.

This package holds dependency-free configuration dataclasses (LoRA / LoKr /
training) that are shared by both the heavyweight training stack and the slim
inference runtime. Importing from here must never pull in torch, the trainer,
or any training-only dependency, so the API/container runtime can load adapter
configs without the ``acestep.training`` package being present.
"""
