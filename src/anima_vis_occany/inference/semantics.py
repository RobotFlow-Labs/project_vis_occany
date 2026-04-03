"""Optional semantic prompting over rendered feature grids."""

from __future__ import annotations

import warnings

import torch

_STUB_WARNING_SHOWN = False


def _prompt_weight(prompt: str) -> float:
    # TODO: Replace with CLIP/GroundingDINO text embedding when real weights are loaded.
    global _STUB_WARNING_SHOWN
    if not _STUB_WARNING_SHOWN:
        warnings.warn(
            "Semantic prompting uses a placeholder hash — not real text embeddings.",
            stacklevel=2,
        )
        _STUB_WARNING_SHOWN = True
    token = sum(ord(char) for char in prompt)
    return (token % 17 + 1) / 17.0


def run_semantic_prompting(
    features: torch.Tensor,
    prompts: list[str] | tuple[str, ...],
) -> dict[str, torch.Tensor]:
    if not prompts:
        return {}
    if features.ndim != 4:
        raise ValueError("features must be [N, H', W', C]")

    base_score = features.mean(dim=-1)
    outputs: dict[str, torch.Tensor] = {}
    for prompt in prompts:
        weight = _prompt_weight(prompt)
        threshold = base_score.mean() * weight
        outputs[prompt] = base_score >= threshold
    return outputs
