"""Optional semantic prompting over rendered feature grids."""

from __future__ import annotations

import torch


def _prompt_weight(prompt: str) -> float:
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
