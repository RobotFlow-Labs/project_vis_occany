"""Scene-memory utilities that match the paper's accumulation contract."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _ensure_token_grid(decoder_tokens: torch.Tensor) -> torch.Tensor:
    if decoder_tokens.ndim == 3:
        return decoder_tokens.unsqueeze(0)
    if decoder_tokens.ndim != 4:
        raise ValueError("decoder_tokens must be [N, H', W', C] or [H', W', C]")
    return decoder_tokens


def update_memory(previous: torch.Tensor | None, decoder_tokens: torch.Tensor) -> torch.Tensor:
    """Append one or more decoder token grids along the channel axis."""

    token_grid = _ensure_token_grid(decoder_tokens)
    current = torch.cat([frame_tokens for frame_tokens in token_grid], dim=-1)
    if previous is None:
        return current
    if previous.shape[:2] != current.shape[:2]:
        raise ValueError("memory and decoder tokens must share spatial dimensions")
    return torch.cat([previous, current], dim=-1)


def accumulate_scene_memory(decoder_tokens: torch.Tensor) -> torch.Tensor:
    """Build paper-style scene memory M in R^(H' x W' x (C * Nrec))."""

    token_grid = _ensure_token_grid(decoder_tokens)
    memory: torch.Tensor | None = None
    for frame_tokens in token_grid:
        memory = update_memory(memory, frame_tokens)
    if memory is None:
        raise ValueError("decoder_tokens must contain at least one frame")
    return memory


def flatten_memory_tokens(memory: torch.Tensor) -> torch.Tensor:
    if memory.ndim != 3:
        raise ValueError("memory must be [H', W', C_total]")
    return memory.reshape(-1, memory.shape[-1])


@dataclass
class SceneMemoryBuilder:
    """Incremental builder used by the training and inference pipelines."""

    memory: torch.Tensor | None = None

    def append(self, decoder_tokens: torch.Tensor) -> torch.Tensor:
        self.memory = update_memory(self.memory, decoder_tokens)
        return self.memory
