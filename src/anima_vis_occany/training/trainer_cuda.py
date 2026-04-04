"""CUDA-optimized training loop for VIS-OCCANY.

Implements the ANIMA training standards:
- Config-driven (all hyperparams from TOML)
- Auto batch size detection
- Checkpoint management (top-k by val_loss)
- Warmup + cosine LR scheduler
- Early stopping
- NaN detection
- bf16 mixed precision
- nohup-safe logging
"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from anima_vis_occany.training.losses import (
    encoder_distillation_loss,
    global_pointmap_loss,
    local_pointmap_loss,
    segmentation_forcing_loss,
)


@dataclass
class TrainingConfig:
    """Parsed training config — all values from TOML, nothing hardcoded."""

    batch_size: int | str = "auto"
    learning_rate: float = 7e-5
    min_learning_rate: float = 1e-6
    epochs: int = 100
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    warmup_epochs: int = 3
    precision: str = "bf16"
    gradient_accumulation: int = 1
    max_grad_norm: float = 1.0
    seed: int = 42
    effective_batch_size: int = 64
    max_steps: int = 0  # 0 = no limit

    # Checkpoint
    checkpoint_dir: str = "/mnt/artifacts-datai/checkpoints/project_vis_occany"
    save_every_n_steps: int = 500
    keep_top_k: int = 2
    checkpoint_metric: str = "val_loss"
    checkpoint_mode: str = "min"

    # Early stopping
    early_stopping: bool = True
    patience: int = 10
    min_delta: float = 1e-4

    # Logging
    log_dir: str = "/mnt/artifacts-datai/logs/project_vis_occany"
    tensorboard_dir: str = "/mnt/artifacts-datai/tensorboard/project_vis_occany"


class WarmupCosineScheduler:
    """Warmup + cosine decay, resume-aware."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 1e-7,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self.current_step = 0

    def step(self) -> None:
        self.current_step += 1
        if self.current_step <= self.warmup_steps:
            scale = self.current_step / self.warmup_steps
        else:
            progress = (self.current_step - self.warmup_steps) / max(
                self.total_steps - self.warmup_steps, 1
            )
            scale = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            pg["lr"] = max(self.min_lr, base_lr * scale)

    def state_dict(self) -> dict:
        return {"current_step": self.current_step}

    def load_state_dict(self, state: dict) -> None:
        self.current_step = state["current_step"]


class CheckpointManager:
    """Keep only top-k checkpoints ranked by metric."""

    def __init__(
        self,
        save_dir: str,
        keep_top_k: int = 2,
        metric: str = "val_loss",
        mode: str = "min",
    ) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.keep_top_k = keep_top_k
        self.metric = metric
        self.mode = mode
        self.history: list[tuple[float, Path]] = []

    def save(
        self,
        state: dict,
        metric_value: float,
        step: int,
    ) -> Path:
        path = self.save_dir / f"checkpoint_step{step:06d}.pth"
        torch.save(state, path)
        self.history.append((metric_value, path))

        self.history.sort(key=lambda x: x[0], reverse=(self.mode == "max"))

        while len(self.history) > self.keep_top_k:
            _, old_path = self.history.pop()
            old_path.unlink(missing_ok=True)

        best_val, best_path = self.history[0]
        best_dst = self.save_dir / "best.pth"
        shutil.copy2(best_path, best_dst)

        return path


class EarlyStopping:
    """Stop training when metric plateaus."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4, mode: str = "min") -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = float("inf") if mode == "min" else float("-inf")
        self.counter = 0

    def step(self, metric: float) -> bool:
        improved = (
            (metric < self.best - self.min_delta)
            if self.mode == "min"
            else (metric > self.best + self.min_delta)
        )
        if improved:
            self.best = metric
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


LOSS_WEIGHTS = {
    "global_pointmap": 1.0,
    "local_pointmap": 1.0,
    "voxel_occupancy": 0.5,
    "segmentation_forcing": 0.1,
    "distillation": 0.5,
}


def compute_training_loss(
    reconstruction_output,
    rendering_output,
    target_pointmaps: torch.Tensor,
    target_features: torch.Tensor | None = None,
    pred_voxels: torch.Tensor | None = None,
    gt_voxels: torch.Tensor | None = None,
    pointmap_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute all training losses from paper Sec 3.4."""
    from anima_vis_occany.training.losses import voxel_occupancy_loss

    losses = {}

    # Pointmap regression losses (confidence-weighted)
    confidence = reconstruction_output.confidence
    if pointmap_mask is not None:
        # Mask confidence to only supervised cells
        conf_for_pts = confidence * pointmap_mask.float()
    else:
        conf_for_pts = confidence

    losses["global_pointmap"] = global_pointmap_loss(
        reconstruction_output.global_pointmaps,
        target_pointmaps,
        confidence=conf_for_pts,
    )

    losses["local_pointmap"] = local_pointmap_loss(
        reconstruction_output.local_pointmaps,
        target_pointmaps,
        confidence=conf_for_pts,
    )

    # Voxel occupancy loss (CUDA voxelizer output vs GT)
    if pred_voxels is not None and gt_voxels is not None:
        losses["voxel_occupancy"] = voxel_occupancy_loss(pred_voxels, gt_voxels)

    # Segmentation forcing (DINOv2 feature distillation)
    if target_features is not None:
        sam_h, sam_w = reconstruction_output.sam_features.shape[1:3]
        conf_ds = torch.nn.functional.interpolate(
            confidence.unsqueeze(1),
            size=(sam_h, sam_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        losses["segmentation_forcing"] = segmentation_forcing_loss(
            reconstruction_output.sam_features.reshape(
                -1, reconstruction_output.sam_features.shape[-1]
            ),
            target_features.reshape(-1, target_features.shape[-1]),
            confidence=conf_ds.reshape(-1),
        )

    # Encoder distillation
    if rendering_output.student_features and rendering_output.teacher_features:
        losses["distillation"] = encoder_distillation_loss(
            rendering_output.student_features,
            rendering_output.teacher_features,
        )

    # Weighted total
    total = torch.zeros((), device=reconstruction_output.confidence.device)
    for name, loss_val in losses.items():
        total = total + LOSS_WEIGHTS.get(name, 1.0) * loss_val
    losses["total"] = total
    return losses


def log_metrics(
    log_path: Path,
    step: int,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    """Append metrics as JSONL for machine-readable logging."""
    entry = {"step": step, "epoch": epoch, "timestamp": time.time(), **metrics}
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
