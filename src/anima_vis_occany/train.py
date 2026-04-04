"""CUDA-optimized training for VIS-OCCANY with DINOv2 + CUDA voxelizer.

Usage:
    CUDA_VISIBLE_DEVICES=1 nohup uv run python -m anima_vis_occany.train \
        --config configs/paper.toml \
        > /mnt/artifacts-datai/logs/project_vis_occany/train.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from anima_vis_occany.cuda.voxelizer_cuda import trilinear_voxelize_fused
from anima_vis_occany.data.cached_dataset import get_dataloader
from anima_vis_occany.data.layout import SEMANTIC_KITTI_GRID
from anima_vis_occany.inference.tokenizer import tokenize_novel_views
from anima_vis_occany.inference.ttva import sample_ttva_views
from anima_vis_occany.model.reconstruction import ReconstructionStage
from anima_vis_occany.model.rendering import NovelViewRenderingStage
from anima_vis_occany.training.losses import project_pointcloud_to_grid
from anima_vis_occany.training.trainer_cuda import (
    CheckpointManager,
    EarlyStopping,
    TrainingConfig,
    WarmupCosineScheduler,
    compute_training_loss,
    log_metrics,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VIS-OCCANY CUDA training")
    parser.add_argument("--config", default="configs/paper.toml")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--batch-size", type=int, default=0, help="0=auto")
    parser.add_argument("--epochs", type=int, default=0, help="0=use config")
    parser.add_argument("--lr", type=float, default=0.0, help="0=use config")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    return parser


def forward_step(
    model_recon: ReconstructionStage,
    model_render: NovelViewRenderingStage,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    settings=None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Single forward pass returning losses dict + debug info."""
    dinov2_feats = batch["dinov2_features"].to(device, non_blocking=True)
    point_clouds = batch["point_cloud"].to(device, non_blocking=True)
    gt_voxels = batch["voxel_occupancy"].to(device, non_blocking=True)

    bs = dinov2_feats.shape[0]

    # Reconstruction from pre-computed DINOv2 features
    recon_out = model_recon(dinov2_feats)

    # TTVA: sample novel-view poses from predicted poses
    ttva_poses = sample_ttva_views(
        recon_out.poses, mode="sequence", settings=settings
    )
    render_tokens = tokenize_novel_views(
        ttva_poses,
        spatial_size=(recon_out.decoder_tokens.shape[1], recon_out.decoder_tokens.shape[2]),
        feature_dim=model_recon.hidden_dim,
    )

    # Novel-view rendering
    render_out = model_render(recon_out.memory, render_tokens)

    # CUDA voxelization of predicted pointmaps
    pred_voxels = trilinear_voxelize_fused(
        recon_out.global_pointmaps.float(),
        render_out.rendered_pointmaps.float(),
        SEMANTIC_KITTI_GRID,
        recon_confidence=recon_out.confidence,
        render_confidence=render_out.rendered_confidence,
    )

    # Target pointmaps from GT point clouds
    target_pts, valid_mask = project_pointcloud_to_grid(
        point_clouds,
        spatial_size=(
            recon_out.global_pointmaps.shape[1],
            recon_out.global_pointmaps.shape[2],
        ),
    )

    # DINOv2 features as distillation target for segmentation forcing
    # Reshape cached features to match sam_features spatial dims
    sam_h, sam_w = recon_out.sam_features.shape[1:3]
    feat_dim = recon_out.sam_features.shape[-1]
    target_feat_tokens = sam_h * sam_w
    if dinov2_feats.shape[1] >= target_feat_tokens:
        target_features = dinov2_feats[:, :target_feat_tokens, :feat_dim].reshape(
            bs, sam_h, sam_w, feat_dim
        )
    else:
        target_features = None

    # Compute all losses
    losses = compute_training_loss(
        recon_out,
        render_out,
        target_pointmaps=target_pts,
        target_features=target_features,
        pred_voxels=pred_voxels,
        gt_voxels=gt_voxels[0] if gt_voxels.ndim == 4 else gt_voxels,
        pointmap_mask=valid_mask,
    )

    debug = {
        "pred_voxels_sum": float(pred_voxels.detach().sum()),
        "gt_voxels_sum": float((gt_voxels > 0).sum()),
        "valid_cells": float(valid_mask.detach().sum()),
    }

    return losses, debug


def train_epoch(
    model_recon: ReconstructionStage,
    model_render: NovelViewRenderingStage,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    cfg: TrainingConfig,
    epoch: int,
    global_step: int,
    ckpt_mgr: CheckpointManager,
    log_path: Path,
    grad_accum: int = 4,
    settings=None,
) -> tuple[float, int]:
    """Run one training epoch."""
    model_recon.train()
    model_render.train()
    total_loss = 0.0
    n_batches = 0
    epoch_start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, batch in enumerate(loader):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            losses, debug = forward_step(
                model_recon, model_render, batch, device, settings
            )
            loss = losses["total"] / grad_accum

        if torch.isnan(loss):
            print(f"[FATAL] Loss is NaN at step {global_step}. Stopping.")
            return float("nan"), global_step

        scaler.scale(loss).backward()

        if (batch_idx + 1) % grad_accum == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(model_recon.parameters()) + list(model_render.parameters()),
                cfg.max_grad_norm,
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

            total_loss += losses["total"].item()
            n_batches += 1

            if global_step % 10 == 0:
                lr = optimizer.param_groups[0]["lr"]
                elapsed = time.perf_counter() - epoch_start
                bs = batch["dinov2_features"].shape[0]
                sps = (n_batches * bs * grad_accum) / max(elapsed, 1e-6)
                vram = torch.cuda.memory_allocated(device) // (1024 * 1024)
                loss_parts = " ".join(
                    f"{k}={v.item():.3f}" for k, v in losses.items() if k != "total"
                )
                print(
                    f"  [Step {global_step}] total={losses['total'].item():.4f} "
                    f"{loss_parts} lr={lr:.2e} sps={sps:.1f} VRAM={vram}MB"
                )
                log_metrics(log_path, global_step, epoch, {
                    k: v.item() for k, v in losses.items()
                } | {"lr": lr, "vram_mb": vram})

            if global_step % cfg.save_every_n_steps == 0:
                state = {
                    "model_recon": model_recon.state_dict(),
                    "model_render": model_render.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "step": global_step,
                    "loss": losses["total"].item(),
                }
                ckpt_mgr.save(state, losses["total"].item(), global_step)
                print(f"  [CKPT] Saved at step {global_step}")

            if cfg.max_steps > 0 and global_step >= cfg.max_steps:
                break

    avg_loss = total_loss / max(n_batches, 1)
    return avg_loss, global_step


@torch.no_grad()
def validate(
    model_recon: ReconstructionStage,
    model_render: NovelViewRenderingStage,
    loader: DataLoader,
    device: torch.device,
    settings=None,
) -> float:
    """Run validation and return avg loss."""
    model_recon.eval()
    model_render.eval()
    total_loss = 0.0
    n = 0

    for batch in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            losses, _ = forward_step(
                model_recon, model_render, batch, device, settings
            )
        total_loss += losses["total"].item()
        n += 1

    return total_loss / max(n, 1)


def main() -> int:
    args = build_parser().parse_args()

    from anima_vis_occany.config import load_settings

    settings = load_settings()
    cfg = TrainingConfig()
    if args.epochs > 0:
        cfg.epochs = args.epochs
    if args.lr > 0:
        cfg.learning_rate = args.lr
    cfg.max_steps = args.max_steps
    grad_accum = args.grad_accum

    device = torch.device(args.device)
    set_seed(cfg.seed)

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)
    os.makedirs(cfg.tensorboard_dir, exist_ok=True)
    log_path = Path(cfg.log_dir) / f"train_{time.strftime('%Y%m%d_%H%M')}.jsonl"

    # Models — DINOv2-based reconstruction + rendering
    model_recon = ReconstructionStage(
        hidden_dim=384,
        sam_feature_dim=64,
        decoder_depth=6,
        decoder_heads=6,
        spatial_h=16,
        spatial_w=32,
    ).to(device)

    model_render = NovelViewRenderingStage(
        hidden_dim=384,
        sam_feature_dim=64,
        output_scale=14,
    ).to(device)

    # Materialize lazy layers in rendering
    with torch.no_grad():
        dummy_feats = torch.randn(2, 512, 384, device=device)
        r = model_recon(dummy_feats)
        t = tokenize_novel_views(
            r.poses,
            spatial_size=(r.decoder_tokens.shape[1], r.decoder_tokens.shape[2]),
            feature_dim=384,
        )
        model_render(r.memory, t)
    del dummy_feats, r, t
    torch.cuda.empty_cache()

    total_params = sum(p.numel() for p in model_recon.parameters()) + \
        sum(p.numel() for p in model_render.parameters())
    trainable_params = sum(
        p.numel() for p in model_recon.parameters() if p.requires_grad
    ) + sum(p.numel() for p in model_render.parameters() if p.requires_grad)

    # Batch size
    batch_size = args.batch_size if args.batch_size > 0 else 8

    # Data loaders
    train_loader = get_dataloader(split="train", batch_size=batch_size, num_workers=4)
    val_loader = get_dataloader(split="val", batch_size=batch_size, num_workers=0)

    # Optimizer — only trainable params
    trainable = [p for p in model_recon.parameters() if p.requires_grad] + \
        [p for p in model_render.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    total_steps = (len(train_loader) // grad_accum) * cfg.epochs
    warmup_steps = max(int(total_steps * 0.05), 10)
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_steps=warmup_steps, total_steps=total_steps,
        min_lr=cfg.min_learning_rate,
    )
    scaler = torch.amp.GradScaler("cuda")
    ckpt_mgr = CheckpointManager(
        cfg.checkpoint_dir, keep_top_k=cfg.keep_top_k,
        metric=cfg.checkpoint_metric, mode=cfg.checkpoint_mode,
    )
    early_stop = EarlyStopping(
        patience=cfg.patience, min_delta=cfg.min_delta, mode=cfg.checkpoint_mode,
    )

    start_epoch = 0
    global_step = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model_recon.load_state_dict(ckpt["model_recon"])
        model_render.load_state_dict(ckpt["model_render"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["step"]
        print(f"[RESUME] From epoch {start_epoch}, step {global_step}")

    vram_total = torch.cuda.get_device_properties(device).total_memory // (1024 * 1024)
    effective_bs = batch_size * grad_accum
    print("=" * 70)
    print(f"[CONFIG] {args.config}")
    print(f"[BATCH] bs={batch_size} x accum={grad_accum} = effective {effective_bs}")
    print(f"[GPU] {torch.cuda.get_device_name(device)} ({vram_total}MB)")
    print(f"[DATA] train={len(train_loader.dataset)} val={len(val_loader.dataset)}")
    print(f"[MODEL] {total_params / 1e6:.1f}M total, {trainable_params / 1e6:.1f}M trainable")
    print(f"[TRAIN] {cfg.epochs} epochs, lr={cfg.learning_rate}, optimizer=AdamW, bf16 AMP")
    print(f"[VOXEL] CUDA voxelizer active, grid={SEMANTIC_KITTI_GRID.shape}")
    print(f"[CKPT] save every {cfg.save_every_n_steps} steps, keep best {cfg.keep_top_k}")
    print(f"[LOG] {log_path}")
    print("=" * 70)

    for epoch in range(start_epoch, cfg.epochs):
        epoch_start = time.perf_counter()
        print(f"\n[Epoch {epoch + 1}/{cfg.epochs}]")

        train_loss, global_step = train_epoch(
            model_recon, model_render, train_loader, optimizer, scheduler,
            scaler, device, cfg, epoch, global_step, ckpt_mgr, log_path,
            grad_accum=grad_accum, settings=settings,
        )

        if train_loss != train_loss:
            print("[ABORT] NaN loss.")
            return 1

        val_loss = validate(model_recon, model_render, val_loader, device, settings)

        epoch_time = time.perf_counter() - epoch_start
        vram_used = torch.cuda.memory_allocated(device) // (1024 * 1024)

        vram_pct = vram_used * 100 // vram_total
        print(
            f"  [Epoch {epoch + 1}] train={train_loss:.4f} val={val_loss:.4f} "
            f"time={epoch_time:.1f}s VRAM={vram_used}/{vram_total}MB ({vram_pct}%)"
        )
        log_metrics(log_path, global_step, epoch, {
            "train_loss": train_loss, "val_loss": val_loss,
            "epoch_time_s": epoch_time, "vram_mb": vram_used,
        })

        state = {
            "model_recon": model_recon.state_dict(),
            "model_render": model_render.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "step": global_step,
            "val_loss": val_loss,
        }
        ckpt_mgr.save(state, val_loss, global_step)

        if cfg.early_stopping and early_stop.step(val_loss):
            print(f"[EARLY STOP] No improvement for {cfg.patience} epochs.")
            break
        if cfg.max_steps > 0 and global_step >= cfg.max_steps:
            print(f"[MAX STEPS] Reached {cfg.max_steps}.")
            break

    print(f"\n[DONE] Training complete. Best: {ckpt_mgr.save_dir / 'best.pth'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
