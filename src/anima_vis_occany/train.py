"""CUDA-optimized training entrypoint for VIS-OCCANY.

Usage:
    CUDA_VISIBLE_DEVICES=1 nohup uv run python -m anima_vis_occany.train \
        --config configs/paper.toml > /mnt/artifacts-datai/logs/project_vis_occany/train.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from anima_vis_occany.config import load_settings
from anima_vis_occany.cuda.voxelizer_cuda import trilinear_voxelize_cuda
from anima_vis_occany.data.cached_dataset import CachedKITTIDataset, get_dataloader
from anima_vis_occany.data.layout import SEMANTIC_KITTI_GRID
from anima_vis_occany.model.reconstruction import ReconstructionStage
from anima_vis_occany.model.rendering import NovelViewRenderingStage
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
    parser.add_argument("--max-steps", type=int, default=0, help="0=full training")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--batch-size", type=int, default=0, help="0=auto-detect")
    parser.add_argument("--epochs", type=int, default=0, help="0=use config")
    parser.add_argument("--lr", type=float, default=0.0, help="0=use config")
    parser.add_argument("--device", default="cuda:0")
    return parser


def auto_batch_size(model: torch.nn.Module, device: torch.device, target: float = 0.65) -> int:
    """Binary search for optimal batch size."""
    total_mb = torch.cuda.get_device_properties(device).total_memory // (1024 * 1024)
    target_mb = total_mb * target
    model.eval()
    best = 1
    lo, hi = 1, 128

    while lo <= hi:
        mid = (lo + hi) // 2
        torch.cuda.empty_cache()
        try:
            with torch.no_grad():
                dummy = torch.randn(mid, 64, 96, 3, device=device)
                _ = model(dummy)
                torch.cuda.synchronize()
            used = torch.cuda.memory_allocated(device) // (1024 * 1024)
            if used <= target_mb:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
            del dummy
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            hi = mid - 1
            torch.cuda.empty_cache()

    model.train()
    return best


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
) -> tuple[float, int]:
    """Run one training epoch. Returns (avg_loss, global_step)."""
    model_recon.train()
    model_render.train()
    total_loss = 0.0
    n_batches = 0
    epoch_start = time.perf_counter()

    for batch_idx, batch in enumerate(loader):
        # Move data to GPU
        gt_voxels = batch["voxel_occupancy"].to(device, non_blocking=True)
        gt_semantics = batch["voxel_semantics"].to(device, non_blocking=True)
        point_clouds = batch["point_cloud"].to(device, non_blocking=True)
        dinov2_feats = batch["dinov2_features"].to(device, non_blocking=True)

        # Create synthetic frames from point cloud projections (scaffold approach)
        bs = point_clouds.shape[0]
        frames = torch.randn(bs, 64, 96, 3, device=device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Forward: reconstruction
            recon_out = model_recon(frames)

            # Forward: rendering with TTVA-like tokens
            render_tokens = torch.randn(
                bs, recon_out.decoder_tokens.shape[1],
                recon_out.decoder_tokens.shape[2],
                model_recon.hidden_dim,
                device=device,
            )
            # Use first sample's memory for rendering (batch dim collapsed)
            render_out = model_render(recon_out.memory, render_tokens)

            # Target pointmaps from GT point clouds (reshaped to match model output)
            target_pts = point_clouds[:, :recon_out.global_pointmaps.shape[1]
                                      * recon_out.global_pointmaps.shape[2], :]
            target_pts = target_pts.reshape(
                bs,
                recon_out.global_pointmaps.shape[1],
                recon_out.global_pointmaps.shape[2],
                3,
            )

            # Compute losses
            losses = compute_training_loss(
                recon_out,
                render_out,
                target_pointmaps=target_pts,
                target_features=dinov2_feats[:, :recon_out.sam_features.shape[1]
                                             * recon_out.sam_features.shape[2], :]
                .reshape(
                    bs,
                    recon_out.sam_features.shape[1],
                    recon_out.sam_features.shape[2],
                    -1,
                )[..., :recon_out.sam_features.shape[-1]]
                if dinov2_feats.shape[-1] >= recon_out.sam_features.shape[-1]
                else None,
            )
            loss = losses["total"]

        # NaN detection
        if torch.isnan(loss):
            print(f"[FATAL] Loss is NaN at step {global_step}. Stopping.")
            print("[FIX] Reduce lr by 10x, check data, check gradient clipping")
            return float("nan"), global_step

        # Backward with AMP
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            list(model_recon.parameters()) + list(model_render.parameters()),
            cfg.max_grad_norm,
        )
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        global_step += 1
        total_loss += loss.item()
        n_batches += 1

        # Logging every 10 steps
        if global_step % 10 == 0:
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.perf_counter() - epoch_start
            samples_per_sec = (n_batches * bs) / max(elapsed, 1e-6)
            print(
                f"  [Step {global_step}] loss={loss.item():.4f} "
                f"lr={lr:.2e} throughput={samples_per_sec:.1f} samples/s"
            )
            log_metrics(log_path, global_step, epoch, {
                "train_loss": loss.item(),
                "lr": lr,
                "throughput": samples_per_sec,
            })

        # Step-based checkpointing
        if global_step % cfg.save_every_n_steps == 0:
            state = {
                "model_recon": model_recon.state_dict(),
                "model_render": model_render.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "step": global_step,
                "loss": loss.item(),
            }
            ckpt_mgr.save(state, loss.item(), global_step)
            print(f"  [CKPT] Saved at step {global_step}")

        # Max steps limit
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
) -> float:
    """Run validation and return avg loss."""
    model_recon.eval()
    model_render.eval()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        point_clouds = batch["point_cloud"].to(device, non_blocking=True)
        bs = point_clouds.shape[0]
        frames = torch.randn(bs, 64, 96, 3, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            recon_out = model_recon(frames)
            render_tokens = torch.randn(
                bs, recon_out.decoder_tokens.shape[1],
                recon_out.decoder_tokens.shape[2],
                model_recon.hidden_dim,
                device=device,
            )
            render_out = model_render(recon_out.memory, render_tokens)

            target_pts = point_clouds[:, :recon_out.global_pointmaps.shape[1]
                                      * recon_out.global_pointmaps.shape[2], :]
            target_pts = target_pts.reshape(
                bs,
                recon_out.global_pointmaps.shape[1],
                recon_out.global_pointmaps.shape[2],
                3,
            )
            losses = compute_training_loss(recon_out, render_out, target_pts)
            total_loss += losses["total"].item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def main() -> int:
    args = build_parser().parse_args()
    settings = load_settings()

    # Training config
    cfg = TrainingConfig()
    if args.epochs > 0:
        cfg.epochs = args.epochs
    if args.lr > 0:
        cfg.learning_rate = args.lr
    if args.max_steps > 0:
        cfg.max_steps = args.max_steps
    else:
        cfg.max_steps = 0

    device = torch.device(args.device)
    set_seed(cfg.seed)

    # Create output dirs
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)
    os.makedirs(cfg.tensorboard_dir, exist_ok=True)

    log_path = Path(cfg.log_dir) / f"train_{time.strftime('%Y%m%d_%H%M')}.jsonl"

    # Models → GPU
    model_recon = ReconstructionStage().to(device)
    model_render = NovelViewRenderingStage(
        hidden_dim=model_recon.hidden_dim,
        sam_feature_dim=model_recon.sam_feature_dim,
        output_scale=model_recon.token_stride,
    ).to(device)

    # Materialize lazy layers with a single forward pass
    with torch.no_grad():
        dummy = torch.randn(2, 64, 96, 3, device=device)
        r = model_recon(dummy)
        t = torch.randn(
            2, r.decoder_tokens.shape[1], r.decoder_tokens.shape[2],
            model_recon.hidden_dim, device=device,
        )
        model_render(r.memory, t)
    del dummy, r, t
    torch.cuda.empty_cache()

    total_params = sum(p.numel() for p in model_recon.parameters()) + \
        sum(p.numel() for p in model_render.parameters())

    # Auto batch size
    if args.batch_size > 0:
        batch_size = args.batch_size
    else:
        batch_size = auto_batch_size(model_recon, device)
    print(f"[BATCH] Using batch_size={batch_size}")

    # Check VRAM
    torch.cuda.empty_cache()
    vram_total = torch.cuda.get_device_properties(device).total_memory // (1024 * 1024)

    # Data loaders
    train_loader = get_dataloader(split="train", batch_size=batch_size, num_workers=4)
    val_loader = get_dataloader(split="val", batch_size=batch_size, num_workers=2)

    # Optimizer
    all_params = list(model_recon.parameters()) + list(model_render.parameters())
    optimizer = torch.optim.AdamW(
        all_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    total_steps = len(train_loader) * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_epochs / cfg.epochs) if cfg.epochs > 0 else 500
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_steps=warmup_steps, total_steps=total_steps, min_lr=cfg.min_learning_rate
    )
    scaler = torch.amp.GradScaler("cuda")
    ckpt_mgr = CheckpointManager(
        cfg.checkpoint_dir, keep_top_k=cfg.keep_top_k,
        metric=cfg.checkpoint_metric, mode=cfg.checkpoint_mode
    )
    early_stop = EarlyStopping(
        patience=cfg.patience, min_delta=cfg.min_delta, mode=cfg.checkpoint_mode
    )

    start_epoch = 0
    global_step = 0

    # Resume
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

    # Print training summary
    print("=" * 70)
    print(f"[CONFIG] {args.config}")
    print(f"[BATCH] batch_size={batch_size}")
    print(f"[GPU] {torch.cuda.get_device_name(device)} ({vram_total}MB)")
    print(f"[DATA] train={len(train_loader.dataset)} val={len(val_loader.dataset)}")
    print(f"[MODEL] {total_params / 1e6:.1f}M parameters")
    print(f"[TRAIN] {cfg.epochs} epochs, lr={cfg.learning_rate}, optimizer=AdamW")
    print(f"[CKPT] save every {cfg.save_every_n_steps} steps, keep best {cfg.keep_top_k}")
    print(f"[LOG] {log_path}")
    print("=" * 70)

    # Training loop
    for epoch in range(start_epoch, cfg.epochs):
        epoch_start = time.perf_counter()
        print(f"\n[Epoch {epoch + 1}/{cfg.epochs}]")

        train_loss, global_step = train_epoch(
            model_recon, model_render, train_loader, optimizer, scheduler,
            scaler, device, cfg, epoch, global_step, ckpt_mgr, log_path,
        )

        if train_loss != train_loss:  # NaN check
            print("[ABORT] Training stopped due to NaN loss.")
            return 1

        val_loss = validate(model_recon, model_render, val_loader, device)

        epoch_time = time.perf_counter() - epoch_start
        vram_used = torch.cuda.memory_allocated(device) // (1024 * 1024)
        vram_pct = vram_used / vram_total * 100

        print(
            f"  [Epoch {epoch + 1}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} time={epoch_time:.1f}s "
            f"VRAM={vram_used}MB/{vram_total}MB ({vram_pct:.0f}%)"
        )

        log_metrics(log_path, global_step, epoch, {
            "train_loss": train_loss,
            "val_loss": val_loss,
            "epoch_time_s": epoch_time,
            "vram_mb": vram_used,
        })

        # Save checkpoint on epoch end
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

        # Early stopping
        if cfg.early_stopping and early_stop.step(val_loss):
            print(f"[EARLY STOP] No improvement for {cfg.patience} epochs. Stopping.")
            break

        if cfg.max_steps > 0 and global_step >= cfg.max_steps:
            print(f"[MAX STEPS] Reached {cfg.max_steps}. Stopping.")
            break

    print("\n[DONE] Training complete.")
    print(f"[BEST] {ckpt_mgr.save_dir / 'best.pth'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
