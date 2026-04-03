"""Tests for training configuration and loss computation."""

from __future__ import annotations

import torch

from anima_vis_occany.training.losses import (
    encoder_distillation_loss,
    global_pointmap_loss,
    segmentation_forcing_loss,
)
from anima_vis_occany.training.trainer_cuda import (
    CheckpointManager,
    EarlyStopping,
    TrainingConfig,
    WarmupCosineScheduler,
)


def test_training_config_defaults():
    cfg = TrainingConfig()
    assert cfg.learning_rate == 7e-5
    assert cfg.epochs == 100
    assert cfg.seed == 42
    assert cfg.precision == "bf16"


def test_warmup_cosine_scheduler():
    model = torch.nn.Linear(10, 10)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = WarmupCosineScheduler(opt, warmup_steps=10, total_steps=100)

    # During warmup, LR should increase
    sched.step()
    lr1 = opt.param_groups[0]["lr"]
    for _ in range(8):
        sched.step()
    lr10 = opt.param_groups[0]["lr"]
    assert lr10 > lr1

    # After warmup, LR should decrease (cosine)
    sched.step()  # step 11
    for _ in range(50):
        sched.step()
    lr60 = opt.param_groups[0]["lr"]
    assert lr60 < lr10


def test_warmup_cosine_state_dict():
    model = torch.nn.Linear(10, 10)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = WarmupCosineScheduler(opt, warmup_steps=10, total_steps=100)

    for _ in range(25):
        sched.step()
    state = sched.state_dict()
    assert state["current_step"] == 25

    sched2 = WarmupCosineScheduler(opt, warmup_steps=10, total_steps=100)
    sched2.load_state_dict(state)
    assert sched2.current_step == 25


def test_checkpoint_manager(tmp_path):
    mgr = CheckpointManager(str(tmp_path), keep_top_k=2, metric="val_loss", mode="min")

    mgr.save({"step": 100}, 0.5, step=100)
    mgr.save({"step": 200}, 0.3, step=200)
    mgr.save({"step": 300}, 0.4, step=300)

    # Should keep only 2 best (0.3 and 0.4)
    assert len(mgr.history) == 2
    assert (tmp_path / "best.pth").exists()


def test_early_stopping():
    es = EarlyStopping(patience=3, min_delta=0.001, mode="min")

    assert not es.step(1.0)  # First value
    assert not es.step(0.9)  # Improved
    assert not es.step(0.9)  # No improvement
    assert not es.step(0.9)  # No improvement
    assert es.step(0.9)  # Patience exhausted


def test_early_stopping_improvement_resets():
    es = EarlyStopping(patience=3, mode="min")
    es.step(1.0)
    es.step(1.0)
    es.step(0.5)  # Improvement resets counter
    assert es.counter == 0


def test_global_pointmap_loss_zero_for_identical():
    pred = torch.randn(2, 32, 48, 3)
    loss = global_pointmap_loss(pred, pred)
    assert loss.item() == 0.0


def test_segmentation_forcing_loss_with_confidence():
    pred = torch.randn(10, 64)
    target = torch.randn(10, 64)
    conf = torch.rand(10)
    loss = segmentation_forcing_loss(pred, target, conf)
    assert loss.item() >= 0.0


def test_distillation_loss():
    student = [torch.randn(2, 64, 8, 8)]
    teacher = [torch.randn(2, 64, 8, 8)]
    loss = encoder_distillation_loss(student, teacher)
    assert loss.item() >= 0.0
