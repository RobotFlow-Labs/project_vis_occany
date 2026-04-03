import torch

from anima_vis_occany.training.losses import (
    encoder_distillation_loss,
    global_pointmap_loss,
    segmentation_forcing_loss,
)


def test_forcing_loss_masks_low_confidence() -> None:
    prediction = torch.zeros(1, 2, 2, 1)
    target = torch.ones(1, 2, 2, 1)
    confidence = torch.tensor([[[1.0, 0.2], [0.4, 0.9]]])

    loss = segmentation_forcing_loss(
        prediction,
        target,
        confidence=confidence,
        min_confidence=0.5,
    )

    assert torch.isclose(loss, torch.tensor(1.0))


def test_global_pointmap_loss_returns_zero_when_all_confidence_masked() -> None:
    prediction = torch.zeros(1, 2, 2, 3)
    target = torch.ones(1, 2, 2, 3)
    confidence = torch.zeros(1, 2, 2)

    loss = global_pointmap_loss(prediction, target, confidence=confidence, min_confidence=0.5)

    assert torch.isclose(loss, torch.tensor(0.0))


def test_encoder_distillation_loss_interpolates_teacher_features() -> None:
    student = (torch.ones(2, 4, 8, 8),)
    teacher = (torch.zeros(2, 4, 4, 4),)

    loss = encoder_distillation_loss(student, teacher)

    assert torch.isclose(loss, torch.tensor(1.0))
