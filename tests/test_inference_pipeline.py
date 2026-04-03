import torch

from anima_vis_occany.inference.checkpoints import get_checkpoint_spec
from anima_vis_occany.inference.pipeline import OccAnyInferencePipeline


def test_checkpoint_registry_exposes_occany_variant() -> None:
    spec = get_checkpoint_spec("occany_must3r")

    assert spec.filename == "occany.pth"
    assert "sam2" in spec.auxiliary_files


def test_geometry_only_inference_smoke() -> None:
    pipeline = OccAnyInferencePipeline.from_settings()
    frames = torch.zeros(3, 64, 96, 3)

    output = pipeline.run(frames=frames, mode="sequence")

    output.validate()
    assert output.occupancy.shape == (256, 256, 32)
    assert output.semantic_masks == {}
    assert output.ttva_poses.shape[1] == 7
