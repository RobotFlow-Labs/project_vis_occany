import torch

from anima_vis_occany.model.memory import SceneMemoryBuilder, accumulate_scene_memory
from anima_vis_occany.model.reconstruction import ReconstructionStage


def test_reconstruction_output_shapes() -> None:
    stage = ReconstructionStage(hidden_dim=24, sam_feature_dim=12)
    frames = torch.randn(3, 64, 96, 3)

    output = stage(frames)

    output.validate()
    assert output.sam_features.shape == (3, 16, 24, 12)
    assert output.global_pointmaps.shape == (3, 64, 96, 3)
    assert output.local_pointmaps.shape == (3, 64, 96, 3)
    assert output.confidence.shape == (3, 64, 96)
    assert output.poses.shape == (3, 7)
    assert output.decoder_tokens.shape == (3, 16, 24, 24)
    assert output.memory.shape == (16, 24, 72)
    assert len(output.encoder_features) == 2


def test_scene_memory_builder_matches_batch_accumulation() -> None:
    tokens = torch.randn(4, 8, 10, 6)
    builder = SceneMemoryBuilder()
    for frame_tokens in tokens:
        builder.append(frame_tokens)

    expected = accumulate_scene_memory(tokens)
    assert builder.memory is not None
    assert torch.allclose(builder.memory, expected)
