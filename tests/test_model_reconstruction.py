import torch

from anima_vis_occany.model.memory import SceneMemoryBuilder, accumulate_scene_memory
from anima_vis_occany.model.reconstruction import ReconstructionStage


def test_reconstruction_output_shapes() -> None:
    stage = ReconstructionStage(
        hidden_dim=24, sam_feature_dim=12, decoder_depth=2, decoder_heads=3,
        spatial_h=8, spatial_w=10,
    )
    # Input: pre-computed DINOv2 features [N, num_tokens, dim]
    features = torch.randn(3, 80, 24)  # 80 tokens = 8*10 spatial grid

    output = stage(features, output_h=32, output_w=40)

    output.validate()
    assert output.sam_features.shape == (3, 8, 10, 12)
    assert output.global_pointmaps.shape == (3, 32, 40, 3)
    assert output.local_pointmaps.shape == (3, 32, 40, 3)
    assert output.confidence.shape == (3, 32, 40)
    assert output.poses.shape == (3, 7)
    assert output.decoder_tokens.shape == (3, 8, 10, 24)
    assert output.memory.shape == (8, 10, 72)  # 24 * 3 frames
    assert len(output.encoder_features) == 2


def test_reconstruction_pads_short_features() -> None:
    stage = ReconstructionStage(
        hidden_dim=16, decoder_depth=1, decoder_heads=2,
        spatial_h=4, spatial_w=4,
    )
    # Fewer tokens (10) than spatial grid (16=4*4) — should pad
    features = torch.randn(2, 10, 16)
    output = stage(features, output_h=16, output_w=16)
    output.validate()
    assert output.global_pointmaps.shape == (2, 16, 16, 3)


def test_reconstruction_truncates_long_features() -> None:
    stage = ReconstructionStage(
        hidden_dim=16, decoder_depth=1, decoder_heads=2,
        spatial_h=4, spatial_w=4,
    )
    # More tokens (20) than spatial grid (16=4*4) — should truncate
    features = torch.randn(2, 20, 16)
    output = stage(features, output_h=16, output_w=16)
    output.validate()
    assert output.global_pointmaps.shape == (2, 16, 16, 3)


def test_scene_memory_builder_matches_batch_accumulation() -> None:
    tokens = torch.randn(4, 8, 10, 6)
    builder = SceneMemoryBuilder()
    for frame_tokens in tokens:
        builder.append(frame_tokens)

    expected = accumulate_scene_memory(tokens)
    assert builder.memory is not None
    assert torch.allclose(builder.memory, expected)
