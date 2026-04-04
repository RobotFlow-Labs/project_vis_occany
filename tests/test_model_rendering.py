import torch

from anima_vis_occany.model.reconstruction import ReconstructionStage
from anima_vis_occany.model.rendering import NovelViewRenderingStage


def test_rendering_accepts_memory_and_token_sequences() -> None:
    reconstruction = ReconstructionStage(
        hidden_dim=12, sam_feature_dim=8, decoder_depth=1, decoder_heads=3,
        spatial_h=8, spatial_w=10,
    )
    rendering = NovelViewRenderingStage(hidden_dim=12, sam_feature_dim=8)

    features = torch.randn(2, 80, 12)  # 80 = 8*10 spatial grid
    recon_output = reconstruction(features, output_h=32, output_w=40)
    render_tokens = torch.randn(3, 8 * 10, 20)

    output = rendering(recon_output.memory, render_tokens)

    output.validate()
    assert output.rendered_features.shape[0] == 3
    assert output.rendered_pointmaps.ndim == 4
    assert output.fused_tokens.ndim == 4
    assert len(output.student_features) == 1
    assert len(output.teacher_features) == 1


def test_rendering_accepts_token_grids() -> None:
    rendering = NovelViewRenderingStage(hidden_dim=12, sam_feature_dim=6)
    memory = torch.randn(8, 10, 48)
    render_tokens = torch.randn(2, 8, 10, 18)

    output = rendering(memory, render_tokens)

    assert output.rendered_features.shape == (2, 8, 10, 6)
