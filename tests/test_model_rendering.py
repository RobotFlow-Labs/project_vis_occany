import torch

from anima_vis_occany.model.reconstruction import ReconstructionStage
from anima_vis_occany.model.rendering import NovelViewRenderingStage


def test_rendering_accepts_memory_and_token_sequences() -> None:
    reconstruction = ReconstructionStage(hidden_dim=16, sam_feature_dim=8)
    rendering = NovelViewRenderingStage(hidden_dim=16, sam_feature_dim=10)

    recon_output = reconstruction(torch.randn(2, 64, 96, 3))
    render_tokens = torch.randn(3, 16 * 24, 20)

    output = rendering(recon_output.memory, render_tokens)

    output.validate()
    assert output.rendered_features.shape == (3, 16, 24, 10)
    assert output.rendered_pointmaps.shape == (3, 64, 96, 3)
    assert output.rendered_confidence.shape == (3, 64, 96)
    assert output.fused_tokens.shape == (3, 16, 24, 16)
    assert len(output.student_features) == 1
    assert len(output.teacher_features) == 1


def test_rendering_accepts_token_grids() -> None:
    rendering = NovelViewRenderingStage(hidden_dim=12, sam_feature_dim=6)
    memory = torch.randn(8, 10, 48)
    render_tokens = torch.randn(2, 8, 10, 18)

    output = rendering(memory, render_tokens)

    assert output.rendered_features.shape == (2, 8, 10, 6)
