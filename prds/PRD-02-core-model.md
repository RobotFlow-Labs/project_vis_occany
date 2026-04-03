# PRD-02: Core Model

> Module: VIS-OCCANY | Priority: P0
> Depends on: PRD-01
> Status: ⬜ Not started

## Objective
The ANIMA model core reproduces OccAny's reconstruction, scene-memory, segmentation-forcing, and novel-view rendering mechanisms behind a stable training interface.

## Context (from paper)
OccAny extends the MUSt3R family with SAM2-like feature prediction, dynamic scene memory, and a rendering stage that completes geometry through novel-view tokens. These are the paper's irreducible algorithmic pieces.

**Paper reference**: Sec. 3.1, Sec. 3.2, Sec. 3.4

Key paper statements:
- Per frame outputs include SAM2-like features, global/local pointmaps, confidence, and registered poses.
- Final scene memory is `M ≡ M_Nrec ∈ R^(H'×W'×(C·Nrec))`.
- Rendering uses a 6-block encoder distilled from a 24-block reconstruction encoder.

## Acceptance Criteria
- [ ] Reconstruction wrapper returns `F_i`, `P_global`, `P_local`, `C_i`, and `v_i`.
- [ ] Scene memory is accumulated across reconstruction frames and exposed for rendering.
- [ ] Rendering path accepts memory plus tokenized projected modalities and outputs rendered pointmaps/features.
- [ ] Pointmap, local-pointmap, segmentation-forcing, and encoder-distillation losses are implemented.
- [ ] Test: `uv run pytest tests/test_model_reconstruction.py tests/test_model_rendering.py tests/test_losses.py -v` passes.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_vis_occany/model/reconstruction.py` | reconstruction-stage wrapper | Sec. 3.1 Eq. (1) | ~220 |
| `src/anima_vis_occany/model/memory.py` | scene-memory builder | Sec. 3.1 | ~120 |
| `src/anima_vis_occany/model/heads.py` | pointmap/confidence/pose heads | Sec. 3.1 | ~140 |
| `src/anima_vis_occany/model/segmentation.py` | SAM2-like head | Sec. 3.1 | ~120 |
| `src/anima_vis_occany/model/rendering.py` | NVR encoder/decoder | Sec. 3.2 Eq. (2) | ~220 |
| `src/anima_vis_occany/training/losses.py` | `Lglo`, `Lloc`, `Lforcing`, `Lenc` | Sec. 3.4 | ~160 |
| `tests/test_model_reconstruction.py` | reconstruction tests | — | ~90 |
| `tests/test_model_rendering.py` | rendering tests | — | ~90 |
| `tests/test_losses.py` | loss tests | — | ~80 |

## Architecture Detail (from paper)
### Inputs
- `frames`: `Tensor[Nrec, H, W, 3]`
- `render_tokens`: `Tensor[Nrnd, T, D]`
- `memory`: `Tensor[H', W', C * Nrec]`

### Outputs
- `sam_features`: `Tensor[Nrec, H', W', C]`
- `global_pointmaps`: `Tensor[Nrec, H, W, 3]`
- `local_pointmaps`: `Tensor[Nrec, H, W, 3]`
- `confidence`: `Tensor[Nrec, H, W]`
- `poses`: `Tensor[Nrec, 7]`
- `rendered_features`: `Tensor[Nrnd, H', W', C]`
- `rendered_pointmaps`: `Tensor[Nrnd, H, W, 3]`

### Algorithm
```python
# Paper Section 3.1 / 3.2
class OccAnyCore(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.reconstruction = ReconstructionStage(cfg)
        self.rendering = NovelViewRenderingStage(cfg)

    def forward(self, frames, render_tokens=None):
        recon = self.reconstruction(frames)
        if render_tokens is None:
            return recon
        render = self.rendering(recon.memory, render_tokens)
        return recon, render
```

## Dependencies
```toml
torch = ">=2.0"
einops = ">=0.8"
transformers = ">=4.50"
timm = ">=1.0"
```

## Data Requirements
| Asset | Size | Path | Download |
|-------|------|------|----------|
| MUSt3R-family backbone init | checkpoint | `/mnt/forge-data/models/occany/occany_recon.pth` | Hugging Face |
| SAM2 teacher features | checkpoint + frozen model | `/mnt/forge-data/models/sam2/sam2.1_hiera_large.pt` | Hugging Face |
| projected LiDAR pointmaps | training supervision | dataset-specific | derived during data prep |

## Test Plan
```bash
uv run pytest tests/test_model_reconstruction.py tests/test_model_rendering.py tests/test_losses.py -v
```

## References
- Paper: Sec. 3.1 "3D Reconstruction with Segmentation Forcing"
- Paper: Sec. 3.2 "Novel-View Rendering"
- Paper: Sec. 3.4 "Training Losses"
- Depends on: PRD-01
- Feeds into: PRD-03
