# PRD-01: Foundation

> Module: VIS-OCCANY | Priority: P0
> Depends on: None
> Status: ⬜ Not started

## Objective
The repo exposes a clean `anima_vis_occany` package with normalized settings, dataset schemas, and testable geometry/data contracts.

## Context (from paper)
OccAny is trained on mixed urban datasets and accepts unconstrained sequential, monocular, or surround-view images. The module cannot be implemented sanely until the repo stops using the stale `anima_izanagi` scaffold and codifies the paper's data contracts.

**Paper reference**: Sec. 3.1, Sec. 4, Appendix A.1-A.2

Key paper facts to preserve:
- Inputs are RGB frames `I_i ∈ R^(H×W×3)`.
- Training uses `N in [6, 10]` frames sampled at 2 Hz.
- Datasets span Waymo, DDAD, PandaSet, VKITTI2, ONCE for training and SemanticKITTI / Occ3D-nuScenes for evaluation.

## Acceptance Criteria
- [ ] The package surface is renamed from `anima_izanagi` to `anima_vis_occany` in code and config entry points.
- [ ] Pydantic settings encode checkpoint paths, dataset roots, and inference defaults.
- [ ] Dataset sample types cover sequence, monocular, and surround-view cases.
- [ ] Geometry/data tests validate tensor shapes and voxel-grid metadata.
- [ ] Test: `uv run pytest tests/test_config.py tests/test_types.py -v` passes.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_vis_occany/__init__.py` | package root | — | ~20 |
| `src/anima_vis_occany/config.py` | BaseSettings and paths | Sec. 4 / App. A.1-A.2 | ~120 |
| `src/anima_vis_occany/types.py` | typed sample / tensor metadata | Sec. 3.1 | ~140 |
| `src/anima_vis_occany/data/layout.py` | dataset and voxel-grid definitions | App. A.1 | ~120 |
| `tests/test_config.py` | settings tests | — | ~60 |
| `tests/test_types.py` | tensor shape contract tests | — | ~80 |
| `configs/default.toml` | normalized module config | Sec. 4 | ~60 |

## Architecture Detail (from paper)
### Inputs
- `frames`: `Tensor[N, H, W, 3]`
- `sequence_mode`: `Literal["sequence", "monocular", "surround"]`
- `voxel_meta`: voxel size, origin, grid shape

### Outputs
- `sample`: typed structure with RGB frames, optional LiDAR point supervision, and camera metadata
- `benchmark_spec`: benchmark-specific voxel grid and semantic class set

### Algorithm
```python
# Paper basis: Sec. 3.1 and App. A.1
from pydantic_settings import BaseSettings

class VisOccAnySettings(BaseSettings):
    package_name: str = "anima_vis_occany"
    paper_arxiv: str = "2603.23502"
    sequence_length_min: int = 6
    sequence_length_max: int = 10
    frame_hz: int = 2
```

## Dependencies
```toml
pydantic = ">=2.7"
pydantic-settings = ">=2.2"
numpy = ">=1.26"
torch = ">=2.0"
```

## Data Requirements
| Asset | Size | Path | Download |
|-------|------|------|----------|
| SemanticKITTI metadata | benchmark labels | `/mnt/forge-data/datasets/semantic_kitti` | stage manually |
| Occ3D-nuScenes metadata | benchmark labels | `/mnt/forge-data/datasets/occ3d_nuscenes` | stage manually |
| Training dataset manifest | five-source mixture | `/mnt/forge-data/datasets/*` | see `ASSETS.md` |

## Test Plan
```bash
uv run pytest tests/test_config.py tests/test_types.py -v
uv run ruff check src/ tests/
```

## References
- Paper: Sec. 3.1 "3D Reconstruction with Segmentation Forcing"
- Paper: Sec. 4 "Experiments"
- Paper: Appendix A.1-A.2
- Feeds into: PRD-02
