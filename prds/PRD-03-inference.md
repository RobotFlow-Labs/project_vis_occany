# PRD-03: Inference

> Module: VIS-OCCANY | Priority: P0
> Depends on: PRD-02
> Status: ⬜ Not started

## Objective
Inference turns RGB-only inputs into voxelized occupancy and optional semantic occupancy using the paper's reconstruction + TTVA + voxelization pipeline.

## Context (from paper)
OccAny inference first reconstructs geometry, then samples novel views around the predicted camera trajectory, renders those views, aggregates all pointmaps, and voxelizes with trilinear interpolation. Optional Grounded-SAM2 prompting converts SAM2-like features into semantic masks.

**Paper reference**: Sec. 3.3, Sec. 4.1, Appendix B.6-B.7

## Acceptance Criteria
- [ ] Checkpoint registry loads at least the Must3R/SAM2-based OccAny weights.
- [ ] TTVA sampler supports sequence/surround defaults and denser monocular defaults from the paper.
- [ ] Aggregation + voxelization outputs benchmark-compatible grids.
- [ ] Semantic prompting remains optional and does not block geometry-only inference.
- [ ] CLI entry points run a smoke inference over sample inputs.
- [ ] Test: `uv run pytest tests/test_inference_pipeline.py tests/test_voxelizer.py -v` passes.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_vis_occany/inference/checkpoints.py` | checkpoint registry and loading | repo README / Sec. 3.3 | ~120 |
| `src/anima_vis_occany/inference/tokenizer.py` | novel-view tokenization | Sec. 3.2 | ~140 |
| `src/anima_vis_occany/inference/ttva.py` | NVR/TTVA sampler | Sec. 3.3 | ~120 |
| `src/anima_vis_occany/inference/voxelizer.py` | trilinear voxelization | Sec. 3.3 | ~140 |
| `src/anima_vis_occany/inference/semantics.py` | Grounded-SAM2 bridge | Sec. 3.3 | ~140 |
| `src/anima_vis_occany/cli/infer.py` | CLI inference entry | Sec. 4.1 | ~120 |
| `tests/test_inference_pipeline.py` | end-to-end smoke tests | — | ~100 |
| `tests/test_voxelizer.py` | voxel grid tests | — | ~80 |

## Architecture Detail (from paper)
### Inputs
- RGB frames or surround image set
- optional checkpoint ids
- optional semantic prompts

### Outputs
- reconstruction bundle
- rendered bundle
- dense voxel occupancy
- optional semantic occupancy map

### Algorithm
```python
# Paper Section 3.3
def run_inference(frames, cfg):
    recon = reconstruct(frames)
    novel_views = sample_ttva_views(recon.poses, cfg.ttva)
    rendered = render_novel_views(recon.memory, novel_views)
    points = merge_pointmaps(recon.global_pointmaps, rendered.pointmaps)
    voxels = voxelize_trilinear(points, cfg.grid)
    return voxels
```

## Dependencies
```toml
huggingface-hub = ">=0.30"
opencv-python = ">=4.10"
trimesh = ">=4.4"
scikit-image = ">=0.24"
```

## Data Requirements
| Asset | Size | Path | Download |
|-------|------|------|----------|
| `occany.pth` | model checkpoint | `/mnt/forge-data/models/occany/occany.pth` | Hugging Face |
| GroundedDINO weights | prompting | `/mnt/forge-data/models/groundingdino/groundingdino_swinb_cogcoor.pth` | Hugging Face |
| SAM2 weights | prompting | `/mnt/forge-data/models/sam2/sam2.1_hiera_large.pt` | Hugging Face |

## Test Plan
```bash
uv run pytest tests/test_inference_pipeline.py tests/test_voxelizer.py -v
uv run python -m anima_vis_occany.cli.infer --help
```

## References
- Paper: Sec. 3.3 "OccAny Inference"
- Paper: Sec. 4.1 "Main results"
- Paper: Appendix B.6-B.7
- Depends on: PRD-02
- Feeds into: PRD-04, PRD-05, PRD-06
