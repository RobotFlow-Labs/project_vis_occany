# PRD-04: Evaluation

> Module: VIS-OCCANY | Priority: P0
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective
The module reproduces the paper's benchmark settings and can report IoU, mIoU, and mIoUsc against SemanticKITTI and Occ3D-nuScenes.

## Context (from paper)
The paper evaluates zero-shot generalization in three settings: sequence and monocular on SemanticKITTI, and sequence and surround-view on Occ3D-nuScenes. Reproducibility depends on matching voxel grids, class sets, and inference protocols.

**Paper reference**: Sec. 4, Appendix A.1, Tables 1-4

## Acceptance Criteria
- [ ] Benchmark adapters expose paper-compatible voxel metadata and class lists.
- [ ] Evaluation computes precision, recall, IoU, mIoU, and mIoUsc.
- [ ] A paper-parity report compares actual results against target thresholds from `ASSETS.md`.
- [ ] Evaluation scripts separate geometry-only and semantic-occupancy modes.
- [ ] Test: `uv run pytest tests/test_metrics.py tests/test_benchmarks.py -v` passes.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_vis_occany/eval/metrics.py` | occupancy metrics | Sec. 4 | ~140 |
| `src/anima_vis_occany/eval/semantic_kitti.py` | SemanticKITTI adapter | App. A.1 | ~140 |
| `src/anima_vis_occany/eval/occ3d_nuscenes.py` | Occ3D-nuScenes adapter | App. A.1 | ~140 |
| `scripts/eval_semantic_kitti.py` | benchmark runner | Tables 1-4 | ~120 |
| `scripts/eval_occ3d_nuscenes.py` | benchmark runner | Tables 1-4 | ~120 |
| `scripts/build_parity_report.py` | markdown comparison report | Tables 1-4 | ~100 |
| `tests/test_metrics.py` | metric tests | — | ~80 |
| `tests/test_benchmarks.py` | adapter tests | — | ~90 |

## Architecture Detail (from paper)
### Inputs
- predicted voxel grid
- ground-truth voxel grid
- benchmark class metadata

### Outputs
- precision / recall / IoU
- semantic mIoU / mIoUsc
- parity markdown report

### Algorithm
```python
def evaluate_prediction(pred_voxels, gt_voxels, labels):
    geom = compute_geometry_metrics(pred_voxels, gt_voxels)
    sem = compute_semantic_metrics(pred_voxels, gt_voxels, labels)
    return {**geom, **sem}
```

## Dependencies
```toml
numpy = ">=1.26"
torchmetrics = ">=1.4"
scikit-learn = ">=1.5"
```

## Data Requirements
| Asset | Size | Path | Download |
|-------|------|------|----------|
| SemanticKITTI val labels | benchmark GT | `/mnt/forge-data/datasets/semantic_kitti` | stage manually |
| Occ3D-nuScenes val labels | benchmark GT | `/mnt/forge-data/datasets/occ3d_nuscenes` | stage manually |

## Test Plan
```bash
uv run pytest tests/test_metrics.py tests/test_benchmarks.py -v
uv run python scripts/build_parity_report.py --help
```

## References
- Paper: Sec. 4 "Experiments"
- Paper: Appendix A.1 "Datasets"
- Paper: Tables 1-4
- Depends on: PRD-03
- Feeds into: PRD-07
