# VIS-OCCANY — Execution Ledger

Resume rule: Read this file completely before doing substantive work.
This project covers exactly one paper: OccAny: Generalized Unconstrained Urban 3D Occupancy (CVPR 2026).

## 1. Working Rules
- Work only inside `project_vis_occany/`
- Prefix every commit with `[VIS-OCCANY]`
- Use `uv`, never `pip`
- Keep the package and docs aligned on `VIS-OCCANY`
- Verify paper claims against `ASSETS.md`, `PRD.md`, and `prds/`

## 2. The Paper
- **Title**: OccAny: Generalized Unconstrained Urban 3D Occupancy
- **ArXiv**: 2603.23502
- **Link**: https://arxiv.org/abs/2603.23502
- **Repo**: https://github.com/valeoai/OccAny
- **Compute**: GPU-READY (GPU 1 free, all checkpoints on disk)
- **Verification status**: ArXiv ✅ | Repo ✅ | Paper read ✅ | PRD suite ✅ | All PRDs built ✅

## 3. Current Status
- **Date**: 2026-04-03
- **Phase**: ALL PRDs complete (01–07). CUDA optimization pipeline built.
- **MVP Readiness**: 90%
- **Accomplished**:
  1. Paper read and implementation facts extracted
  2. `ASSETS.md` created
  3. `PIPELINE_MAP.md` created
  4. Standard 7-PRD suite generated in `prds/`
  5. Task breakdown generated in `tasks/`
  6. Top-level `PRD.md` refreshed
  7. Foundation package scaffold (PRD-01) ✅
  8. Core model scaffold (PRD-02) — reconstruction, memory, rendering, losses ✅
  9. Inference scaffold (PRD-03) — checkpoints, TTVA, voxelizer, CLI ✅
  10. Evaluation module (PRD-04) — metrics, SemanticKITTI/Occ3D adapters, parity scripts ✅
  11. API & Docker (PRD-05) — FastAPI app, schemas, service, Dockerfile, docker-compose ✅
  12. ROS2 integration (PRD-06) — node, messages, launch file, contract tests ✅
  13. Production module (PRD-07) — manifest, health checks, validation scripts ✅
  14. ANIMA infra — Dockerfile.serve, docker-compose.serve.yml, .env.serve ✅
  15. Training configs — paper.toml, debug.toml ✅
  16. CUDA optimization — vectorized voxelizer (scatter_add), fused pipeline, AMP ✅
  17. Cached dataset loaders for shared_infra (KITTI voxels, DINOv2, pointclouds) ✅
  18. Training infrastructure — WarmupCosineScheduler, CheckpointManager, EarlyStopping ✅
  19. Batch finder and pipeline profiler scripts ✅
  20. nuScenes DINOv2 feature pre-computation script ✅
  21. 82 tests passing, ruff lint clean ✅
  22. anima_module.yaml fully populated ✅

## 4. GPU Server Assets (ALL ON DISK)
| Asset | Path | Status |
|-------|------|--------|
| OccAny checkpoints (23GB) | `/mnt/forge-data/models/occany/` | ✅ ON DISK |
| occany.pth | `/mnt/forge-data/models/occany/occany.pth` | ✅ |
| occany_recon.pth | `/mnt/forge-data/models/occany/occany_recon.pth` | ✅ |
| occany_plus_gen.pth | `/mnt/forge-data/models/occany/occany_plus_gen.pth` | ✅ |
| GroundingDINO | `/mnt/forge-data/models/occany/groundingdino_swinb_cogcoor.pth` | ✅ |
| SAM2.1 large | `/mnt/forge-data/models/occany/sam2.1_hiera_large.pt` | ✅ |
| MUSt3R_512 | `/mnt/forge-data/models/occany/MUSt3R_512.pth` | ✅ |
| DINOv2 ViT-B/14 | `/mnt/forge-data/models/dinov2_vitb14_pretrain.pth` | ✅ |
| KITTI dataset | `/mnt/forge-data/datasets/kitti/` | ✅ |
| nuScenes dataset | `/mnt/forge-data/datasets/nuscenes/` | ✅ |
| KITTI voxel cache (7481 files) | `/mnt/forge-data/shared_infra/datasets/kitti_voxel_cache/` | ✅ |
| KITTI DINOv2 features (7481) | `/mnt/forge-data/shared_infra/datasets/kitti_dinov2_features/` | ✅ |
| KITTI point cloud cache (7481) | `/mnt/forge-data/shared_infra/datasets/kitti_pointcloud_cache/` | ✅ |

## 5. What's Next — CUDA Optimization Phase
1. **Bootstrap CUDA env**: `bash scripts/bootstrap_cuda.sh` (reinstalls torch cu128)
2. **Profile pipeline**: `CUDA_VISIBLE_DEVICES=1 uv run python scripts/profile_pipeline.py`
3. **Pre-compute nuScenes DINOv2 features**: `CUDA_VISIBLE_DEVICES=1 uv run python scripts/precompute_nuscenes_features.py`
4. **Run batch finder**: `CUDA_VISIBLE_DEVICES=1 uv run python scripts/find_batch_size.py`
5. **Load real OccAny weights** into the model and run reference inference
6. **Export pipeline**: pth → safetensors → ONNX → TRT fp16 + fp32

## 6. Hardware
- **GPU Server**: 8x NVIDIA L4 (23GB each)
- **GPU 1**: FREE (0 MiB used)
- **GPU 5**: In use (19.5GB)
- **Target**: GPU 1 for profiling and inference

## 7. Resume Checklist
- Read [PRD.md](PRD.md)
- Read [ASSETS.md](ASSETS.md)
- Read [PIPELINE_MAP.md](PIPELINE_MAP.md)
- Run: `source .venv/bin/activate && uv run pytest tests/ && uv run ruff check src/ tests/`

## 8. Session Log
| Date | Agent | What Happened |
|------|-------|---------------|
| 2026-04-03 | ANIMA Research Agent | Project scaffolded |
| 2026-04-03 | Codex | Read paper, generated assets/PRD suite/tasks, normalized planning docs to VIS-OCCANY |
| 2026-04-03 | Codex | Completed PRD-01 foundation scaffold |
| 2026-04-03 | Codex | Completed PRD-02 core model scaffold |
| 2026-04-03 | Codex | Completed PRD-03 inference scaffold |
| 2026-04-03 | Opus | Completed PRD-04 through PRD-07 + ANIMA infra + CUDA optimization pipeline. 82 tests passing, lint clean. Full module build with evaluation, API, Docker, ROS2, production, CUDA voxelizer, cached datasets, training infrastructure, and profiling scripts. |
