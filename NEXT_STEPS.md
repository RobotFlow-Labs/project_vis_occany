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
- **Compute**: GPU-NEED
- **Verification status**: ArXiv ✅ | Repo ✅ | Paper read ✅ | PRD suite ✅

## 3. Current Status
- **Date**: 2026-04-03
- **Phase**: PRD-01, PRD-02, and PRD-03 complete, PRD-04 ready
- **MVP Readiness**: 55%
- **Accomplished**:
  1. Paper read and implementation facts extracted
  2. `ASSETS.md` created
  3. `PIPELINE_MAP.md` created
  4. Standard 7-PRD suite generated in `prds/`
  5. Task breakdown generated in `tasks/`
  6. Top-level `PRD.md` refreshed
- 7. Foundation package scaffold implemented and verified
- 8. Python 3.11 + `uv` environment normalized
- 9. Minimal ANIMA infra files added (`anima_module.yaml`, serve/docker/train stubs)
- 10. Core model scaffold implemented: reconstruction wrapper, scene memory, rendering stage, and training losses
- 11. Added model tests plus core-model dependencies (`einops`, `timm`, `transformers`)
- 12. Inference scaffold implemented: checkpoint registry, TTVA sampler, tokenization, voxelization, optional semantic prompting, and CLI entrypoint
- **Current Active Task**: `tasks/PRD-0401.md`
- **Next Three Tasks**:
  1. `tasks/PRD-0401.md`
  2. `tasks/PRD-0402.md`
  3. `tasks/PRD-0403.md`
- **Blockers**:
  - Checkpoints not yet downloaded
  - Datasets not yet staged on shared storage
  - Training remains blocked until CUDA-host bootstrap is used with `scripts/bootstrap_cuda.sh`

## 4. Datasets
### Required for this paper
| Dataset | Role | Path | Status |
|---------|------|------|--------|
| Waymo | training | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/waymo_open` | MISSING |
| DDAD | training | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/ddad` | MISSING |
| PandaSet | training | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/pandaset` | MISSING |
| VKITTI2 | training | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/vkitti2` | MISSING |
| ONCE | training | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/once` | MISSING |
| SemanticKITTI | evaluation | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/semantic_kitti` | MISSING |
| Occ3D-nuScenes | evaluation | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/occ3d_nuscenes` | MISSING |

### Download / staging
- `bash scripts/download_data.sh`
- checkpoints: use Hugging Face snapshot download from `ASSETS.md`

## 5. Hardware
- Mac Studio M-series: MLX/dev only
- Shared CUDA cluster: required for parity training
- Paper reference hardware: 16x NVIDIA A100 40GB

## 6. Resume Checklist
- Read [PRD.md](PRD.md)
- Read [ASSETS.md](ASSETS.md)
- Read [PIPELINE_MAP.md](PIPELINE_MAP.md)
- Read the active task in `tasks/`
- Run the minimal validation commands before edits:
  - `uv sync`
  - `uv run pytest`
  - `uv run ruff check src/ tests/`

## 7. Session Log
| Date | Agent | What Happened |
|------|-------|---------------|
| 2026-04-03 | ANIMA Research Agent | Project scaffolded |
| 2026-04-03 | Codex | Read paper, generated assets/PRD suite/tasks, normalized planning docs to VIS-OCCANY |
| 2026-04-03 | Codex | Completed PRD-01 foundation scaffold, added Python 3.11/uv config split, created Gate 3 infra files, passed config/type tests and lint |
| 2026-04-03 | Codex | Completed PRD-02 core model scaffold, added reconstruction/memory/rendering/loss modules, synced dependencies, passed full pytest and ruff |
| 2026-04-03 | Codex | Completed PRD-03 inference scaffold, added checkpoint registry/TTVA/voxelizer/CLI flow, passed inference tests, full pytest, and CLI smoke run |
