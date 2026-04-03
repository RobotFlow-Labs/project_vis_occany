# VIS-OCCANY: OccAny — Implementation PRD
## ANIMA Wave-7 Vision Module

**Status:** PRD Suite Ready
**Version:** 0.2
**Date:** 2026-04-03
**Paper:** OccAny: Generalized Unconstrained Urban 3D Occupancy
**Paper Link:** https://arxiv.org/abs/2603.23502
**Reference Repo:** https://github.com/valeoai/OccAny
**Functional Name:** VIS-occany
**Codename:** VIS-OCCANY
**Stack:** ANIMA Intelligence Compiler Suite

## 1. Executive Summary
VIS-OCCANY reproduces the core OccAny recipe for generalized urban 3D occupancy prediction: metric pointmap reconstruction, segmentation-forcing regularization, and novel-view rendering for completion. The ANIMA version will keep the paper's zero-shot generalization behavior while reshaping the code into a clean package with reproducible evaluation, API serving, and ROS2 integration.

## 2. Paper Verification Status
- [x] ArXiv ID verified
- [x] Paper PDF read
- [x] Reference repository verified
- [x] Training recipe extracted
- [x] Datasets and benchmark geometry extracted
- [ ] Reference checkpoints downloaded locally
- [ ] Reference demo exercised locally
- [ ] ANIMA reproduction implemented
- **Verdict:** READY FOR IMPLEMENTATION

## 3. What We Take From The Paper
- MUSt3R-family reconstruction backbone with metric pointmap prediction.
- Per-frame outputs: SAM2-like features, global/local pointmaps, confidence maps, and registered poses.
- Dynamic scene memory across reconstruction frames.
- Segmentation Forcing loss weighted by geometry confidence.
- Novel View Rendering plus TTVA for geometry completion.
- Final occupancy via point aggregation and trilinear voxelization.
- Sequence, monocular, and surround-view inference modes.

## 4. What We Skip
- Full reproduction of every baseline from the paper.
- The heavier OccAny+ DA3/SAM3 variant in the first ANIMA milestone.
- Gradio/notebook-centric demo tooling from the reference repo.
- Full third-party vendoring of the original repository into this module repo.

## 5. What We Adapt
- Convert the project from the stale `IZANAGI` scaffold to `VIS-OCCANY`.
- Use `uv`, hatchling, Pydantic settings, and repo-local ANIMA conventions.
- Split the implementation into PRDs and session-sized tasks.
- Keep inference and evaluation modular so later MLX or lightweight deployment paths remain possible even if training stays CUDA-first.

## 6. Architecture
### Core tensors
- input frames: `Tensor[N, H, W, 3]`
- SAM2-like features: `Tensor[N, H', W', C]`
- global pointmaps: `Tensor[N, H, W, 3]`
- local pointmaps: `Tensor[N, H, W, 3]`
- confidence: `Tensor[N, H, W]`
- poses: `Tensor[N, 7]`
- scene memory: `Tensor[H', W', C * Nrec]`
- voxel grid:
  - SemanticKITTI eval: `Tensor[256, 256, 32]`
  - Occ3D-nuScenes eval: `Tensor[200, 200, 16]`

### Planned package layout
- `src/anima_vis_occany/config.py`
- `src/anima_vis_occany/model/`
- `src/anima_vis_occany/training/`
- `src/anima_vis_occany/inference/`
- `src/anima_vis_occany/eval/`
- `src/anima_vis_occany/api/`
- `ros2/`

## 7. Implementation Phases
### Phase 1 — Foundation + Model
- PRD-01 Foundation
- PRD-02 Core Model

### Phase 2 — Inference + Evaluation
- PRD-03 Inference
- PRD-04 Evaluation

### Phase 3 — Interfaces
- PRD-05 API & Docker
- PRD-06 ROS2 Integration

### Phase 4 — Productionization
- PRD-07 Production

## 8. Datasets
| Dataset | Role | Paper Notes | Phase Needed |
|---------|------|-------------|-------------|
| Waymo | training | mixed urban training source | PRD-01 / PRD-02 |
| DDAD | training | mixed urban training source | PRD-01 / PRD-02 |
| PandaSet | training | mixed urban training source | PRD-01 / PRD-02 |
| VKITTI2 | training | synthetic urban training source | PRD-01 / PRD-02 |
| ONCE | training | mixed urban training source | PRD-01 / PRD-02 |
| SemanticKITTI | OOD eval | sequence + monocular benchmarks | PRD-04 |
| Occ3D-nuScenes | OOD eval | sequence + surround-view benchmarks | PRD-04 |

## 9. Dependencies on Other Wave Projects
| Needs output from | What it provides |
|------------------|------------------|
| None required | This module is self-contained at the model level |
| Optional future stack integration | occupancy consumption in downstream planning modules |

## 10. Success Criteria
- Paper-critical modules exist with unit-tested interfaces.
- Sequence inference produces voxel occupancy bundles from RGB-only inputs.
- SemanticKITTI sequence IoU reaches at least 24.5 and monocular IoU at least 22.5.
- Occ3D-nuScenes surround-view IoU reaches at least 32.0.
- FastAPI and ROS2 surfaces can consume image inputs and emit occupancy outputs without retraining logic embedded in serving code.

## 11. Risk Assessment
- The reference method is CUDA- and third-party-heavy, so naive direct porting would clash with the lightweight ANIMA module shape.
- The repo currently uses a stale package name/config scaffold; failing to normalize this early would create a long-lived mismatch.
- Training data is large and not staged locally, so early milestones must focus on reproducible inference/evaluation plumbing before full training.
- Promptable semantics depend on external grounding + SAM assets, which should stay optional in the first implementation pass.

## 12. Build Plan
| PRD# | Task | Depends On | Status |
|------|------|------------|--------|
| [PRD-01](prds/PRD-01-foundation.md) | Foundation, package normalization, settings, dataset schemas | None | ⬜ |
| [PRD-02](prds/PRD-02-core-model.md) | Reconstruction, scene memory, segmentation forcing, rendering core | PRD-01 | ⬜ |
| [PRD-03](prds/PRD-03-inference.md) | Checkpoints, TTVA, voxelization, semantic prompting | PRD-02 | ⬜ |
| [PRD-04](prds/PRD-04-evaluation.md) | Benchmark adapters, metrics, parity reports | PRD-03 | ⬜ |
| [PRD-05](prds/PRD-05-api-docker.md) | FastAPI serving, Docker, health checks | PRD-03 | ⬜ |
| [PRD-06](prds/PRD-06-ros2-integration.md) | ROS2 bridge and launch flows | PRD-03 | ⬜ |
| [PRD-07](prds/PRD-07-production.md) | Export, hardening, packaging, ops validation | PRD-04, PRD-05, PRD-06 | ⬜ |

## 13. Immediate Next Move
Execute `tasks/PRD-0101.md`, `tasks/PRD-0102.md`, and `tasks/PRD-0103.md` to normalize the project structure and establish the benchmark/data contracts before touching model code.
