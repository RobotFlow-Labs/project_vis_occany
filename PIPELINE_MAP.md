# VIS-OCCANY — Pipeline Map

## End-to-End Flow
1. Ingest `N in [6, 10]` monocular or surround-view RGB frames.
2. Run 3D Reconstruction with the shared transformer encoder/decoder stack.
3. Predict per-frame:
   - SAM2-like feature maps `F_i`
   - global pointmaps `P_global[i,1]`
   - local pointmaps `P_local[i,i]`
   - confidence maps `C_i`
   - registered poses `v_i`
4. Build scene memory `M` across reconstruction frames.
5. Tokenize projected novel-view geometry + SAM features + confidence into rendering tokens `X_j`.
6. Run Novel View Rendering to infer rendered pointmaps/features for arbitrary viewpoints.
7. Aggregate reconstruction and rendered pointmaps, then voxelize with trilinear interpolation.
8. Optionally apply Grounded-SAM2 prompting + SAM2 propagation to obtain semantic occupancy labels.

## Paper Component to Module Mapping
| Paper Component | Paper Ref | Planned ANIMA Files | Covered By |
|----------------|-----------|----------------------|------------|
| Reconstruction encoder/decoder from MUSt3R family | Sec. 3.1 | `src/anima_vis_occany/model/reconstruction.py` | PRD-02 |
| Scene memory `M` across reconstruction frames | Sec. 3.1 Eq. (1) | `src/anima_vis_occany/model/memory.py` | PRD-02 |
| Pointmap / confidence / pose heads | Sec. 3.1 | `src/anima_vis_occany/model/heads.py` | PRD-02 |
| SAM2-like feature prediction head | Sec. 3.1 | `src/anima_vis_occany/model/segmentation.py` | PRD-02 |
| Segmentation Forcing loss | Sec. 3.4 Eq. (3) | `src/anima_vis_occany/training/losses.py` | PRD-02 |
| Novel-view tokenization | Sec. 3.2 | `src/anima_vis_occany/inference/tokenizer.py` | PRD-03 |
| Rendering encoder / decoder | Sec. 3.2 | `src/anima_vis_occany/model/rendering.py` | PRD-02, PRD-03 |
| Test-time View Augmentation (TTVA) | Sec. 3.3 | `src/anima_vis_occany/inference/ttva.py` | PRD-03 |
| Trilinear voxelization | Sec. 3.3 | `src/anima_vis_occany/inference/voxelizer.py` | PRD-03 |
| Grounded-SAM2 semantic occupancy pipeline | Sec. 3.3 | `src/anima_vis_occany/inference/semantics.py` | PRD-03 |
| SemanticKITTI evaluation | Sec. 4 / App. A.1 | `src/anima_vis_occany/eval/semantic_kitti.py` | PRD-04 |
| Occ3D-nuScenes evaluation | Sec. 4 / App. A.1 | `src/anima_vis_occany/eval/occ3d_nuscenes.py` | PRD-04 |
| API serving | repo inference surface | `src/anima_vis_occany/api/app.py` | PRD-05 |
| ROS2 bridge | ANIMA integration requirement | `ros2/anima_vis_occany_node.py` | PRD-06 |
| Export / production validation | Appendix B.6/B.7 + ANIMA ops | `scripts/export_*`, `scripts/validate_prod.py` | PRD-07 |

## Repo State vs Target State
| Area | Current State | Target State |
|------|---------------|-------------|
| package name | `src/anima_izanagi` | `src/anima_vis_occany` |
| config codename | `IZANAGI` | `VIS-OCCANY` |
| project plan | single stale scaffold PRD | 7 PRDs + tasks + updated ledger |
| datasets script | placeholder only | explicit dataset checks + documented paths |
| evaluation | absent | SemanticKITTI + Occ3D-nuScenes reproducibility harness |
| interfaces | absent | CLI + FastAPI + ROS2 |

## Critical Interfaces
| Interface | Input | Output | Owner PRD |
|----------|-------|--------|-----------|
| reconstruction forward | `Tensor[N,H,W,3]` | pointmaps, confidence, poses, SAM features, memory | PRD-02 |
| rendering forward | memory + novel-view tokens | rendered pointmaps/features | PRD-02 / PRD-03 |
| inference pipeline | RGB sequence + optional prompts | voxel occupancy + optional semantic masks | PRD-03 |
| evaluation runner | saved predictions + GT | IoU / mIoU / mIoUsc reports | PRD-04 |
| API request | JSON + uploaded images | serialized occupancy bundle | PRD-05 |
| ROS2 node | synchronized image topics | occupancy topic / visualization | PRD-06 |

## Build Order
1. PRD-01 Foundation
2. PRD-02 Core Model
3. PRD-03 Inference
4. PRD-04 Evaluation
5. PRD-05 API & Docker
6. PRD-06 ROS2 Integration
7. PRD-07 Production
