# VIS-OCCANY — Asset Manifest

## Paper
- Title: OccAny: Generalized Unconstrained Urban 3D Occupancy
- ArXiv: 2603.23502
- Authors: Anh-Quan Cao, Tuan-Hung Vu
- Project page: https://valeoai.github.io/OccAny
- Reference repo: https://github.com/valeoai/OccAny

## Status: ALMOST

The paper has been read and the PRD suite has been generated. No checkpoints or datasets are staged in this module repo yet.

## Pretrained Weights
| Model | Size | Source | Path on Server | Status |
|-------|------|--------|----------------|--------|
| OccAny (`occany.pth`) | Must3R + SAM2 | https://huggingface.co/anhquancao/OccAny/tree/main/checkpoints | `/mnt/forge-data/models/occany/occany.pth` | MISSING |
| OccAny recon (`occany_recon.pth`) | reconstruction-only | https://huggingface.co/anhquancao/OccAny/tree/main/checkpoints | `/mnt/forge-data/models/occany/occany_recon.pth` | MISSING |
| OccAny+ (`occany_plus_gen.pth`) | DA3 + SAM3 | https://huggingface.co/anhquancao/OccAny/tree/main/checkpoints | `/mnt/forge-data/models/occany/occany_plus_gen.pth` | MISSING |
| OccAny+ recon (`occany_plus_recon.pth`) | reconstruction-only | https://huggingface.co/anhquancao/OccAny/tree/main/checkpoints | `/mnt/forge-data/models/occany/occany_plus_recon.pth` | MISSING |
| OccAny+ recon 1.1B (`occany_plus_recon_1B.pth`) | DA3 1.1B | https://huggingface.co/anhquancao/OccAny/tree/main/checkpoints | `/mnt/forge-data/models/occany/occany_plus_recon_1B.pth` | MISSING |
| GroundingDINO (`groundingdino_swinb_cogcoor.pth`) | Swin-B | https://huggingface.co/anhquancao/OccAny/tree/main/checkpoints | `/mnt/forge-data/models/groundingdino/groundingdino_swinb_cogcoor.pth` | MISSING |
| SAM2.1 large (`sam2.1_hiera_large.pt`) | large | https://huggingface.co/anhquancao/OccAny/tree/main/checkpoints | `/mnt/forge-data/models/sam2/sam2.1_hiera_large.pt` | MISSING |

## Datasets
| Dataset | Size | Split | Source | Path | Status |
|---------|------|-------|--------|------|--------|
| Waymo Open | urban driving | train | paper Sec. 4 / Appendix A.2 | `/mnt/forge-data/datasets/waymo_open` | MISSING |
| DDAD | urban driving | train | paper Sec. 4 | `/mnt/forge-data/datasets/ddad` | MISSING |
| PandaSet | urban driving | train | paper Sec. 4 | `/mnt/forge-data/datasets/pandaset` | MISSING |
| VKITTI2 | synthetic urban driving | train | paper Sec. 4 | `/mnt/forge-data/datasets/vkitti2` | MISSING |
| ONCE | urban driving | train | paper Sec. 4 | `/mnt/forge-data/datasets/once` | MISSING |
| SemanticKITTI | 22 sequences, 256x256x32 occupancy grid | val / seq 8 eval | paper Appendix A.1 | `/mnt/forge-data/datasets/semantic_kitti` | MISSING |
| Occ3D-nuScenes | 1,000 20-second sequences, 200x200x16 occupancy grid | val / 150 sequences eval | paper Appendix A.1 | `/mnt/forge-data/datasets/occ3d_nuscenes` | MISSING |

## Hyperparameters (from paper)
| Param | Value | Paper Section |
|-------|-------|---------------|
| optimizer | AdamW | Appendix A.2 |
| learning_rate | `7e-5` | Appendix A.2 |
| min_learning_rate | `1e-6` | Appendix A.2 |
| scheduler | cosine decay | Appendix A.2 |
| warmup | 3 epochs | Appendix A.2 |
| epochs_per_stage | 100 | Appendix A.2 |
| effective_batch_size | 64 | Appendix A.2 |
| train_samples | 50,000 total, 10,000 per dataset | Appendix A.2 |
| input_frame_count | `N in [6, 10]` | Sec. 3.4 / Appendix A.2 |
| frame_sampling | 2 Hz | Sec. 3.4 |
| sequence_training | mono-view then mixed surround-view at 1:1 | Appendix A.2 |
| rendering_training | sequential-only | Appendix A.2 |

## Expected Metrics (from paper)
| Benchmark | Metric | Paper Value | Our Target |
|-----------|--------|-------------|-----------|
| SemanticKITTI sequence | IoU | 25.91 | >= 24.5 |
| Occ3D-nuScenes sequence | IoU | 23.55 | >= 22.0 |
| SemanticKITTI monocular | IoU | 24.03 | >= 22.5 |
| Occ3D-nuScenes surround-view | IoU | 34.15 | >= 32.0 |
| SemanticKITTI sequence semantic occupancy | mIoU / mIoUsc | 7.28 / 13.53 | >= 6.5 / 12.0 |
| Occ3D-nuScenes surround semantic occupancy | mIoU / mIoUsc | 6.66 / 10.32 | >= 6.0 / 9.5 |

## Reference Runtime / Hardware
| Item | Paper / Repo Value | Source |
|------|--------------------|--------|
| training GPUs | 16x NVIDIA A100 40GB | Appendix A.2 |
| reconstruction + rendering training time | ~40h + ~30h | Appendix A.2 |
| OccAny params | ~651.1M | Appendix B.7, Table 13 |
| surround inference reconstruction time | 93.8 ms | Appendix B.7, Table 13 |
| surround inference render time | 123.2 ms | Appendix B.7, Table 13 |
| NVR complexity example | 10 aug. frames => 0.227 s / 8.005 GB on one A100 | Appendix B.6, Table 12 |

## Notes
- The local repo still contains the stale `anima_izanagi` scaffold. PRD-01 converts the package and config surface to `anima_vis_occany`.
- The ANIMA implementation should preserve the paper's metric prediction, segmentation-forcing loss, and NVR/TTVA inference path, while simplifying the dependency surface where possible.
