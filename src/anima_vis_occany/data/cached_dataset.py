"""GPU-server optimized dataset loaders using pre-computed shared_infra caches.

Avoids redundant computation by loading pre-computed:
- KITTI voxel grids [2, 256, 256, 32] (occupancy + semantics)
- KITTI DINOv2 features [512, 384] (tokens x feature_dim)
- KITTI point clouds [8192, 3] (xyz fp16)
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from anima_vis_occany.data.layout import DATASET_PATHS, SEMANTIC_KITTI_GRID


class CachedKITTIDataset(Dataset):
    """KITTI dataset backed by shared_infra pre-computed caches.

    Each sample returns a dict with:
        - voxel_occupancy: [256, 256, 32] binary occupancy grid
        - voxel_semantics: [256, 256, 32] semantic class labels
        - dinov2_features: [512, 384] DINOv2-Small/14 features
        - point_cloud: [8192, 3] xyz point cloud (fp16→fp32)
        - frame_id: int
    """

    def __init__(
        self,
        voxel_cache_dir: str | None = None,
        dinov2_cache_dir: str | None = None,
        pointcloud_cache_dir: str | None = None,
        split: str = "train",
        split_file: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.voxel_dir = Path(voxel_cache_dir or DATASET_PATHS["kitti_voxel_cache"])
        self.dinov2_dir = Path(dinov2_cache_dir or DATASET_PATHS["kitti_dinov2_features"])
        self.pc_dir = Path(pointcloud_cache_dir or DATASET_PATHS["kitti_pointcloud_cache"])
        self.device = device

        # Discover available frame IDs (intersection of all caches)
        voxel_ids = {int(p.stem) for p in self.voxel_dir.glob("*.pt")}
        dinov2_ids = {int(p.stem) for p in self.dinov2_dir.glob("*.pt")}
        pc_ids = {int(p.stem) for p in self.pc_dir.glob("*.pt")}
        all_ids = sorted(voxel_ids & dinov2_ids & pc_ids)

        if split_file and Path(split_file).exists():
            import json

            with open(split_file) as f:
                splits = json.load(f)
            self.frame_ids = sorted(set(splits.get(split, all_ids)) & set(all_ids))
        else:
            # Default 90/5/5 split
            n = len(all_ids)
            if split == "train":
                self.frame_ids = all_ids[: int(n * 0.9)]
            elif split == "val":
                self.frame_ids = all_ids[int(n * 0.9) : int(n * 0.95)]
            else:
                self.frame_ids = all_ids[int(n * 0.95) :]

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        fid = self.frame_ids[idx]
        fname = f"{fid:06d}.pt"

        voxel = torch.load(
            self.voxel_dir / fname, map_location=self.device, weights_only=True
        )
        dinov2 = torch.load(
            self.dinov2_dir / fname, map_location=self.device, weights_only=True
        )
        pc = torch.load(
            self.pc_dir / fname, map_location=self.device, weights_only=True
        )

        return {
            "voxel_occupancy": voxel[0].float(),  # [256, 256, 32]
            "voxel_semantics": voxel[1].long(),  # [256, 256, 32]
            "dinov2_features": dinov2.float(),  # [512, 384]
            "point_cloud": pc.float(),  # [8192, 3]
            "frame_id": fid,
        }

    @property
    def grid_spec(self) -> "VoxelGridSpec":
        return SEMANTIC_KITTI_GRID


class CachedKITTISequenceDataset(Dataset):
    """Loads sequences of N consecutive cached KITTI frames for reconstruction training."""

    def __init__(
        self,
        sequence_length: int = 6,
        voxel_cache_dir: str | None = None,
        dinov2_cache_dir: str | None = None,
        pointcloud_cache_dir: str | None = None,
        split: str = "train",
    ) -> None:
        self.seq_len = sequence_length
        self.base = CachedKITTIDataset(
            voxel_cache_dir=voxel_cache_dir,
            dinov2_cache_dir=dinov2_cache_dir,
            pointcloud_cache_dir=pointcloud_cache_dir,
            split=split,
        )
        # Only keep sequences where we have seq_len consecutive frames
        self.valid_starts: list[int] = []
        for i in range(len(self.base.frame_ids) - sequence_length + 1):
            start_fid = self.base.frame_ids[i]
            end_fid = self.base.frame_ids[i + sequence_length - 1]
            if end_fid - start_fid == sequence_length - 1:
                self.valid_starts.append(i)

    def __len__(self) -> int:
        return len(self.valid_starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | list[int]]:
        start = self.valid_starts[idx]
        samples = [self.base[start + i] for i in range(self.seq_len)]

        return {
            "voxel_occupancy": torch.stack([s["voxel_occupancy"] for s in samples]),
            "voxel_semantics": torch.stack([s["voxel_semantics"] for s in samples]),
            "dinov2_features": torch.stack([s["dinov2_features"] for s in samples]),
            "point_clouds": torch.stack([s["point_cloud"] for s in samples]),
            "frame_ids": [s["frame_id"] for s in samples],
        }


def get_dataloader(
    split: str = "train",
    batch_size: int = 4,
    num_workers: int = 4,
    pin_memory: bool = True,
    sequence_mode: bool = False,
    sequence_length: int = 6,
) -> torch.utils.data.DataLoader:
    """Factory for KITTI cached dataloader with optimal settings."""
    if sequence_mode:
        ds = CachedKITTISequenceDataset(
            sequence_length=sequence_length,
            split=split,
        )
    else:
        ds = CachedKITTIDataset(split=split)

    return torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(split == "train"),
        persistent_workers=num_workers > 0,
    )
