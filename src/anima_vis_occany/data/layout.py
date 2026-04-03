"""Benchmark constants and dataset layout for SemanticKITTI and Occ3D-nuScenes."""

from __future__ import annotations

from anima_vis_occany.types import BenchmarkSpec, VoxelGridSpec

# --- SemanticKITTI (Appendix A.1) ---

SEMANTIC_KITTI_CLASSES: tuple[str, ...] = (
    "car",
    "bicycle",
    "motorcycle",
    "truck",
    "other-vehicle",
    "person",
    "bicyclist",
    "motorcyclist",
    "road",
    "parking",
    "sidewalk",
    "other-ground",
    "building",
    "fence",
    "vegetation",
    "trunk",
    "terrain",
    "pole",
    "traffic-sign",
)

SEMANTIC_KITTI_GRID = VoxelGridSpec(
    shape=(256, 256, 32),
    voxel_size_m=0.2,
    origin_m=(0.0, -25.6, -2.0),
    semantic_classes=SEMANTIC_KITTI_CLASSES,
)

SEMANTIC_KITTI_BENCHMARK = BenchmarkSpec(
    name="semantic_kitti",
    voxel_grid=SEMANTIC_KITTI_GRID,
    sequence_length=10,
    supported_modes=("sequence", "monocular"),
)

# --- Occ3D-nuScenes (Appendix A.1) ---

OCC3D_NUSCENES_CLASSES: tuple[str, ...] = (
    "barrier",
    "bicycle",
    "bus",
    "car",
    "construction_vehicle",
    "motorcycle",
    "pedestrian",
    "traffic_cone",
    "trailer",
    "truck",
    "driveable_surface",
    "other_flat",
    "sidewalk",
    "terrain",
    "manmade",
    "vegetation",
)

OCC3D_NUSCENES_GRID = VoxelGridSpec(
    shape=(200, 200, 16),
    voxel_size_m=0.4,
    origin_m=(-40.0, -40.0, -1.0),
    semantic_classes=OCC3D_NUSCENES_CLASSES,
)

OCC3D_NUSCENES_BENCHMARK = BenchmarkSpec(
    name="occ3d_nuscenes",
    voxel_grid=OCC3D_NUSCENES_GRID,
    sequence_length=6,
    supported_modes=("sequence", "surround"),
)

# --- Dataset paths on GPU server ---

DATASET_PATHS = {
    "kitti": "/mnt/forge-data/datasets/kitti",
    "nuscenes": "/mnt/forge-data/datasets/nuscenes",
    "kitti_voxel_cache": "/mnt/forge-data/shared_infra/datasets/kitti_voxel_cache",
    "kitti_dinov2_features": "/mnt/forge-data/shared_infra/datasets/kitti_dinov2_features",
    "kitti_pointcloud_cache": "/mnt/forge-data/shared_infra/datasets/kitti_pointcloud_cache",
}

# --- Paper target metrics (Tables 1-4) ---

PAPER_TARGETS = {
    "semantic_kitti_sequence_iou": 25.91,
    "semantic_kitti_monocular_iou": 24.03,
    "semantic_kitti_sequence_miou": 7.28,
    "semantic_kitti_sequence_miousc": 13.53,
    "occ3d_nuscenes_sequence_iou": 23.55,
    "occ3d_nuscenes_surround_iou": 34.15,
    "occ3d_nuscenes_surround_miou": 6.66,
    "occ3d_nuscenes_surround_miousc": 10.32,
}

ANIMA_TARGETS = {
    "semantic_kitti_sequence_iou": 24.5,
    "semantic_kitti_monocular_iou": 22.5,
    "semantic_kitti_sequence_miou": 6.5,
    "semantic_kitti_sequence_miousc": 12.0,
    "occ3d_nuscenes_sequence_iou": 22.0,
    "occ3d_nuscenes_surround_iou": 32.0,
    "occ3d_nuscenes_surround_miou": 6.0,
    "occ3d_nuscenes_surround_miousc": 9.5,
}
