"""Pre-compute DINOv2 features for nuScenes and cache to shared_infra.

Usage:
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/precompute_nuscenes_features.py \
        --output-dir /mnt/forge-data/shared_infra/datasets/nuscenes_dinov2_features \
        --model-path /mnt/forge-data/models/dinov2_vitb14_pretrain.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F  # noqa: N812


def load_dinov2_backbone(model_path: str, device: torch.device) -> torch.nn.Module:
    """Load DINOv2 ViT-B/14 for feature extraction."""
    try:
        import timm
    except ImportError:
        print("[ERROR] timm not installed. Run: uv pip install timm")
        sys.exit(1)

    model = timm.create_model("vit_base_patch14_dinov2", pretrained=False)

    if Path(model_path).exists():
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        # Handle different checkpoint formats
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"[WARN] Missing keys: {len(missing)}")
    else:
        print(f"[WARN] Model weights not found at {model_path}, using random init")

    model = model.to(device).eval()
    return model


@torch.inference_mode()
def extract_features(
    model: torch.nn.Module,
    image: torch.Tensor,
    target_size: tuple[int, int] = (518, 518),
) -> torch.Tensor:
    """Extract patch-level DINOv2 features from a single image.

    Returns: [num_patches, feature_dim] fp16 tensor.
    """
    # Resize to DINOv2 input size (must be divisible by 14)
    img = image.unsqueeze(0)  # [1, 3, H, W]
    img = F.interpolate(img, size=target_size, mode="bilinear", align_corners=False)

    # DINOv2 normalization
    mean = torch.tensor([0.485, 0.456, 0.406], device=img.device).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=img.device).reshape(1, 3, 1, 1)
    img = (img - mean) / std

    features = model.forward_features(img)
    if isinstance(features, dict):
        features = features.get("x_norm_patchtokens", features.get("x", features))
    if features.ndim == 3:
        features = features[:, 1:, :]  # Remove CLS token

    return features.squeeze(0).half()  # [num_patches, feature_dim]


def process_nuscenes(
    data_root: str,
    output_dir: str,
    model_path: str,
    device: str = "cuda",
    max_samples: int = 0,
) -> None:
    """Process all nuScenes camera images and cache DINOv2 features."""
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device)
    model = load_dinov2_backbone(model_path, dev)

    # Find all sample images
    samples_dir = data_root / "samples"
    if not samples_dir.exists():
        print(f"[ERROR] No samples directory at {samples_dir}")
        return

    cameras = sorted([d.name for d in samples_dir.iterdir() if d.is_dir() and "CAM" in d.name])
    print(f"[INFO] Found cameras: {cameras}")

    total_processed = 0
    for cam in cameras:
        cam_dir = samples_dir / cam
        cam_out = output_dir / cam
        cam_out.mkdir(parents=True, exist_ok=True)

        images = sorted(cam_dir.glob("*.jpg")) + sorted(cam_dir.glob("*.png"))
        print(f"[INFO] Processing {cam}: {len(images)} images")

        for img_path in images:
            out_path = cam_out / f"{img_path.stem}.pt"
            if out_path.exists():
                total_processed += 1
                continue

            try:
                from PIL import Image

                img = Image.open(img_path).convert("RGB")
                img_np = np.array(img, dtype=np.float32) / 255.0
                img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).to(dev)

                features = extract_features(model, img_tensor)
                torch.save(features.cpu(), out_path)
                total_processed += 1

                if total_processed % 500 == 0:
                    print(f"  Processed {total_processed} images...")

            except Exception as e:
                print(f"  [ERROR] {img_path.name}: {e}")

            if max_samples > 0 and total_processed >= max_samples:
                print(f"[INFO] Reached max_samples={max_samples}, stopping.")
                return

    print(f"[DONE] Processed {total_processed} images → {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-compute DINOv2 features for nuScenes")
    parser.add_argument(
        "--data-root", default="/mnt/forge-data/datasets/nuscenes", help="nuScenes dataset root"
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/forge-data/shared_infra/datasets/nuscenes_dinov2_features",
    )
    parser.add_argument(
        "--model-path",
        default="/mnt/forge-data/models/dinov2_vitb14_pretrain.pth",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int, default=0, help="0=all")
    args = parser.parse_args()

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        print("[ERROR] CUDA not available")
        return 1

    process_nuscenes(
        data_root=args.data_root,
        output_dir=args.output_dir,
        model_path=args.model_path,
        device=args.device,
        max_samples=args.max_samples,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
