#!/usr/bin/env bash
# Bootstrap VIS-OCCANY CUDA environment on GPU server.
# Usage: cd /mnt/forge-data/modules/03_wave7/project_vis_occany && bash scripts/bootstrap_cuda.sh
set -euo pipefail

MODULE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$MODULE_DIR"

echo "[VIS-OCCANY] Bootstrapping CUDA environment..."
echo "[VIS-OCCANY] Module dir: $MODULE_DIR"

# 1. Create isolated venv
if [ ! -d ".venv" ]; then
    echo "[VIS-OCCANY] Creating .venv with Python 3.11..."
    uv venv .venv --python python3.11
fi

source .venv/bin/activate
echo "[VIS-OCCANY] Python: $(which python)"

# 2. Install torch cu128 FIRST (critical — must match server CUDA 12.x)
echo "[VIS-OCCANY] Installing PyTorch cu128..."
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 3. Sync project deps
echo "[VIS-OCCANY] Syncing project dependencies..."
uv sync --extra dev --extra serve --extra cuda

# 4. Install shared CUDA extensions from shared_infra
SHARED_WHEELS="/mnt/forge-data/shared_infra/cuda_extensions/wheels_py311_cu128"
if [ -d "$SHARED_WHEELS" ]; then
    echo "[VIS-OCCANY] Installing shared CUDA wheels..."
    for whl in "$SHARED_WHEELS"/*.whl; do
        [ -f "$whl" ] && uv pip install "$whl" 2>/dev/null || true
    done
fi

# Install deformable attention wheel if available
DEFORM_WHL="/mnt/forge-data/shared_infra/cuda_extensions/deformable_attention/dist/ms_deform_attn-1.0-cp311-cp311-linux_x86_64.whl"
if [ -f "$DEFORM_WHL" ]; then
    echo "[VIS-OCCANY] Installing deformable attention..."
    uv pip install "$DEFORM_WHL" 2>/dev/null || true
fi

# 5. Additional CUDA packages
echo "[VIS-OCCANY] Installing additional packages..."
uv pip install pillow scipy tqdm tensorboard safetensors onnx accelerate 2>/dev/null || true

# 6. Verify CUDA
echo ""
echo "[VIS-OCCANY] Verification:"
python -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  CUDA version: {torch.version.cuda}')
    print(f'  GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'  GPU {i}: {props.name} ({props.total_mem // 1024**2}MB)')
"

# 7. Verify package import
python -c "from anima_vis_occany import load_settings; print('  Package import: OK')" 2>/dev/null || echo "  Package import: FAIL (run 'uv sync' again)"

# 8. Create output dirs
mkdir -p /mnt/artifacts-datai/checkpoints/project_vis_occany
mkdir -p /mnt/artifacts-datai/logs/project_vis_occany
mkdir -p /mnt/artifacts-datai/exports/project_vis_occany
mkdir -p /mnt/artifacts-datai/tensorboard/project_vis_occany

echo ""
echo "[VIS-OCCANY] CUDA bootstrap complete."
echo "[VIS-OCCANY] Next: CUDA_VISIBLE_DEVICES=1 uv run python scripts/profile_pipeline.py"
