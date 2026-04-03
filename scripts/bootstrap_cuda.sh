#!/usr/bin/env bash
# Bootstrap the Linux/CUDA training environment with uv.
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This bootstrap is only intended for Linux CUDA hosts."
  exit 1
fi

uv venv .venv --python 3.11
uv sync --extra dev --extra serve --extra cuda

# Server-only packages from the reference stack.
uv pip install --python .venv/bin/python xformers==0.0.29.post2
uv pip install --python .venv/bin/python torch-scatter --no-build-isolation

echo "CUDA bootstrap complete."
