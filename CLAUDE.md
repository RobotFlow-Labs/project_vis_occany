# VIS-OCCANY

## Paper
**OccAny: 3D Occupancy Prediction (CVPR 2026)**
arXiv: https://arxiv.org/abs/2603.23502

## Module Identity
- Codename: VIS-OCCANY
- Domain: Vision
- Part of ANIMA Intelligence Compiler Suite

## Structure
```
project_vis_occany/
├── pyproject.toml
├── configs/
├── src/anima_vis_occany/
├── tests/
├── scripts/
├── papers/          # Paper PDF
├── CLAUDE.md        # This file
├── NEXT_STEPS.md
├── ASSETS.md
└── PRD.md
```

## Commands
```bash
uv sync
uv run pytest
uv run ruff check src/ tests/
uv run ruff format src/ tests/
```

## Conventions
- Package manager: uv (never pip)
- Build backend: hatchling
- Python: >=3.10
- Config: TOML + Pydantic BaseSettings
- Lint: ruff
- Git commit prefix: [VIS-OCCANY]
