# PRD-07: Production

> Module: VIS-OCCANY | Priority: P2
> Depends on: PRD-04, PRD-05, PRD-06
> Status: ⬜ Not started

## Objective
The module can be packaged, validated, and operated as a production-grade ANIMA component with explicit failure modes and reproducibility artifacts.

## Context (from paper)
OccAny reports concrete runtime and memory characteristics, and the reference repo distributes checkpoints through Hugging Face. ANIMA needs these folded into export, validation, and deployment rules.

**Paper reference**: Appendix B.6-B.7, repo README checkpoints

## Acceptance Criteria
- [ ] Export/manifests capture checkpoint ids, benchmark metadata, and runtime defaults.
- [ ] Health checks cover checkpoint presence, backend selection, and degraded semantic mode.
- [ ] Production validation script checks core metrics and latency budgets.
- [ ] Packaging flow documents how to stage artifacts for ANIMA deployment.
- [ ] Test: `uv run pytest tests/test_production.py -v` passes.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_vis_occany/production/manifest.py` | deployment manifest | Appendix B.7 | ~120 |
| `src/anima_vis_occany/production/health.py` | health/degradation rules | Appendix B.6-B.7 | ~100 |
| `scripts/validate_prod.py` | production validation | Tables 12-13 | ~120 |
| `scripts/export_manifest.py` | manifest export | repo checkpoints | ~100 |
| `tests/test_production.py` | production tests | — | ~80 |

## Architecture Detail (from paper)
### Inputs
- checkpoint bundle
- settings manifest
- benchmark smoke inputs

### Outputs
- deployment manifest
- health report
- validation summary

### Algorithm
```python
def validate_production(runtime):
    assert runtime.checkpoints_ready()
    assert runtime.latency_ms <= runtime.targets.render_budget_ms
    return runtime.health_report()
```

## Dependencies
```toml
pyyaml = ">=6.0"
huggingface-hub = ">=0.30"
```

## Data Requirements
| Asset | Size | Path | Download |
|-------|------|------|----------|
| released checkpoint set | production runtime | `/mnt/forge-data/models/occany` | Hugging Face |
| smoke inputs | small regression fixtures | `tests/fixtures/` | create locally |

## Test Plan
```bash
uv run pytest tests/test_production.py -v
uv run python scripts/validate_prod.py --help
```

## References
- Paper: Appendix B.6 "NVR complexity"
- Paper: Appendix B.7 "Model sizes and speeds"
- Reference repo: README checkpoints section
- Depends on: PRD-04, PRD-05, PRD-06
