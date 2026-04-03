# PRD-05: API & Docker

> Module: VIS-OCCANY | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective
A service layer exposes inference over HTTP and ships with Docker assets suitable for local or cluster deployment.

## Context (from paper)
The reference repo ships as scripts, but ANIMA modules need composable runtime interfaces. This PRD packages inference without changing the underlying occupancy algorithm.

**Paper reference**: Sec. 3.3, repo README inference surface

## Acceptance Criteria
- [ ] FastAPI service accepts image bundles and inference mode settings.
- [ ] Health endpoint validates checkpoint availability and backend readiness.
- [ ] Dockerfile and compose file run the service consistently with repo conventions.
- [ ] API smoke tests exercise geometry-only inference path.
- [ ] Test: `uv run pytest tests/test_api.py -v` passes.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_vis_occany/api/app.py` | FastAPI app | Sec. 3.3 | ~140 |
| `src/anima_vis_occany/api/schemas.py` | request/response schemas | — | ~100 |
| `src/anima_vis_occany/api/service.py` | service orchestration | Sec. 3.3 | ~120 |
| `docker/Dockerfile` | service image | — | ~60 |
| `docker/docker-compose.yml` | local compose | — | ~50 |
| `tests/test_api.py` | API smoke tests | — | ~90 |

## Architecture Detail (from paper)
### Inputs
- multipart image upload or JSON payload with staged paths
- inference mode and checkpoint selection

### Outputs
- serialized occupancy bundle
- semantic occupancy bundle when enabled

### Algorithm
```python
@app.post("/infer")
def infer(request: InferenceRequest):
    bundle = service.run(request)
    return InferenceResponse.from_bundle(bundle)
```

## Dependencies
```toml
fastapi = ">=0.115"
uvicorn = ">=0.30"
python-multipart = ">=0.0.9"
```

## Data Requirements
| Asset | Size | Path | Download |
|-------|------|------|----------|
| checkpoints | required for serving | `/mnt/forge-data/models/occany` | Hugging Face |

## Test Plan
```bash
uv run pytest tests/test_api.py -v
docker compose -f docker/docker-compose.yml config
```

## References
- Paper: Sec. 3.3 "OccAny Inference"
- Reference repo: README quick start / inference commands
- Depends on: PRD-03
- Feeds into: PRD-07
