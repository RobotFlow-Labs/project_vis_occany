FROM python:3.11-slim AS base
WORKDIR /app
RUN pip install --no-cache-dir uv

FROM base AS deps
COPY pyproject.toml .
RUN uv sync --extra serve --no-dev

FROM deps AS runtime
COPY src/ src/
COPY configs/ configs/
ENV ANIMA_MODULE_NAME=vis_occany
ENV ANIMA_SERVE_PORT=8080
EXPOSE 8080
CMD ["uv", "run", "uvicorn", "anima_vis_occany.api.app:app", "--host", "0.0.0.0", "--port", "8080"]
