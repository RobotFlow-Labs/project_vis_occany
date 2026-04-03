FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir uv
COPY . .
RUN uv sync --extra serve --extra dev

CMD ["uv", "run", "uvicorn", "anima_vis_occany.serve:app", "--host", "0.0.0.0", "--port", "8000"]
