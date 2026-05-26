FROM python:3.12-bookworm AS builder

# Нам нужны gcc и g++ для сборки lightsim2grid. Ставим их.
RUN apt-get update && apt-get install -y build-essential

RUN pip install --no-cache-dir poetry
WORKDIR /app
COPY pyproject.toml poetry.lock* ./


RUN poetry config virtualenvs.in-project true \
    && poetry install --no-interaction --no-ansi --no-root


FROM python:3.12-slim-bookworm

WORKDIR /app

# изолированную папку /app/.venv, где уже лежит собранный PyTorch и lightsim2grid.
COPY --from=builder /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH"

# Копируем код 
COPY . .

# CMD ["python", "train_pipeline.py"]

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
