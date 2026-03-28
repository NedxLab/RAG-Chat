FROM python:3.11-slim

WORKDIR /app
RUN pip install poetry

COPY pyproject.toml README.md ./
RUN poetry config virtualenvs.create false && poetry install --no-interaction --no-root

COPY . .
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
