# Digital Twin RAG (FastAPI + ChromaDB)

Production-grade backend for ingesting Instagram/TikTok media, processing multimodal signals, and serving a queryable RAG chat interface with memory.

## Stack

- FastAPI + Pydantic v2
- Celery + Redis (async jobs)
- ChromaDB (vector DB + metadata)
- Groq LLM (query rewrite + answer + fusion cleanup)
- EasyOCR + OpenCV + Faster-Whisper + Demucs
- yt-dlp for media download

## Quick Start

1. Install dependencies:

```bash
poetry install
```

2. Configure env:

```bash
cp .env.example .env
```

3. Run API:

```bash
poetry run uvicorn app.api.main:app --reload
```

4. Run worker:

```bash
poetry run celery -A app.workers.celery_app.celery_app worker --loglevel=info
```

## API

- `POST /api/v1/ingest`: enqueue media ingestion job (returns `job_id`)
- `POST /api/v1/chat`: semantic search + grounded response with memory
- `GET /health`: service health

## Notes

- Idempotency key is `id` or `url`.
- Collection is `videos_v2`; metadata includes `pipeline_version`.
- Temporary media is cleaned from `data/temp` after processing.
# RAG-Chat
# RAG-Chat
# RAG-Chat
