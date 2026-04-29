# Digital Twin RAG (FastAPI + ChromaDB)

Production-grade backend for ingesting Instagram/TikTok media, processing multimodal signals, and serving a queryable RAG chat interface with memory.

## Stack

- FastAPI + Pydantic v2
- Celery + Redis (async jobs, chat memory, webhook deduplication)
- ChromaDB (vector DB + metadata)
- Ollama-compatible LLM endpoint (query rewrite, classification, answer generation, summarization, fusion cleanup)
- EasyOCR + OpenCV + Faster-Whisper + Demucs
- yt-dlp for media download

## Quick Start

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure env:

```bash
cp .env.example .env
```

4. Start Redis and any other local services you need.

With Docker Compose:

```bash
docker compose -f docker/docker-compose.yml up redis
```

5. Run API:

```bash
uvicorn app.api.main:app --reload
```

6. Run worker:

```bash
celery -A app.workers.celery_app.celery_app worker --loglevel=info
```

## Test

```bash
pytest -q
```

## API

- `POST /api/v1/ingest`: enqueue media ingestion job (returns `job_id`)
- `POST /api/v1/chat`: semantic search + grounded creator-style response with memory
- `POST /api/v1/webhook/dedup`: atomic Redis dedup check for Facebook/Instagram webhook `message_id`
- `GET /api/v1/webhook/dedup/health`: Redis dedup health check
- `GET /api/v1/health`: service health

### Webhook Dedup

Request:

```json
{
  "message_id": "mid.example"
}
```

Response:

```json
{
  "duplicate": false,
  "message_id": "mid.example"
}
```

Dedup keys use `dedup:msg:{message_id}` with a 24-hour TTL. The check is atomic via Redis `SET NX EX`; if Redis is unavailable, the service logs the error and fails open with `duplicate: false`.

### Chat Behavior

- User intent classification includes a deterministic keyword safety net for phrases like `I want to learn`, `show me`, `teach me`, and `help me`.
- Follow-up replies are classified against the previous assistant follow-up question.
- The service reuses existing context when sufficient, otherwise rewrites the follow-up into a standalone search query and retrieves again.
- Answers are formatted as first-person creator DMs with one video link and a final follow-up question.
- Final answers are capped at 1000 characters, including the video link and follow-up question. Longer answers are summarized again by the LLM.

## Notes

- Idempotency key is `id` or `url`.
- Collection is `videos_v2`; metadata includes `pipeline_version`.
- Temporary media is cleaned from `data/temp` after processing.
