import json
from typing import Any

from app.db.chroma_repository import ChromaRepository
from app.processing.pipeline import MediaPipeline
from app.processing.schemas import ProcessedVideo
from app.workers.celery_app import celery_app


CHUNK_WORDS = 500
CHUNK_OVERLAP_WORDS = 50


def _searchable_text(processed: ProcessedVideo) -> str:
    parts = [p for p in [processed.caption, processed.transcript] if p]
    combined = "\n\n".join(parts).strip()
    if combined:
        return combined
    return (processed.ocr_text or "").strip()


def _chunk_text(text: str, *, chunk_words: int = CHUNK_WORDS, overlap_words: int = CHUNK_OVERLAP_WORDS) -> list[tuple[str, int, int]]:
    words = text.split()
    if not words:
        return []
    if overlap_words >= chunk_words:
        overlap_words = max(0, chunk_words - 1)
    chunks: list[tuple[str, int, int]] = []
    start = 0
    total = len(words)
    while start < total:
        end = min(start + chunk_words, total)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append((chunk, start, end))
        if end >= total:
            break
        start = max(end - overlap_words, 0)
        if start == end:
            break
    return chunks


def _chroma_metadata(processed: ProcessedVideo) -> dict[str, Any]:
    return {
        "id": processed.id,
        "video": processed.video,
        "content_url": processed.content_url or "",
        "platform": processed.platform,
        "caption": processed.caption,
        "engagement_json": json.dumps(processed.engagement),
        "transcript": processed.transcript or "",
        "ocr_text": processed.ocr_text or "",
        "pipeline_version": processed.pipeline_version,
        "needs_reprocessing": processed.needs_reprocessing,
        "created_at": processed.created_at.isoformat(),
    }


@celery_app.task(bind=True, autoretry_for=(Exception,), retry_backoff=True, retry_kwargs={"max_retries": 3})
def process_ingestion_task(self, payload: dict) -> dict:  # noqa: ANN001
    pipeline = MediaPipeline()
    repo = ChromaRepository() 
    item_id = payload["id"]
    if repo.exists(item_id=item_id, url=str(payload["video"])):
        return {"status": "duplicate", "id": item_id}

    processed = pipeline.process(payload)
    metadata = _chroma_metadata(processed)
    text = _searchable_text(processed)

    if text:
        chunked = _chunk_text(text)
        if chunked:
            ids: list[str] = []
            documents: list[str] = []
            metadatas: list[dict[str, Any]] = []
            chunk_total = len(chunked)
            for idx, (chunk_text, start_word, end_word) in enumerate(chunked, start=1):
                chunk_id = f"{processed.id}:{idx}"
                chunk_meta = {
                    **metadata,
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                    "chunk_total": chunk_total,
                    "chunk_start_word": start_word,
                    "chunk_end_word": end_word,
                    "chunk_word_count": end_word - start_word,
                }
                ids.append(chunk_id)
                documents.append(chunk_text)
                metadatas.append(chunk_meta)
            repo.upsert_documents(ids=ids, documents=documents, metadatas=metadatas)
            return {"status": "stored", "id": processed.id, "chunks": chunk_total}

        repo.upsert_document(item_id=processed.id, text=text, metadata=metadata)
        return {"status": "stored", "id": processed.id, "chunks": 1}

    repo.upsert_document(
        item_id=processed.id,
        text=processed.caption or "minimal_metadata_only",
        metadata={**metadata, "flag": "reprocess_needed"},
    )
    return {"status": "flagged_for_reprocess", "id": processed.id}
