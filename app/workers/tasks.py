import json
from typing import Any

from app.db.chroma_repository import ChromaRepository
from app.processing.pipeline import MediaPipeline
from app.processing.schemas import ProcessedVideo
from app.workers.celery_app import celery_app


def _searchable_text(processed: ProcessedVideo) -> str:
    parts = [p for p in [processed.caption, processed.transcript, processed.ocr_text] if p]
    return "\n\n".join(parts).strip()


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
        repo.upsert_document(item_id=processed.id, text=text, metadata=metadata)
        return {"status": "stored", "id": processed.id}

    repo.upsert_document(
        item_id=processed.id,
        text=processed.caption or "minimal_metadata_only",
        metadata={**metadata, "flag": "reprocess_needed"},
    )
    return {"status": "flagged_for_reprocess", "id": processed.id}
