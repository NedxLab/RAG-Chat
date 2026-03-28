import logging

from kombu.exceptions import OperationalError

from app.api.schemas import IngestRequest, IngestResponse
from app.core.exceptions import ServiceUnavailableException
from app.utils.security import validate_media_url
from app.workers.tasks import process_ingestion_task

logger = logging.getLogger(__name__)


class IngestionService:
    def enqueue_ingestion(self, request: IngestRequest) -> IngestResponse:
        validate_media_url(str(request.video))
        try:
            task = process_ingestion_task.delay(request.model_dump(mode="json"))
        except OperationalError as exc:
            logger.exception("Failed to enqueue ingestion task", extra={"extra_data": {"error": str(exc)}})
            raise ServiceUnavailableException("Queue backend is unavailable. Ensure Redis and Celery are running.") from exc
        return IngestResponse(job_id=task.id)
