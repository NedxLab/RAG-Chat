from fastapi import APIRouter, Depends

from app.api.dependencies import get_dedup_service, get_ingestion_service, get_search_service
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    DedupHealthResponse,
    DedupRequest,
    DedupResponse,
    IngestRequest,
    IngestResponse,
)
from app.services.dedup_service import DedupService
from app.services.ingestion_service import IngestionService
from app.services.search_service import SearchService

router = APIRouter()


@router.get("/health")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/ingest", response_model=IngestResponse)
async def ingest_post(
    request: IngestRequest, service: IngestionService = Depends(get_ingestion_service)
) -> IngestResponse: 
    return service.enqueue_ingestion(request)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest, service: SearchService = Depends(get_search_service)
) -> ChatResponse:
    return await service.chat(request)


@router.post("/webhook/dedup", response_model=DedupResponse)
async def webhook_dedup(
    request: DedupRequest, service: DedupService = Depends(get_dedup_service)
) -> DedupResponse:
    duplicate = await service.check_and_store(request.message_id)
    return DedupResponse(duplicate=duplicate, message_id=request.message_id)


@router.get("/webhook/dedup/health", response_model=DedupHealthResponse)
async def webhook_dedup_health(
    service: DedupService = Depends(get_dedup_service),
) -> DedupHealthResponse:
    status = await service.health()
    return DedupHealthResponse(**status)
