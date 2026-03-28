from fastapi import APIRouter, Depends

from app.api.dependencies import get_ingestion_service, get_search_service
from app.api.schemas import ChatRequest, ChatResponse, IngestRequest, IngestResponse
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
