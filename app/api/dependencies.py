from app.services.ingestion_service import IngestionService
from app.services.search_service import SearchService


def get_ingestion_service() -> IngestionService:
    return IngestionService()


def get_search_service() -> SearchService:
    return SearchService()
