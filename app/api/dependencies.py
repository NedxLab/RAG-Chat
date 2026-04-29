from functools import lru_cache

from app.services.ingestion_service import IngestionService
from app.services.dedup_service import DedupService
from app.services.search_service import SearchService


def get_ingestion_service() -> IngestionService:
    return IngestionService()


def get_search_service() -> SearchService:
    return SearchService()


@lru_cache(maxsize=1)
def get_dedup_service() -> DedupService:
    return DedupService()
