import logging
from typing import Any

import redis.asyncio as redis
from redis.exceptions import RedisError

from app.core.config import get_settings

logger = logging.getLogger(__name__)

DEDUP_TTL_SECONDS = 86_400


class DedupService:
    def __init__(self) -> None:
        settings = get_settings()
        self._redis = redis.from_url(settings.redis_url, decode_responses=True)

    @staticmethod
    def _key(message_id: str) -> str:
        return f"dedup:msg:{message_id}"

    async def check_and_store(self, message_id: str) -> bool:
        try:
            stored = await self._redis.set(
                self._key(message_id),
                "1",
                ex=DEDUP_TTL_SECONDS,
                nx=True,
            )
        except RedisError as exc:
            logger.error(
                "Redis dedup check failed; failing open",
                extra={"extra_data": {"message_id": message_id, "error": str(exc)}},
            )
            return False

        duplicate = not bool(stored)
        if duplicate:
            logger.info("Duplicate webhook message hit", extra={"extra_data": {"message_id": message_id}})
        return duplicate

    async def health(self) -> dict[str, Any]:
        try:
            ok = await self._redis.ping()
        except RedisError as exc:
            logger.error("Redis dedup health check failed", extra={"extra_data": {"error": str(exc)}})
            return {"status": "unhealthy"}
        return {"status": "ok" if ok else "unhealthy"}

    async def close(self) -> None:
        await self._redis.aclose()
