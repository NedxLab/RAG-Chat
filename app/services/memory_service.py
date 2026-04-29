import json
from typing import Any

from redis import Redis

from app.core.config import get_settings
from app.core.constants import MAX_CHAT_HISTORY_MESSAGES


class MemoryService:
    def __init__(self) -> None:
        settings = get_settings()
        self._redis = Redis.from_url(settings.redis_url, decode_responses=True)
        self._limit = MAX_CHAT_HISTORY_MESSAGES

    def _key(self, session_id: str) -> str:
        return f"chat:history:{session_id}"

    def get_history(self, session_id: str) -> list[dict[str, Any]]:
        values = self._redis.lrange(self._key(session_id), 0, self._limit - 1)
        return [json.loads(item) for item in values]

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"role": role, "content": content}
        if metadata:
            payload["metadata"] = metadata
        key = self._key(session_id)
        self._redis.lpush(key, json.dumps(payload, ensure_ascii=True))
        self._redis.ltrim(key, 0, self._limit - 1)
