from redis.exceptions import RedisError

from app.services.dedup_service import DedupService


class FailingRedis:
    async def set(self, *args, **kwargs) -> bool:
        raise RedisError("connection refused")


async def _check_fail_open() -> bool:
    service = object.__new__(DedupService)
    service._redis = FailingRedis()
    return await service.check_and_store("mid.456")


def test_dedup_service_fails_open_on_redis_error() -> None:
    import asyncio

    duplicate = asyncio.run(_check_fail_open())

    assert duplicate is False
