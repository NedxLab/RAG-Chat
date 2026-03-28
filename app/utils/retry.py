import logging
import time
from collections.abc import Callable
from functools import wraps
from typing import TypeVar

T = TypeVar("T")


def retry_with_backoff(
    stage: str, retries: int = 3, initial_delay: float = 1.0, factor: float = 2.0
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            delay = initial_delay
            logger = logging.getLogger(func.__module__)
            last_exc: Exception | None = None
            for attempt in range(1, retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    logger.warning(
                        "Retryable stage failure",
                        extra={"extra_data": {"stage": stage, "attempt": attempt, "error": str(exc)}},
                    )
                    if attempt < retries:
                        time.sleep(delay)
                        delay *= factor
            raise RuntimeError(f"{stage} failed after retries") from last_exc

        return wrapper

    return decorator
