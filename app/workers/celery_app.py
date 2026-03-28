import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

from app.core.ssl_compat import configure_https_context, configure_native_thread_env

configure_https_context()
configure_native_thread_env()

from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "digital_twin_rag",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_acks_late=True,
    task_default_retry_delay=5,
    worker_prefetch_multiplier=1,
)

celery_app.autodiscover_tasks(["app.workers"])
