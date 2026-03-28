import logging
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import get_settings
from app.core.exceptions import AppHTTPException
from app.core.logging import configure_logging
from app.core.middleware import register_middlewares

configure_logging(logging.INFO)
settings = get_settings()
app = FastAPI(title=settings.app_name)
register_middlewares(app)
app.include_router(router, prefix=settings.api_prefix)


@app.exception_handler(AppHTTPException)
async def app_exception_handler(_: Request, exc: AppHTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={**(exc.detail or {}), "timestamp": datetime.now(timezone.utc).isoformat()},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    logging.getLogger(__name__).exception("Unhandled exception", extra={"extra_data": {"error": str(exc)}})
    return JSONResponse(
        status_code=500,
        content={
            "code": "internal_error",
            "message": "Unexpected server error",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
