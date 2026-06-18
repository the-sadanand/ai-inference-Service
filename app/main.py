
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import router
from app.config import get_settings
from app.logger import get_logger
from app.model_loader import ModelManager
from app.models import HealthResponse

logger = get_logger(__name__)
settings = get_settings()

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load ML model on startup; release resources on shutdown."""
    logger.info("Application starting up", extra={"env": settings.APP_ENV})
    try:
        manager = ModelManager.get_instance()
        manager.load()
        logger.info("Startup complete — model ready")
    except Exception as exc:
        logger.critical("STARTUP FAILED: cannot load model", extra={"error": str(exc)})
        # Allow the app to start so /health can still respond (degraded mode)
    yield
    # --- shutdown ---
    logger.info("Application shutting down")



def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.API_TITLE,
        version=settings.API_VERSION,
        description=(
            "Production-ready asynchronous AI inference microservice. "
            "Supports both synchronous (/predict_sync) and "
            "asynchronous (/predict_async) text classification."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS (restrict in production) ──────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.APP_ENV == "development" else [],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # ── Request timing middleware ──────────────────────────────────
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next) -> Response:  # type: ignore[type-arg]
        start = time.perf_counter()
        response: Response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        logger.debug(
            "Request handled",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round(elapsed_ms, 2),
            },
        )
        return response

    # ── Global exception handler ────────────────────────────────────
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled exception",
            extra={"path": request.url.path, "error": str(exc)},
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected error occurred. Please try again later."},
        )

    # ── Routers ─────────────────────────────────────────────────────
    app.include_router(router, prefix="")

    return app


app = create_app()
