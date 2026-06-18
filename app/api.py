
from celery.result import AsyncResult 
from fastapi import APIRouter, HTTPException, Request, status

from app.logger import get_logger
from app.model_loader import ModelManager
from app.models import (
    AsyncTaskResponse,
    HealthResponse,
    PredictionResponse,
    TaskStatusResponse,
    TextPayload,
)
from app.config import get_settings

logger = get_logger(__name__)
router = APIRouter()
settings = get_settings()

# home 
from fastapi import APIRouter

router = APIRouter()

@router.get("/", tags=["Root"])
async def root():
    return {
        "service": "AI Inference Service",
        "version": "1.0.0",
        "documentation": {
            "method": "GET",
            "path": "/docs"
        },
        "endpoints": [
            {
                "method": "GET",
                "path": "/health",
                "description": "Check API health status"
            },
            {
                "method": "POST",
                "path": "/predict_sync",
                "description": "Run synchronous inference"
            },
            {
                "method": "POST",
                "path": "/predict_async",
                "description": "Submit async inference task"
            },
            {
                "method": "GET",
                "path": "/status/{task_id}",
                "description": "Get async task status"
            }
        ]
    }

# Health

@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Liveness probe",
)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", version=settings.API_VERSION)



# Synchronous Prediction

@router.post(
    "/predict_sync",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Inference"],
    summary="Synchronous text classification",
    description=(
        "Submit text and receive the prediction and confidence score "
        "immediately. Suitable for short, low-latency inference requests."
    ),
)
async def predict_sync(payload: TextPayload, request: Request) -> PredictionResponse:
    """Run inference synchronously and return the result inline."""
    request_id = request.headers.get("X-Request-ID", "n/a")
    logger.info(
        "predict_sync called",
        extra={"request_id": request_id, "text_length": len(payload.text)},
    )

    manager = ModelManager.get_instance()
    try:
        prediction, confidence = manager.predict(payload.text)
    except RuntimeError as exc:
        logger.error("Model not ready", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not available. Please try again later.",
        )
    except Exception as exc:
        logger.error("Inference error", extra={"error": str(exc), "request_id": request_id})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Inference failed. Please contact support.",
        )

    logger.info(
        "predict_sync completed",
        extra={"request_id": request_id, "prediction": prediction, "confidence": confidence},
    )
    return PredictionResponse(
        prediction=prediction,
        confidence=confidence,
        text_preview=payload.text[:100],
    )



# Asynchronous Prediction

@router.post(
    "/predict_async",
    response_model=AsyncTaskResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Inference"],
    summary="Asynchronous text classification",
    description=(
        "Submit text and receive a task_id immediately. "
        "Poll GET /status/{task_id} for the result."
    ),
)
async def predict_async(payload: TextPayload, request: Request) -> AsyncTaskResponse:
    """Dispatch ML task to Celery and return the task_id immediately."""
    from tasks.ml_tasks import run_inference  # noqa: PLC0415

    request_id = request.headers.get("X-Request-ID", "n/a")
    logger.info(
        "predict_async called",
        extra={"request_id": request_id, "text_length": len(payload.text)},
    )

    try:
        task = run_inference.apply_async(args=[payload.text])
    except Exception as exc:
        logger.error(
            "Failed to enqueue task",
            extra={"error": str(exc), "request_id": request_id},
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not enqueue task. Redis may be unavailable.",
        )

    logger.info(
        "Task enqueued",
        extra={"task_id": task.id, "request_id": request_id},
    )
    return AsyncTaskResponse(task_id=task.id, status="PENDING")



# Task Status

@router.get(
    "/status/{task_id}",
    response_model=TaskStatusResponse,
    status_code=status.HTTP_200_OK,
    tags=["Inference"],
    summary="Poll async task status",
)
async def get_task_status(task_id: str, request: Request) -> TaskStatusResponse:
    """Return current status (and result if done) for a Celery task."""
    from tasks.celery_app import celery_app  # noqa: PLC0415

    request_id = request.headers.get("X-Request-ID", "n/a")
    logger.info(
        "status check",
        extra={"task_id": task_id, "request_id": request_id},
    )

    try:
        result = AsyncResult(task_id, app=celery_app)
        task_status = result.status
    except Exception as exc:
        logger.error("Status lookup failed", extra={"task_id": task_id, "error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve task status.",
        )

    # Distinguish genuinely unknown tasks from tasks that have not started yet.
    if task_status == "PENDING":
        backend = result.backend
        if backend is not None and hasattr(backend, "client"):
            try:
                key = backend.get_key_for_task(task_id)
                exists = backend.client.exists(key)
                if not exists:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Task '{task_id}' not found.",
                    )
            except HTTPException:
                raise
            except Exception:
                pass  # If we can't check, assume the task exists

    prediction: str | None = None
    confidence: float | None = None
    error: str | None = None

    if task_status == "SUCCESS":
        data = result.get(propagate=False)
        if isinstance(data, dict):
            prediction = data.get("prediction")
            confidence = data.get("confidence")
    elif task_status == "FAILURE":
        exc = result.result
        error = str(exc) if exc else "Unknown error"

    return TaskStatusResponse(
        task_id=task_id,
        status=task_status,
        prediction=prediction,
        confidence=confidence,
        error=error,
    )
