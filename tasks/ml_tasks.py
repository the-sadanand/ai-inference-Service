
from __future__ import annotations

import traceback

from celery import Task, signals  # type: ignore
from celery.utils.log import get_task_logger  # type: ignore

from app.model_loader import ModelManager
from tasks.celery_app import celery_app

logger = get_task_logger(__name__)



# Load model once per worker process

@signals.worker_process_init.connect
def init_worker(**kwargs: object) -> None:
    """Called once when each worker process starts — load the model here."""
    logger.info("Worker process initializing — loading model artifacts")
    try:
        ModelManager.get_instance().load()
        logger.info("Worker model artifacts loaded successfully")
    except Exception as exc:
        logger.critical("Worker FAILED to load model: %s", exc)
        raise



# Base task class for shared retry/error logic

class InferenceTask(Task):
    """Base class that adds structured error logging."""

    abstract = True

    def on_failure(
        self, exc: Exception, task_id: str, args: list, kwargs: dict, einfo: object
    ) -> None:
        logger.error(
            "Task failed",
            extra={
                "task_id": task_id,
                "exception": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        super().on_failure(exc, task_id, args, kwargs, einfo)

    def on_retry(
        self, exc: Exception, task_id: str, args: list, kwargs: dict, einfo: object
    ) -> None:
        logger.warning(
            "Task retrying",
            extra={"task_id": task_id, "exception": str(exc)},
        )
        super().on_retry(exc, task_id, args, kwargs, einfo)

    def on_success(self, retval: dict, task_id: str, args: list, kwargs: dict) -> None:
        logger.info(
            "Task succeeded",
            extra={
                "task_id": task_id,
                "prediction": retval.get("prediction") if isinstance(retval, dict) else None,
                "confidence": retval.get("confidence") if isinstance(retval, dict) else None,
            },
        )
        super().on_success(retval, task_id, args, kwargs)



# ML inference task

@celery_app.task(
    bind=True,
    base=InferenceTask,
    name="tasks.ml_tasks.run_inference",
    max_retries=3,
    default_retry_delay=5,
    track_started=True,
)
def run_inference(self: Task, text: str) -> dict:

    task_id: str = self.request.id  # type: ignore[attr-defined]

    logger.info("Starting inference", extra={"task_id": task_id, "text_length": len(text)})

    try:
        is_eager = self.request.is_eager  # type: ignore[attr-defined]
    except AttributeError:
        is_eager = False

    if not is_eager:
        try:
            self.update_state(state="PROGRESS", meta={"status": "running inference"})
        except Exception:
            pass  # Non-fatal; don't fail the task just because status update failed

    try:
        manager = ModelManager.get_instance()
        if not manager._loaded:
            # Fallback: load if signal somehow didn't fire (e.g. eager mode in tests)
            manager.load()

        prediction, confidence = manager.predict(text)

    except FileNotFoundError as exc:
        # Permanent failure — do not retry
        logger.error("Model file missing", extra={"task_id": task_id, "error": str(exc)})
        raise

    except MemoryError as exc:
        logger.error("OOM during inference", extra={"task_id": task_id, "error": str(exc)})
        raise self.retry(exc=exc)

    except Exception as exc:
        logger.error(
            "Inference error",
            extra={
                "task_id": task_id,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise self.retry(exc=exc)

    logger.info(
        "Inference complete",
        extra={"task_id": task_id, "prediction": prediction, "confidence": confidence},
    )
    return {"prediction": prediction, "confidence": confidence}
