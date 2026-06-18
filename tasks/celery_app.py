

from celery import Celery  # type: ignore

from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "ai_inference",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["tasks.ml_tasks"],
)

# ── Configuration ────────────────────────────────────────────────────
celery_app.conf.update(
    # Serialization
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    # Reliability
    task_acks_late=True,               # Ack only after task succeeds/fails
    task_reject_on_worker_lost=True,   # Re-queue if worker dies mid-task
    worker_prefetch_multiplier=4,      # Concurrency buffer per worker
    # Result TTL – keep results for 1 hour
    result_expires=3600,
    # Time limits (soft = SIGTERM, hard = SIGKILL)
    task_soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT,
    task_time_limit=settings.CELERY_TASK_TIME_LIMIT,
    # Timezone
    timezone="UTC",
    enable_utc=True,
    # Beat / periodic tasks (unused here but good to set)
    beat_scheduler="celery.beat:PersistentScheduler",
    # Worker
    worker_max_tasks_per_child=200,    # Recycle workers to avoid memory leaks
)
