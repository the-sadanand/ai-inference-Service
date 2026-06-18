# Architecture & Design Rationale

## Overview

This service follows a **microservice decomposition** pattern, separating HTTP handling, background task processing, and state storage into three independent, horizontally scalable units.

---

## Design Decisions

### 1. FastAPI over Flask / Django

**Chose:** FastAPI  
**Why:** Native async/await support, automatic OpenAPI docs, Pydantic v2 validation (faster than v1), type-safe from request to response, and ASGI compatibility for high-concurrency scenarios.  
**Trade-off:** Slightly steeper learning curve than Flask; not opinionated about ORMs (fine here — we don't need one).

---

### 2. Celery + Redis over asyncio background tasks

**Chose:** Celery with Redis broker  
**Why:**
- `asyncio` background tasks live in the same process — a crash kills both the API and the task.
- Celery tasks survive API restarts (jobs persist in Redis until claimed).
- Built-in retry logic, task routing, rate limiting, and monitoring (Flower).
- Horizontally scalable: add more workers without touching the API.

**Trade-off:** Operational overhead (need to manage Redis + worker processes). For very low task volumes, `BackgroundTasks` in FastAPI would suffice.

---

### 3. Redis as both Broker and Backend

**Chose:** Redis for both roles  
**Why:** Simplifies infrastructure (single dependency), Redis is extremely fast for small payloads, and task results have natural TTL semantics (`result_expires=3600`).  
**Trade-off:** Redis is in-memory; very high task volumes with large results could exhaust memory. For production at scale, use RabbitMQ as broker + PostgreSQL/S3 as result backend.

---

### 4. Model loaded once at worker startup (not per task)

**Pattern:** `@signals.worker_process_init.connect`  
**Why:** joblib deserialization of a sklearn model takes ~50–200ms. Loading it on every task call would add that latency to every prediction and cause unnecessary disk I/O.  
**Result:** The model is loaded once per worker *process* (not per worker *call*) — subsequent tasks hit in-memory objects.

---

### 5. Pydantic v2 for validation

**Why:** 5–50× faster than Pydantic v1 for validation, stricter by default, and `model_config` replaces the older `class Config` pattern. The `field_validator` for whitespace-only text catches a common real-world edge case that `min_length=1` misses.

---

### 6. Multi-stage Docker builds

**Pattern:** `builder` stage (gcc, pip install) → `runtime` stage (venv copy only)  
**Why:** Eliminates C compilers, pip caches, and intermediate build artifacts from the final image.  
**Result:** ~60–70% smaller runtime images vs single-stage builds.

---

### 7. Non-root container users

**Why:** Running as root inside Docker is a security risk — if the container is compromised, the attacker gets root on the host (in some configurations). All containers run as `uid=1001`.

---

### 8. Separation of Concerns

```
app/config.py       ← All env-var config (single source of truth)
app/logger.py       ← Logging setup (imported by both API and tasks)
app/model_loader.py ← ML model: loading, preprocessing, inference
app/api.py          ← HTTP route handlers (thin — delegate to model/tasks)
tasks/celery_app.py ← Celery config (no business logic)
tasks/ml_tasks.py   ← Task definitions (calls model_loader, nothing else)
```

Neither `api.py` nor `ml_tasks.py` contain model loading logic — that lives exclusively in `model_loader.py`. This makes each layer independently testable.

---

## Scalability Path

| Scale challenge | Solution |
|----------------|----------|
| More API traffic | Add uvicorn workers (`--workers N`) or run multiple API containers behind a load balancer |
| Slower/heavier models | Increase `--concurrency` on Celery workers; use GPU-enabled workers |
| Result storage at scale | Switch Celery backend to PostgreSQL or S3 |
| High-reliability messaging | Replace Redis broker with RabbitMQ |
| Model versioning | Load model path from env var; swap models via `MODEL_PATH` without code changes |

---

## Known Limitations (and how to address them)

1. **Tiny training corpus** — Real deployments should use IMDB, SST-2, or a domain-specific dataset. The `train_model.py` script is a self-contained starting point.
2. **No authentication** — Add OAuth2 / API key middleware in `app/main.py` before exposing publicly.
3. **Single Redis** — Add Redis Sentinel or Cluster for HA.
4. **No request deduplication** — Identical texts will create separate tasks. Add a SHA-256 cache layer in `predict_async` to deduplicate.
