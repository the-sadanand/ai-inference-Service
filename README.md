# 🤖 Asynchronous AI Inference Service

A production-ready microservice for text sentiment classification, built with **FastAPI**, **Celery**, **Redis**, and **Docker**. Supports both synchronous (instant) and asynchronous (background) inference modes.

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Client / curl                           │
└───────────────────────────┬─────────────────────────────────────┘
                            │ HTTP
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                     FastAPI Service (:8000)                      │
│                                                                 │
│  POST /predict_sync  ──► ModelManager.predict()  ──► Response   │
│                                                                 │
│  POST /predict_async ──► run_inference.apply_async() ──► 202    │
│                                   │                             │
│  GET  /status/{id}  ◄─────────────┤ (poll result from Redis)   │
│  GET  /health                     │                             │
└───────────────────────────────────┼─────────────────────────────┘
                                    │ Task message (JSON)
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Redis (:6379)                                 │
│                                                                 │
│   Celery Broker  (task queue)                                   │
│   Celery Backend (result store, TTL=1h)                         │
└──────────────┬──────────────────────────────────────────────────┘
               │ Dequeue task
               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Celery Worker                                 │
│                                                                 │
│   worker_process_init ──► ModelManager.load()  (once per proc)  │
│   run_inference(text) ──► preprocess ──► TF-IDF ──► LR model   │
│                      └──► Store result in Redis                 │
└─────────────────────────────────────────────────────────────────┘
```

### Component Roles

| Component | Role |
|-----------|------|
| **FastAPI** | HTTP API layer. Validates requests, serves sync predictions, enqueues async tasks, polls Redis for results. |
| **Celery Worker** | Background task executor. Loads the ML model once at startup; processes inference tasks concurrently (4 processes by default). |
| **Redis** | Dual-purpose: acts as Celery's **message broker** (task queue) and **result backend** (stores task state + results with TTL). |
| **Docker / Compose** | Containerises all three services. Ensures reproducible, isolated, and portable deployment. |

---

## 🗂️ Project Structure

```
my_ai_service/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app factory, lifespan hooks, middleware
│   ├── api.py           # Route definitions (/predict_sync, /predict_async, /status, /health)
│   ├── models.py        # Pydantic v2 request/response schemas
│   ├── model_loader.py  # ModelManager singleton + text preprocessing
│   ├── config.py        # Settings (pydantic-settings, env-var driven)
│   └── logger.py        # Structured JSON logging
├── tasks/
│   ├── __init__.py
│   ├── celery_app.py    # Celery application instance + configuration
│   └── ml_tasks.py      # run_inference Celery task
├── models/
│   ├── sentiment_model.joblib    # Trained LogisticRegression (generated)
│   └── tfidf_vectorizer.joblib  # Fitted TfidfVectorizer (generated)
├── tests/
│   ├── __init__.py
│   ├── conftest.py      # Shared pytest fixtures (in-memory model, async client)
│   ├── test_api.py      # FastAPI endpoint tests
│   └── test_tasks.py    # Celery task + preprocessing tests
├── Dockerfile.api        # Multi-stage image for FastAPI
├── Dockerfile.worker     # Multi-stage image for Celery worker
├── docker-compose.yml    # Orchestrates Redis + API + Worker
├── train_model.py        # Trains & serialises the sklearn model
├── requirements.txt      # Pinned Python dependencies
├── pytest.ini            # pytest configuration
├── .env.example          # Environment variable template
└── README.md
```

---

## ⚡ Quick Start

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine + Compose v2)
- Python 3.12+ (only needed for local non-Docker runs)

---

### Option A — Docker Compose (Recommended)

```bash
# 1. Clone the repository
git clone <your-repo-url> my_ai_service
cd my_ai_service

# 2. Copy env template
cp .env.example .env

# 3. Train the model (runs locally, outputs to models/)
pip install scikit-learn joblib nltk numpy
python train_model.py

# 4. Build and start all services
docker compose up --build

# Services will be available at:
#   API:    http://localhost:8000
#   Docs:   http://localhost:8000/docs
#   Flower: docker compose --profile monitoring up  →  http://localhost:5555
```

> **First run:** Docker builds multi-stage images (~5 min). Subsequent starts are near-instant.

---

### Option B — Local Development (No Docker)

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model
python train_model.py

# 4. Start Redis (Docker is the easiest way even locally)
docker run -d -p 6379:6379 redis:7.4-alpine

# 5. Copy and edit the env file
cp .env.example .env
# Edit .env: set REDIS_HOST=localhost

# 6. Load the env and start the FastAPI server
export $(cat .env | xargs)
uvicorn app.main:app --reload --port 8000

# 7. In a separate terminal, start the Celery worker
export $(cat .env | xargs)
celery --app=tasks.celery_app:celery_app worker --loglevel=info --concurrency=4
```

---

## 🔌 API Reference

### POST `/predict_sync` — Synchronous Prediction

Returns the prediction immediately in the HTTP response.

**Request**
```bash
curl -X POST http://localhost:8000/predict_sync \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely loved this movie, it was fantastic!"}'
```

**Response `200 OK`**
```json
{
  "prediction": "positive",
  "confidence": 0.9421,
  "text_preview": "I absolutely loved this movie, it was fantastic!"
}
```

---

### POST `/predict_async` — Asynchronous Prediction

Returns a `task_id` immediately; inference runs in the background.

**Request**
```bash
curl -X POST http://localhost:8000/predict_async \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is mediocre at best."}'
```

**Response `202 Accepted`**
```json
{
  "task_id": "d3b07384-d113-4f4b-b6f0-17a19f9f4e2b",
  "status": "PENDING"
}
```

---

### GET `/status/{task_id}` — Poll Task Status

**Request**
```bash
curl http://localhost:8000/status/d3b07384-d113-4f4b-b6f0-17a19f9f4e2b
```

**Response — PENDING**
```json
{
  "task_id": "d3b07384-d113-4f4b-b6f0-17a19f9f4e2b",
  "status": "PENDING",
  "prediction": null,
  "confidence": null,
  "error": null
}
```

**Response — SUCCESS**
```json
{
  "task_id": "d3b07384-d113-4f4b-b6f0-17a19f9f4e2b",
  "status": "SUCCESS",
  "prediction": "neutral",
  "confidence": 0.7813,
  "error": null
}
```

**Response — FAILURE**
```json
{
  "task_id": "d3b07384-d113-4f4b-b6f0-17a19f9f4e2b",
  "status": "FAILURE",
  "prediction": null,
  "confidence": null,
  "error": "Model file not found: models/sentiment_model.joblib"
}
```

---

### GET `/health` — Liveness Probe

```bash
curl http://localhost:8000/health
```
```json
{"status": "ok", "version": "1.0.0"}
```

---

## 🧪 Running Tests

### Inside Docker (recommended for CI)

```bash
# Run the full test suite inside the running API container
docker compose exec api pytest tests/ -v

# Or spin up a one-off test container (no live services needed)
docker compose run --rm api pytest tests/ -v --tb=short
```

### Locally

```bash
# Activate venv first
source .venv/bin/activate

# Run all tests
pytest tests/ -v

# Run only API tests
pytest tests/test_api.py -v

# Run only task tests
pytest tests/test_tasks.py -v

# Run with coverage report
pip install pytest-cov
pytest tests/ --cov=app --cov=tasks --cov-report=term-missing
```

---

## 🤖 ML Model Details

### Algorithm
- **Vectorizer:** `TfidfVectorizer` (unigrams + bigrams, 5 000 features, sublinear TF scaling)
- **Classifier:** `LogisticRegression` (L2 regularisation, C=1.0, balanced class weights, lbfgs solver)
- **Classes:** `positive` | `negative` | `neutral`

### Preprocessing Pipeline
Text goes through these steps before vectorisation:

1. **Lowercase** — `"Great!"` → `"great!"`
2. **Punctuation removal** — `"great!"` → `"great"`
3. **Whitespace normalisation** — collapse multiple spaces
4. **Stop word removal** — `"the great product"` → `"great product"`

### Regenerating Model Artifacts

```bash
python train_model.py
```

Output:
```
=== Classification Report ===
              precision    recall  f1-score   support
    negative       0.XX      0.XX      0.XX         4
     neutral       0.XX      0.XX      0.XX         4
    positive       0.XX      0.XX      0.XX         4

=== Smoke Test ===
  ✅  'Absolutely amazing product! Loved it.'   →  positive (0.94%)
  ✅  'Terrible, broken, waste of money.'       →  negative (0.91%)
  ✅  'It was okay, nothing special.'           →  neutral  (0.76%)
```

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `REDIS_HOST` | `redis` | Redis hostname (`localhost` for local dev) |
| `REDIS_PORT` | `6379` | Redis port |
| `REDIS_DB` | `0` | Redis DB index |
| `MODEL_PATH` | `models/sentiment_model.joblib` | Path to the serialised classifier |
| `VECTORIZER_PATH` | `models/tfidf_vectorizer.joblib` | Path to the fitted vectorizer |
| `APP_ENV` | `production` | `development` \| `production` \| `testing` |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `CELERY_TASK_SOFT_TIME_LIMIT` | `60` | Seconds before SIGTERM sent to task |
| `CELERY_TASK_TIME_LIMIT` | `120` | Seconds before SIGKILL sent to task |

---

## 📊 Performance

- **`/predict_sync` p90 latency:** < 50 ms on a modern laptop (target: < 300 ms)
- **Model load time:** ~200 ms (once at startup; zero cost per request)
- **Celery worker concurrency:** 4 processes (configurable via `--concurrency`)
- **Redis result TTL:** 1 hour (configurable via `result_expires`)

### Local Performance Test

```bash
# Install k6 (https://k6.io) or use wrk
# Using curl in a loop as a quick check:
for i in $(seq 1 20); do
  time curl -s -X POST http://localhost:8000/predict_sync \
    -H "Content-Type: application/json" \
    -d '{"text":"This is a great product!"}' > /dev/null
done
```

---

## 🔒 Security Considerations

- Services run as **non-root** users inside containers (`uid=1001`)
- **Input validation** enforced by Pydantic v2 (max 10 000 chars, non-empty, string type)
- No secrets hardcoded — all config via environment variables
- **CORS** restricted to empty origin list in production mode
- Redis exposed on `localhost` only (not 0.0.0.0) in production
- Multi-stage Docker builds eliminate build-time tools from runtime images

---

## 🛑 Graceful Shutdown

```bash
# Docker Compose sends SIGTERM → uvicorn/celery drain in-flight requests
docker compose down

# Data persists in the named volume 'ai_inference_redis_data'
# Restart restores all pending/completed task results
docker compose up
```

---

## 🔍 Monitoring & Logs

```bash
# Live logs from all services
docker compose logs -f

# API logs only
docker compose logs -f api

# Worker logs only
docker compose logs -f worker

# Start Flower UI (Celery task monitor)
docker compose --profile monitoring up
# → http://localhost:5555
```

Logs are structured JSON:
```json
{
  "asctime": "2025-01-15T10:23:41",
  "name": "app.api",
  "levelname": "INFO",
  "message": "predict_sync completed",
  "request_id": "abc-123",
  "prediction": "positive",
  "confidence": 0.94
}
```

---

## 🐛 Troubleshooting

| Issue | Fix |
|-------|-----|
| `model file not found` | Run `python train_model.py` to generate model artifacts |
| `Redis connection refused` | Ensure Redis is running; check `REDIS_HOST` env var |
| `422 Unprocessable Entity` | Text field is empty, whitespace-only, or > 10 000 chars |
| `503 Service Unavailable` | Model failed to load at startup — check API logs |
| Worker not processing tasks | Verify worker connects to same Redis URL as the API |
| Docker build fails | Ensure Docker Desktop is running and you have internet access for pip |
