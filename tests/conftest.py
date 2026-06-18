"""
Shared pytest fixtures.
Uses httpx.AsyncClient for async FastAPI testing (no live server required).
All external dependencies (Redis, real model files) are mocked/replaced.
"""

import os
import sys

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ── Environment setup (before importing app) ─────────────────────────
os.environ.setdefault("REDIS_HOST", "localhost")
os.environ.setdefault("REDIS_PORT", "6379")
os.environ.setdefault("REDIS_DB", "0")
os.environ.setdefault("MODEL_PATH", "models/sentiment_model.joblib")
os.environ.setdefault("VECTORIZER_PATH", "models/tfidf_vectorizer.joblib")
os.environ.setdefault("APP_ENV", "testing")


# ── Build a tiny in-memory model for tests ───────────────────────────
def _build_test_model():
    texts = [
        "i love this amazing product",
        "wonderful fantastic great excellent",
        "this is terrible awful horrible",
        "bad worst disappointment failure",
        "it is okay average fine mediocre",
        "neither good nor bad standard",
    ]
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"]
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X, labels)
    return model, vectorizer


_TEST_MODEL, _TEST_VECTORIZER = _build_test_model()


@pytest.fixture(autouse=True)
def patch_model_manager():
    """
    Patch ModelManager so tests never hit disk or real model files.
    Applied automatically to every test.
    """
    from app.model_loader import ModelManager

    # Reset singleton before each test
    ModelManager._instance = None
    mgr = ModelManager.get_instance()
    mgr.model = _TEST_MODEL
    mgr.vectorizer = _TEST_VECTORIZER
    mgr._loaded = True
    yield
    # Tear down: reset singleton after each test
    ModelManager._instance = None


@pytest.fixture(autouse=True)
def configure_celery_eager():
    """
    Configure Celery to run tasks eagerly (in-process, no broker needed).
    Applied automatically to every test.
    """
    from tasks.celery_app import celery_app
    celery_app.conf.update(
        task_always_eager=True,
        task_eager_propagates=False,   # Don't propagate exceptions in eager mode
        result_backend="cache",
        cache_backend="memory",
    )
    yield
    # Reset to normal after tests
    celery_app.conf.update(
        task_always_eager=False,
    )


@pytest_asyncio.fixture
async def async_client():
    """Async HTTP client pointing at the FastAPI app."""
    from app.main import app

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
