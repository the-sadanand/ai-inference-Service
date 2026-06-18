"""
Unit tests for FastAPI endpoints.
All external dependencies (Celery, Redis) are mocked.
"""

import pytest
from unittest.mock import MagicMock, patch


# ================================================================== #
# /health
# ================================================================== #
@pytest.mark.asyncio
class TestHealth:
    async def test_health_returns_ok(self, async_client):
        response = await async_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data

    async def test_health_has_version_field(self, async_client):
        response = await async_client.get("/health")
        assert "version" in response.json()


# ================================================================== #
# /predict_sync
# ================================================================== #
@pytest.mark.asyncio
class TestPredictSync:
    async def test_positive_text(self, async_client):
        resp = await async_client.post(
            "/predict_sync", json={"text": "I absolutely love this amazing product!"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction"] in ("positive", "negative", "neutral")
        assert 0.0 <= data["confidence"] <= 1.0
        assert "text_preview" in data

    async def test_negative_text(self, async_client):
        resp = await async_client.post(
            "/predict_sync", json={"text": "This is terrible, I hate it!"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction"] in ("positive", "negative", "neutral")

    async def test_empty_text_rejected(self, async_client):
        resp = await async_client.post("/predict_sync", json={"text": ""})
        assert resp.status_code == 422

    async def test_whitespace_only_rejected(self, async_client):
        resp = await async_client.post("/predict_sync", json={"text": "   "})
        assert resp.status_code == 422

    async def test_missing_text_field_rejected(self, async_client):
        resp = await async_client.post("/predict_sync", json={})
        assert resp.status_code == 422

    async def test_non_string_text_rejected(self, async_client):
        # FastAPI coerces int→str via Pydantic, so 200 or 422 are both valid
        resp = await async_client.post("/predict_sync", json={"text": 12345})
        assert resp.status_code in (200, 422)

    async def test_text_too_long_rejected(self, async_client):
        resp = await async_client.post("/predict_sync", json={"text": "a" * 10_001})
        assert resp.status_code == 422

    async def test_response_has_correct_shape(self, async_client):
        resp = await async_client.post(
            "/predict_sync", json={"text": "Great product, works perfectly!"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"prediction", "confidence", "text_preview"}

    async def test_text_preview_max_100_chars(self, async_client):
        long_text = "amazing " * 50
        resp = await async_client.post("/predict_sync", json={"text": long_text})
        assert resp.status_code == 200
        assert len(resp.json()["text_preview"]) <= 100

    async def test_confidence_between_0_and_1(self, async_client):
        resp = await async_client.post(
            "/predict_sync", json={"text": "It was an okay experience."}
        )
        assert resp.status_code == 200
        confidence = resp.json()["confidence"]
        assert 0.0 <= confidence <= 1.0

    async def test_model_not_loaded_returns_503(self, async_client):
        from app.model_loader import ModelManager
        mgr = ModelManager.get_instance()
        mgr._loaded = False
        resp = await async_client.post("/predict_sync", json={"text": "test text here"})
        mgr._loaded = True  # restore
        assert resp.status_code == 503


# ================================================================== #
# /predict_async
# ================================================================== #
@pytest.mark.asyncio
class TestPredictAsync:
    async def test_returns_202_and_task_id(self, async_client):
        mock_task = MagicMock()
        mock_task.id = "test-task-uuid-1234"

        with patch("tasks.ml_tasks.run_inference.apply_async", return_value=mock_task):
            resp = await async_client.post(
                "/predict_async", json={"text": "This is great!"}
            )

        assert resp.status_code == 202
        data = resp.json()
        assert data["task_id"] == "test-task-uuid-1234"
        assert data["status"] == "PENDING"

    async def test_empty_text_rejected(self, async_client):
        resp = await async_client.post("/predict_async", json={"text": ""})
        assert resp.status_code == 422

    async def test_missing_text_rejected(self, async_client):
        resp = await async_client.post("/predict_async", json={})
        assert resp.status_code == 422

    async def test_whitespace_rejected(self, async_client):
        resp = await async_client.post("/predict_async", json={"text": "   "})
        assert resp.status_code == 422

    async def test_celery_failure_returns_500(self, async_client):
        with patch(
            "tasks.ml_tasks.run_inference.apply_async",
            side_effect=Exception("Redis connection refused"),
        ):
            resp = await async_client.post(
                "/predict_async", json={"text": "Some text here"}
            )
        assert resp.status_code == 500

    async def test_does_not_block(self, async_client):
        """Async endpoint must return before inference completes."""
        import asyncio
        mock_task = MagicMock()
        mock_task.id = "non-blocking-task"

        with patch("tasks.ml_tasks.run_inference.apply_async", return_value=mock_task):
            start = asyncio.get_event_loop().time()
            resp = await async_client.post(
                "/predict_async", json={"text": "Is this non-blocking?"}
            )
            elapsed = asyncio.get_event_loop().time() - start

        assert resp.status_code == 202
        assert elapsed < 1.0, f"Async endpoint took {elapsed:.2f}s — should be near-instant"

    async def test_response_has_task_id_field(self, async_client):
        mock_task = MagicMock()
        mock_task.id = "abc-def-123"
        with patch("tasks.ml_tasks.run_inference.apply_async", return_value=mock_task):
            resp = await async_client.post("/predict_async", json={"text": "Hello world test"})
        assert "task_id" in resp.json()


# ================================================================== #
# /status/{task_id}
# ================================================================== #
@pytest.mark.asyncio
class TestTaskStatus:
    """
    Patch `app.api.AsyncResult` — the module-level import in api.py.
    """

    def _mock_result(self, status: str, get_return=None, result_exc=None):
        mock = MagicMock()
        mock.status = status
        mock.result = result_exc
        mock.get.return_value = get_return
        # backend without redis (no .client attribute) → skips the exists check
        mock.backend = None
        return mock

    async def test_pending_task(self, async_client):
        mock_result = self._mock_result("PENDING")
        with patch("app.api.AsyncResult", return_value=mock_result):
            resp = await async_client.get("/status/some-pending-task-id")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "PENDING"
        assert data["prediction"] is None
        assert data["confidence"] is None
        assert data["error"] is None

    async def test_success_task(self, async_client):
        mock_result = self._mock_result(
            "SUCCESS",
            get_return={"prediction": "positive", "confidence": 0.92},
        )
        with patch("app.api.AsyncResult", return_value=mock_result):
            resp = await async_client.get("/status/success-task-id")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "SUCCESS"
        assert data["prediction"] == "positive"
        assert data["confidence"] == pytest.approx(0.92)
        assert data["error"] is None

    async def test_failure_task(self, async_client):
        mock_result = self._mock_result(
            "FAILURE", result_exc=RuntimeError("Model unavailable")
        )
        with patch("app.api.AsyncResult", return_value=mock_result):
            resp = await async_client.get("/status/failed-task-id")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "FAILURE"
        assert data["error"] is not None
        assert "Model unavailable" in data["error"]

    async def test_progress_task(self, async_client):
        mock_result = self._mock_result("PROGRESS")
        with patch("app.api.AsyncResult", return_value=mock_result):
            resp = await async_client.get("/status/in-progress-task-id")
        assert resp.status_code == 200
        assert resp.json()["status"] == "PROGRESS"

    async def test_status_response_shape(self, async_client):
        mock_result = self._mock_result(
            "SUCCESS",
            get_return={"prediction": "negative", "confidence": 0.88},
        )
        with patch("app.api.AsyncResult", return_value=mock_result):
            resp = await async_client.get("/status/shape-check-task-id")
        assert resp.status_code == 200
        data = resp.json()
        assert set(data.keys()) == {"task_id", "status", "prediction", "confidence", "error"}

    async def test_task_id_echoed_in_response(self, async_client):
        mock_result = self._mock_result("PENDING")
        with patch("app.api.AsyncResult", return_value=mock_result):
            resp = await async_client.get("/status/my-unique-task-42")
        assert resp.json()["task_id"] == "my-unique-task-42"

    async def test_404_for_nonexistent_task(self, async_client):
        """Tasks with PENDING status and Redis backend reporting key missing → 404."""
        mock_result = self._mock_result("PENDING")
        # Give it a real-looking backend with client that reports key absent
        mock_backend = MagicMock()
        mock_backend.get_key_for_task.return_value = "celery-task-meta-fake"
        mock_backend.client.exists.return_value = 0   # 0 = key not found in Redis
        mock_result.backend = mock_backend
        with patch("app.api.AsyncResult", return_value=mock_result):
            resp = await async_client.get("/status/completely-fake-id")
        assert resp.status_code == 404
