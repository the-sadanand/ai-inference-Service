"""
Unit tests for Celery ML inference tasks.
Tests run in CELERY_TASK_ALWAYS_EAGER mode (in-process, no broker needed).
"""

import os
import sys
import pytest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ================================================================== #
# Preprocessing
# ================================================================== #
class TestPreprocessing:
    def test_lowercase(self):
        from app.model_loader import preprocess
        result = preprocess("HELLO WORLD")
        assert result == result.lower()

    def test_removes_punctuation(self):
        from app.model_loader import preprocess
        result = preprocess("Hello, world! How are you?")
        for char in "!,?.":
            assert char not in result

    def test_removes_stopwords(self):
        from app.model_loader import preprocess
        result = preprocess("the quick brown fox")
        assert "the" not in result.split()

    def test_empty_string(self):
        from app.model_loader import preprocess
        result = preprocess("")
        assert result == ""

    def test_handles_extra_whitespace(self):
        from app.model_loader import preprocess
        result = preprocess("  hello   world  ")
        assert "  " not in result

    def test_punctuation_only_becomes_empty(self):
        from app.model_loader import preprocess
        result = preprocess("!!! ??? ...")
        assert result.strip() == ""


# ================================================================== #
# ModelManager
# ================================================================== #
class TestModelManager:
    def test_singleton(self):
        from app.model_loader import ModelManager
        a = ModelManager.get_instance()
        b = ModelManager.get_instance()
        assert a is b

    def test_predict_returns_tuple(self):
        from app.model_loader import ModelManager
        mgr = ModelManager.get_instance()
        prediction, confidence = mgr.predict("This is a great product!")
        assert isinstance(prediction, str)
        assert prediction in ("positive", "negative", "neutral")
        assert 0.0 <= confidence <= 1.0

    def test_predict_raises_when_not_loaded(self):
        from app.model_loader import ModelManager
        mgr = ModelManager.get_instance()
        mgr._loaded = False
        with pytest.raises(RuntimeError, match="not loaded"):
            mgr.predict("some text")
        # Restore
        mgr._loaded = True

    def test_predict_positive_text(self):
        from app.model_loader import ModelManager
        mgr = ModelManager.get_instance()
        prediction, confidence = mgr.predict("I love this wonderful amazing product!")
        assert isinstance(prediction, str)
        assert 0.0 <= confidence <= 1.0

    def test_predict_negative_text(self):
        from app.model_loader import ModelManager
        mgr = ModelManager.get_instance()
        prediction, confidence = mgr.predict("Terrible, awful, I hate this!")
        assert isinstance(prediction, str)
        assert 0.0 <= confidence <= 1.0

    def test_confidence_between_0_and_1(self):
        from app.model_loader import ModelManager
        mgr = ModelManager.get_instance()
        _, confidence = mgr.predict("Average neutral product")
        assert 0.0 <= confidence <= 1.0


# ================================================================== #
# run_inference Celery task (eager mode — no Redis required)
# ================================================================== #
class TestRunInferenceTask:
    def test_task_returns_dict(self):
        from tasks.ml_tasks import run_inference
        result = run_inference.apply(args=["I love this fantastic product!"]).get()
        assert isinstance(result, dict)
        assert "prediction" in result
        assert "confidence" in result

    def test_task_prediction_valid_class(self):
        from tasks.ml_tasks import run_inference
        result = run_inference.apply(args=["I love this fantastic product!"]).get()
        assert result["prediction"] in ("positive", "negative", "neutral")

    def test_task_confidence_in_range(self):
        from tasks.ml_tasks import run_inference
        result = run_inference.apply(args=["Wonderful experience!"]).get()
        assert 0.0 <= result["confidence"] <= 1.0

    def test_task_handles_stopwords_only(self):
        """Text that becomes empty/short after preprocessing should not crash."""
        from tasks.ml_tasks import run_inference
        result = run_inference.apply(args=["the a an is are"]).get()
        assert "prediction" in result

    def test_task_result_structure(self):
        """Result dict must have exactly the expected keys."""
        from tasks.ml_tasks import run_inference
        result = run_inference.apply(args=["neutral average okay product"]).get()
        assert set(result.keys()) == {"prediction", "confidence"}

    def test_task_confidence_is_float(self):
        from tasks.ml_tasks import run_inference
        result = run_inference.apply(args=["Wonderful experience!"]).get()
        assert isinstance(result["confidence"], float)

    def test_task_failure_on_model_not_loaded(self):
        """If model is not loaded and files are missing, task should raise."""
        from tasks.ml_tasks import run_inference
        from app.model_loader import ModelManager

        mgr = ModelManager.get_instance()
        saved_model = mgr.model
        saved_vec = mgr.vectorizer
        mgr._loaded = False
        mgr.model = None
        mgr.vectorizer = None

        # Patch load to raise FileNotFoundError (simulating missing files)
        with patch.object(ModelManager, "load", side_effect=FileNotFoundError("model missing")):
            with pytest.raises(FileNotFoundError):
                run_inference.apply(args=["test text"]).get()

        # Restore
        from tests.conftest import _TEST_MODEL, _TEST_VECTORIZER
        mgr.model = _TEST_MODEL
        mgr.vectorizer = _TEST_VECTORIZER
        mgr._loaded = True

    def test_task_long_text(self):
        """Task should handle long text without crashing."""
        from tasks.ml_tasks import run_inference
        long_text = "This is an absolutely wonderful and amazing product. " * 100
        result = run_inference.apply(args=[long_text]).get()
        assert "prediction" in result
        assert "confidence" in result
