

from __future__ import annotations

import re
import string
from typing import Any

import joblib
import nltk  # type: ignore
import numpy as np

from app.config import get_settings
from app.logger import get_logger

logger = get_logger(__name__)

# Download stopwords once (will be a no-op on subsequent calls)
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

from nltk.corpus import stopwords  # noqa: E402 – after download

_STOP_WORDS: frozenset[str] = frozenset(stopwords.words("english"))


def preprocess(text: str) -> str:
    """
    Basic text preprocessing pipeline:
      1. Lowercase
      2. Remove punctuation
      3. Remove extra whitespace
      4. Remove English stop words
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in _STOP_WORDS]
    return " ".join(tokens)


class ModelManager:
    """Thread-safe singleton that holds the loaded model artifacts."""

    _instance: ModelManager | None = None

    def __init__(self) -> None:
        self.model: Any = None
        self.vectorizer: Any = None
        self._loaded: bool = False

    
    # Singleton access
    
    @classmethod
    def get_instance(cls) -> "ModelManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    
    # Lifecycle
    
    def load(self) -> None:
        """Load model & vectorizer from disk. Call once at startup."""
        if self._loaded:
            return

        settings = get_settings()
        logger.info(
            "Loading model artifacts",
            extra={"model_path": settings.MODEL_PATH, "vectorizer_path": settings.VECTORIZER_PATH},
        )
        try:
            self.vectorizer = joblib.load(settings.VECTORIZER_PATH)
            self.model = joblib.load(settings.MODEL_PATH)
            self._loaded = True
            logger.info("Model artifacts loaded successfully")
        except FileNotFoundError as exc:
            logger.error("Model file not found", extra={"error": str(exc)})
            raise
        except Exception as exc:
            logger.error("Failed to load model", extra={"error": str(exc)})
            raise

    
    # Inference
    
    def predict(self, text: str) -> tuple[str, float]:
        """
        Run inference on raw text.
        Returns (predicted_label, confidence_score).
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call ModelManager.load() first.")

        cleaned = preprocess(text)
        vectorized = self.vectorizer.transform([cleaned])
        prediction: str = self.model.predict(vectorized)[0]
        probabilities: np.ndarray = self.model.predict_proba(vectorized)[0]
        confidence: float = float(np.max(probabilities))
        return prediction, confidence
