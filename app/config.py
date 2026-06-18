

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Redis
    REDIS_HOST: str = "redis"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0

    # Model paths
    MODEL_PATH: str = "models/sentiment_model.joblib"
    VECTORIZER_PATH: str = "models/tfidf_vectorizer.joblib"

    # App
    APP_ENV: str = "production"
    LOG_LEVEL: str = "INFO"
    API_TITLE: str = "AI Inference Service"
    API_VERSION: str = "1.0.0"

    # Celery
    CELERY_TASK_SOFT_TIME_LIMIT: int = 60   # seconds
    CELERY_TASK_TIME_LIMIT: int = 120

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @property
    def redis_url(self) -> str:
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
