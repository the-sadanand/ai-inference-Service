

from pydantic import BaseModel, Field, field_validator

class TextPayload(BaseModel):
    
    text: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="The text to classify (1–10 000 characters).",
        examples=["I absolutely loved this movie, it was fantastic!"],
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_whitespace(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("text must not be blank or whitespace only")
        return stripped


class PredictionResponse(BaseModel):
    """Synchronous prediction result."""

    prediction: str = Field(..., description="Predicted sentiment class.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence score.")
    text_preview: str = Field(..., description="First 100 chars of the input text.")


class AsyncTaskResponse(BaseModel):
    """Immediate response from the async endpoint."""

    task_id: str = Field(..., description="Celery task ID to poll for results.")
    status: str = Field(default="PENDING", description="Initial task status.")


class TaskStatusResponse(BaseModel):
    """Response from the /status/{task_id} polling endpoint."""

    task_id: str
    status: str = Field(
        ...,
        description="One of PENDING | PROGRESS | SUCCESS | FAILURE | REVOKED",
    )
    prediction: str | None = Field(None, description="Populated when status == SUCCESS.")
    confidence: float | None = Field(None, description="Populated when status == SUCCESS.")
    error: str | None = Field(None, description="Populated when status == FAILURE.")


class HealthResponse(BaseModel):
    status: str
    version: str
