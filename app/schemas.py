from pydantic import BaseModel, Field, ValidationError, field_validator
from typing import List

ALLOWED_CATEGORIES = {"fox", "wolf", "dog", "bear", "deer"}


class ImageTags(BaseModel):
    """The shape every vision response must match before we trust it.

    Anything the model returns that does not fit this shape is treated as
    an invalid response, never as a partial answer.
    """
    subject: str = Field(min_length=1, max_length=80)
    category: str
    attributes: List[str] = Field(default_factory=list, max_length=10)
    caption: str = Field(min_length=1, max_length=300)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("category")
    @classmethod
    def category_must_be_known(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in ALLOWED_CATEGORIES:
            raise ValueError(f"unknown category '{value}', expected one of {sorted(ALLOWED_CATEGORIES)}")
        return value


class PostIn(BaseModel):
    title: str
    body: str
    category: str | None = None


class SuggestionAction(BaseModel):
    note: str | None = None


class MatchCheckRequest(BaseModel):
    post_id: int
    image_id: int


def validate_tags(raw: dict) -> ImageTags | None:
    """Returns a validated ImageTags object, or None if the raw dict is invalid."""
    try:
        return ImageTags.model_validate(raw)
    except ValidationError:
        return None
