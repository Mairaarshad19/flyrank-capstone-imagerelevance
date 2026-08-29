"""
The mismatch guard: the one part of this system whose job is to say no.

Given a post and a candidate image, it decides whether the pairing is good
enough to show a reviewer, using three signals together rather than any one
of them alone: the image's own classification confidence, whether the
detected category actually matches the post's category, and how close the
two pieces of text sit in embedding space.
"""
from dataclasses import dataclass
from app import config


@dataclass
class GuardResult:
    passed: bool
    reason: str
    similarity: float


def evaluate(post_category: str | None, image_category: str | None,
             image_confidence: float | None, similarity: float) -> GuardResult:

    if image_confidence is None:
        return GuardResult(False, "Image has no validated classification yet", similarity)

    if image_confidence < config.CONFIDENCE_THRESHOLD:
        return GuardResult(
            False,
            f"Classification confidence too low ({image_confidence:.2f} < {config.CONFIDENCE_THRESHOLD})",
            similarity,
        )

    if post_category and image_category and post_category != image_category:
        return GuardResult(
            False,
            f"Category mismatch: expected {post_category}, detected {image_category}",
            similarity,
        )

    if similarity < config.SIMILARITY_THRESHOLD:
        return GuardResult(
            False,
            f"Semantic similarity below threshold ({similarity:.2f} < {config.SIMILARITY_THRESHOLD})",
            similarity,
        )

    return GuardResult(True, "Category and meaning both line up with the post", similarity)
