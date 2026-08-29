"""
Turns an image into validated, structured tags.

Two providers share one contract (schemas.ImageTags):
  - "gemini": calls the real Gemini Flash vision model, free tier, no card.
  - "mock":   a small offline color classifier used for the seeded demo,
              so the whole pipeline can be run and graded with no key and
              no internet. Swap VISION_PROVIDER to "gemini" for the real path.

Whichever provider is used, the raw response is never trusted directly.
It is parsed, validated against the schema, and retried on failure.
"""
import base64
import json
import time
import requests
from PIL import Image
from app import config, db
from app.schemas import validate_tags, ImageTags

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
)

PROMPT = (
    "Look at this image and respond with ONLY a JSON object, no prose, no markdown fences, "
    "matching this shape: "
    '{"subject": string, "category": one of fox|wolf|dog|bear|deer, '
    '"attributes": array of up to 5 short strings, "caption": one sentence, '
    '"confidence": number between 0 and 1 for how sure you are of the category}.'
)

# Rough reference points for the mock classifier, one per category.
CATEGORY_COLOR_PROFILE = {
    "fox":  (222, 122, 45),
    "wolf": (120, 122, 128),
    "dog":  (150, 105, 70),
    "bear": (74, 52, 38),
    "deer": (188, 158, 110),
}

CATEGORY_ATTRS = {
    "fox":  ["orange fur", "pointed ears", "forest"],
    "wolf": ["gray fur", "pack animal", "forest"],
    "dog":  ["domestic", "friendly", "companion"],
    "bear": ["large", "wild", "forest"],
    "deer": ["antlers", "grazing", "forest"],
}


def _average_color(path: str):
    img = Image.open(path).convert("RGB")
    # Sample from the middle of the frame, where the drawn subject sits,
    # so the light background does not wash out the reading.
    width, height = img.size
    box = (int(width * 0.35), int(height * 0.4), int(width * 0.65), int(height * 0.75))
    img = img.crop(box).resize((20, 20))
    pixels = list(img.getdata())
    r = sum(p[0] for p in pixels) / len(pixels)
    g = sum(p[1] for p in pixels) / len(pixels)
    b = sum(p[2] for p in pixels) / len(pixels)
    return (r, g, b)


def _distance(c1, c2):
    return sum((a - b) ** 2 for a, b in zip(c1, c2)) ** 0.5


def classify_mock(path: str) -> dict:
    color = _average_color(path)
    ranked = sorted(
        CATEGORY_COLOR_PROFILE.items(), key=lambda kv: _distance(color, kv[1])
    )
    best_category, best_color = ranked[0]
    second_distance = _distance(color, ranked[1][1])
    best_distance = _distance(color, best_color)
    # Confidence: how much closer the best match is than the runner up.
    spread = second_distance - best_distance
    confidence = max(0.0, min(1.0, 0.5 + spread / 120))
    return {
        "subject": best_category,
        "category": best_category,
        "attributes": CATEGORY_ATTRS[best_category],
        "caption": f"An image whose dominant color best matches a {best_category}",
        "confidence": round(confidence, 2),
    }


def classify_gemini(path: str) -> dict:
    with open(path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")
    mime = "image/png" if path.lower().endswith("png") else "image/jpeg"
    url = GEMINI_URL.format(model=config.GEMINI_VISION_MODEL, key=config.GEMINI_API_KEY)
    body = {
        "contents": [
            {
                "parts": [
                    {"text": PROMPT},
                    {"inline_data": {"mime_type": mime, "data": image_b64}},
                ]
            }
        ]
    }
    response = requests.post(url, json=body, timeout=30)
    response.raise_for_status()
    data = response.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    text = text.strip().strip("`")
    if text.startswith("json"):
        text = text[4:]
    return json.loads(text)


def classify_image(path: str, provider: str | None = None, max_retries: int = 3) -> tuple[ImageTags | None, bool]:
    """Returns (validated_tags_or_none, flagged).

    flagged is True when the response was invalid after all retries, or the
    confidence came back below the configured threshold.
    """
    provider = provider or config.VISION_PROVIDER
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            raw = classify_mock(path) if provider == "mock" else classify_gemini(path)
            db.log_cost("vision", provider, 0.0 if provider == "mock" else 0.00025)
            tags = validate_tags(raw)
            if tags is None:
                last_error = f"schema validation failed on attempt {attempt}: {raw}"
                time.sleep(0.2 * attempt)
                continue
            flagged = tags.confidence < config.CONFIDENCE_THRESHOLD
            return tags, flagged
        except Exception as exc:  # network error, bad json, timeout, etc.
            last_error = str(exc)
            time.sleep(0.2 * attempt)
    print(f"[vision] giving up on {path} after {max_retries} attempts: {last_error}")
    return None, True
