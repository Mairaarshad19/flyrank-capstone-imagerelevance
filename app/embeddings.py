"""
Turns text into a vector so an image caption and a post can be compared by
meaning instead of by exact words.

  - "gemini": real Gemini embeddings, free tier.
  - "mock":   a small deterministic hashing embedding used for the seeded
              demo. It folds a few scientific and alternate names back to
              their common name first, which is what lets "Vulpes vulpes"
              land close to "red fox" without ever training anything.
"""
import hashlib
import math
import requests
from app import config, db

MOCK_DIM = 64

SYNONYMS = {
    "vulpes vulpes": "fox",
    "canis lupus": "wolf",
    "canis familiaris": "dog",
    "canis lupus familiaris": "dog",
    "ursus arctos": "bear",
    "ursidae": "bear",
    "cervidae": "deer",
    "odocoileus": "deer",
    "puppy": "dog",
    "puppies": "dog",
    "pets": "dog",
    "pet": "dog",
}

STOPWORDS = {"the", "a", "an", "of", "in", "on", "and", "is", "are", "to", "with", "its"}


def _normalize_text(text: str) -> str:
    text = text.lower()
    for scientific, common in SYNONYMS.items():
        text = text.replace(scientific, common)
    return text


def _stem_candidates(word: str) -> list[str]:
    """A deliberately simple plural stripper, e.g. "foxes" -> "fox", so a
    post written in the plural still lines up with a singular caption word.
    Not a real stemmer, just enough for this small vocabulary."""
    candidates = [word]
    if word.endswith("es") and len(word) > 4:
        candidates.append(word[:-2])
    if word.endswith("s") and len(word) > 3:
        candidates.append(word[:-1])
    return candidates


def embed_mock(text: str) -> list[float]:
    text = _normalize_text(text)
    words = [w.strip(".,!?") for w in text.split() if w.strip(".,!?") not in STOPWORDS]
    vector = [0.0] * MOCK_DIM
    for word in words:
        for form in _stem_candidates(word):
            digest = hashlib.md5(form.encode("utf-8")).hexdigest()
            index = int(digest, 16) % MOCK_DIM
            vector[index] += 1.0 / len(_stem_candidates(word))
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def embed_gemini(text: str) -> list[float]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{config.GEMINI_EMBEDDING_MODEL}:embedContent?key={config.GEMINI_API_KEY}"
    )
    body = {
        "model": f"models/{config.GEMINI_EMBEDDING_MODEL}",
        "content": {"parts": [{"text": text}]},
        "taskType": "SEMANTIC_SIMILARITY",
    }
    response = requests.post(url, json=body, timeout=30)
    response.raise_for_status()
    return response.json()["embedding"]["values"]


def embed_text(text: str, provider: str | None = None) -> list[float]:
    provider = provider or config.EMBEDDING_PROVIDER
    vector = embed_mock(text) if provider == "mock" else embed_gemini(text)
    db.log_cost("embedding", provider, 0.0 if provider == "mock" else 0.00001)
    return vector


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a)) or 1.0
    norm_b = math.sqrt(sum(b * b for b in vec_b)) or 1.0
    return dot / (norm_a * norm_b)
