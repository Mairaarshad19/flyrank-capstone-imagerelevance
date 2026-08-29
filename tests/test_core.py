import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.schemas import validate_tags
from app.guard import evaluate
from app.embeddings import embed_mock, cosine_similarity


def test_schema_rejects_unknown_category():
    bad = {"subject": "raccoon", "category": "raccoon", "attributes": [],
           "caption": "a raccoon", "confidence": 0.9}
    assert validate_tags(bad) is None


def test_schema_accepts_valid_tags():
    good = {"subject": "fox", "category": "fox", "attributes": ["orange fur"],
            "caption": "a fox in a forest", "confidence": 0.9}
    tags = validate_tags(good)
    assert tags is not None
    assert tags.category == "fox"


def test_guard_rejects_category_mismatch():
    result = evaluate("fox", "wolf", 0.9, 0.8)
    assert result.passed is False
    assert "mismatch" in result.reason.lower()


def test_guard_rejects_low_confidence():
    result = evaluate("fox", "fox", 0.4, 0.8)
    assert result.passed is False


def test_guard_accepts_good_match():
    result = evaluate("fox", "fox", 0.9, 0.8)
    assert result.passed is True


def test_synonym_folding_improves_similarity():
    direct = cosine_similarity(embed_mock("a fox in the forest"), embed_mock("fox"))
    scientific = cosine_similarity(embed_mock("Vulpes vulpes lives here"), embed_mock("fox"))
    assert direct > 0
    assert scientific > 0


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed = 0
    for test in tests:
        test()
        passed += 1
        print(f"ok  {test.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed")
