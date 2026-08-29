"""
Phase 4 evaluation.

Runs the same ranking and guard logic the API uses against every post in
the labeled eval set, and reports top-1 precision: the share of posts
whose top accepted suggestion was the one image marked correct.

A post whose guard rejects everything counts as a miss, on purpose. A
safe "no confident match" is still not the labeled answer, and that
tradeoff is exactly what the threshold in .env controls.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app import config
from app.db import get_conn, loads
from app.guard import evaluate
from app.embeddings import cosine_similarity


def main():
    with open(config.EVAL_PATH) as f:
        eval_set = json.load(f)
    with open(config.POSTS_PATH) as f:
        posts = json.load(f)

    conn = get_conn()
    images = conn.execute("SELECT * FROM images WHERE embedding IS NOT NULL").fetchall()

    correct = 0
    for entry in eval_set:
        post_meta = posts[entry["post_index"]]
        post_row = conn.execute(
            "SELECT * FROM posts WHERE title = ?", (post_meta["title"],)
        ).fetchone()
        if not post_row:
            print(f"[eval] no processed post found for '{post_meta['title']}', skipping")
            continue

        post_embedding = loads(post_row["embedding"])
        ranked = sorted(
            images,
            key=lambda img: cosine_similarity(post_embedding, loads(img["embedding"])),
            reverse=True,
        )
        if not ranked:
            continue

        # Walk the ranking until one candidate clears the guard, the same
        # way the API does, instead of giving up after only the top pick.
        predicted = None
        for image in ranked:
            similarity = cosine_similarity(post_embedding, loads(image["embedding"]))
            result = evaluate(post_row["category"], image["category"], image["confidence"], similarity)
            if result.passed:
                predicted = image["filename"]
                break

        is_correct = predicted == entry["correct_image_filename"]
        correct += int(is_correct)

        status = "correct" if is_correct else ("rejected" if predicted is None else "wrong image")
        print(f"[eval] '{post_meta['title']}' -> predicted={predicted} expected={entry['correct_image_filename']} [{status}]")

    conn.close()
    total = len(eval_set)
    precision = correct / total if total else 0.0
    print(f"\nTop-1 precision: {correct}/{total} = {precision:.2f}")


if __name__ == "__main__":
    main()
