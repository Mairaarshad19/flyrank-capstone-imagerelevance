"""
Phase 2 and 3 batch job.

This is the slow, bulk work: every image gets sent through the vision
model and validated, and every image caption and post body gets embedded.
It runs as a standalone script rather than inside a request, with retries
already built into vision.classify_image, and every call's cost logged.

Run it again any time; already-processed images and posts are skipped.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app import config, db
from app.db import get_conn, dumps, now
from app.vision import classify_image
from app.embeddings import embed_text


def process_images():
    conn = get_conn()
    existing = {row["filename"] for row in conn.execute("SELECT filename FROM images").fetchall()}
    filenames = sorted(os.listdir(config.IMAGES_DIR))

    processed, flagged_count = 0, 0
    for filename in filenames:
        if filename in existing:
            continue
        path = os.path.join(config.IMAGES_DIR, filename)
        tags, flagged = classify_image(path)

        if tags is None:
            print(f"[process] {filename}: could not get a valid classification, skipping")
            continue

        embedding = embed_text(tags.caption)
        conn.execute(
            "INSERT INTO images (filename, path, subject, category, attributes, caption, "
            "confidence, flagged, embedding, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (filename, path, tags.subject, tags.category, dumps(tags.attributes),
             tags.caption, tags.confidence, int(flagged), dumps(embedding), now()),
        )
        conn.commit()
        processed += 1
        if flagged:
            flagged_count += 1
        tag = "FLAGGED" if flagged else "ok"
        print(f"[process] {filename}: category={tags.category} confidence={tags.confidence:.2f} [{tag}]")

    conn.close()
    print(f"Processed {processed} new images, {flagged_count} flagged for low confidence")


def process_posts():
    with open(config.POSTS_PATH) as f:
        posts = json.load(f)

    conn = get_conn()
    existing_titles = {row["title"] for row in conn.execute("SELECT title FROM posts").fetchall()}

    inserted = 0
    for post in posts:
        if post["title"] in existing_titles:
            continue
        embedding = embed_text(post["title"] + ". " + post["body"])
        conn.execute(
            "INSERT INTO posts (title, body, category, embedding, created_at) VALUES (?, ?, ?, ?, ?)",
            (post["title"], post["body"], post["category"], dumps(embedding), now()),
        )
        conn.commit()
        inserted += 1
    conn.close()
    print(f"Embedded {inserted} new posts")


if __name__ == "__main__":
    db.init_db()
    process_images()
    process_posts()
