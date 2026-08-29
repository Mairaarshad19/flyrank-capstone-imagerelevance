from fastapi import FastAPI, HTTPException
from app import db, config
from app.db import get_conn, dumps, loads, now
from app.guard import evaluate
from app.embeddings import cosine_similarity
from app.schemas import MatchCheckRequest, SuggestionAction

app = FastAPI(title="AI Image Understanding and Content Matching Engine")
db.init_db()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/images")
def list_images():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM images ORDER BY id").fetchall()
    conn.close()
    return [dict(row) for row in rows]


@app.get("/posts")
def list_posts():
    conn = get_conn()
    rows = conn.execute("SELECT id, title, category FROM posts ORDER BY id").fetchall()
    conn.close()
    return [dict(row) for row in rows]


def _best_suggestion_for_post(conn, post_row) -> dict:
    """Ranks every processed image against one post, then walks the ranking
    from the top until one candidate clears the guard. This is what keeps a
    single low-confidence tie from sinking an otherwise good match that
    was ranked right behind it."""
    post_embedding = loads(post_row["embedding"])
    images = conn.execute(
        "SELECT * FROM images WHERE embedding IS NOT NULL ORDER BY id"
    ).fetchall()

    ranked = []
    for image in images:
        similarity = cosine_similarity(post_embedding, loads(image["embedding"]))
        ranked.append((similarity, image))
    ranked.sort(key=lambda pair: pair[0], reverse=True)

    if not ranked:
        return {"suggested_image": None, "passed": False,
                "reason": "No processed images available yet", "candidates": []}

    candidates = [
        {"image_id": img["id"], "filename": img["filename"], "category": img["category"], "similarity": round(sim, 3)}
        for sim, img in ranked[:5]
    ]

    first_result, first_similarity = None, None
    for similarity, image in ranked:
        result = evaluate(post_row["category"], image["category"], image["confidence"], similarity)
        if first_result is None:
            first_result, first_similarity = result, similarity
        if result.passed:
            return {
                "suggested_image": dict(image),
                "passed": True,
                "reason": result.reason,
                "similarity": round(similarity, 3),
                "candidates": candidates,
            }

    return {
        "suggested_image": None,
        "passed": False,
        "reason": first_result.reason,
        "similarity": round(first_similarity, 3),
        "candidates": candidates,
    }


@app.get("/posts/{post_id}/suggestion")
def get_suggestion(post_id: int):
    conn = get_conn()
    post = conn.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
    if not post:
        conn.close()
        raise HTTPException(404, "post not found")

    outcome = _best_suggestion_for_post(conn, post)
    image_id = outcome["suggested_image"]["id"] if outcome["suggested_image"] else None

    cur = conn.execute(
        "INSERT INTO suggestions (post_id, image_id, similarity, guard_passed, reason, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, 'pending', ?)",
        (post_id, image_id, outcome.get("similarity"), int(outcome["passed"]), outcome["reason"], now()),
    )
    conn.commit()
    suggestion_id = cur.lastrowid
    conn.close()

    return {"suggestion_id": suggestion_id, **outcome}


@app.post("/match/check")
def check_match(payload: MatchCheckRequest):
    """Forces a specific image as the candidate for a specific post, so the
    guard can be probed directly, e.g. a wolf photo against a fox post."""
    conn = get_conn()
    post = conn.execute("SELECT * FROM posts WHERE id = ?", (payload.post_id,)).fetchone()
    image = conn.execute("SELECT * FROM images WHERE id = ?", (payload.image_id,)).fetchone()
    conn.close()
    if not post or not image:
        raise HTTPException(404, "post or image not found")

    similarity = cosine_similarity(loads(post["embedding"]), loads(image["embedding"]))
    result = evaluate(post["category"], image["category"], image["confidence"], similarity)
    return {
        "post_id": post["id"],
        "image_id": image["id"],
        "similarity": round(similarity, 3),
        "passed": result.passed,
        "reason": result.reason,
    }


@app.get("/suggestions/{suggestion_id}")
def get_suggestion_by_id(suggestion_id: int):
    conn = get_conn()
    row = conn.execute("SELECT * FROM suggestions WHERE id = ?", (suggestion_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "suggestion not found")
    return dict(row)


@app.post("/suggestions/{suggestion_id}/approve")
def approve_suggestion(suggestion_id: int, action: SuggestionAction | None = None):
    return _set_status(suggestion_id, "approved")


@app.post("/suggestions/{suggestion_id}/reject")
def reject_suggestion(suggestion_id: int, action: SuggestionAction | None = None):
    return _set_status(suggestion_id, "rejected")


def _set_status(suggestion_id: int, status: str):
    conn = get_conn()
    row = conn.execute("SELECT * FROM suggestions WHERE id = ?", (suggestion_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(404, "suggestion not found")
    conn.execute("UPDATE suggestions SET status = ? WHERE id = ?", (status, suggestion_id))
    conn.commit()
    updated = conn.execute("SELECT * FROM suggestions WHERE id = ?", (suggestion_id,)).fetchone()
    conn.close()
    return dict(updated)


@app.get("/costs")
def cost_summary():
    conn = get_conn()
    rows = conn.execute(
        "SELECT call_type, provider, COUNT(*) as calls, SUM(cost) as total_cost FROM cost_log "
        "GROUP BY call_type, provider"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]
