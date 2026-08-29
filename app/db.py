import sqlite3
import json
import os
from datetime import datetime, timezone
from app.config import DATABASE_PATH

os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)


def get_conn():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    conn = get_conn()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT UNIQUE NOT NULL,
            path TEXT NOT NULL,
            subject TEXT,
            category TEXT,
            attributes TEXT,
            caption TEXT,
            confidence REAL,
            flagged INTEGER DEFAULT 0,
            embedding TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_images_category ON images(category);

        CREATE TABLE IF NOT EXISTS posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            category TEXT,
            embedding TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_posts_category ON posts(category);

        CREATE TABLE IF NOT EXISTS suggestions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_id INTEGER NOT NULL REFERENCES posts(id),
            image_id INTEGER REFERENCES images(id),
            similarity REAL,
            guard_passed INTEGER NOT NULL,
            reason TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_suggestions_post ON suggestions(post_id);

        CREATE TABLE IF NOT EXISTS cost_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            call_type TEXT NOT NULL,
            provider TEXT NOT NULL,
            cost REAL NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


def now():
    return datetime.now(timezone.utc).isoformat()


def log_cost(call_type: str, provider: str, cost: float):
    conn = get_conn()
    conn.execute(
        "INSERT INTO cost_log (call_type, provider, cost, created_at) VALUES (?, ?, ?, ?)",
        (call_type, provider, cost, now()),
    )
    conn.commit()
    conn.close()


def dumps(value):
    return json.dumps(value)


def loads(value):
    return json.loads(value) if value else None
