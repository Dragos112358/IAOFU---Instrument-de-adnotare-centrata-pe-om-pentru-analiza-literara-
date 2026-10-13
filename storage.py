"""Persistent favorites and review feedback for the Streamlit app."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATABASE = Path(os.getenv("LITERARYLENS_DB", ROOT / "data" / "literarylens.sqlite3"))


def _connect() -> sqlite3.Connection:
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_store() -> None:
    with _connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS streamlit_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_id TEXT NOT NULL,
            annotation_index INTEGER NOT NULL,
            action TEXT NOT NULL,
            label TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS favorites (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            author TEXT NOT NULL,
            themes TEXT NOT NULL,
            metaphors TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")


def record_feedback(analysis_id: str, index: int, action: str, label: str, reason: str = "") -> None:
    with _connect() as db:
        db.execute(
            "INSERT INTO streamlit_feedback (analysis_id, annotation_index, action, label, reason, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (analysis_id, index, action, label, reason, datetime.now(timezone.utc).isoformat()),
        )


def add_favorite(title: str, author: str, themes: list[str], metaphors: list[str]) -> str:
    favorite_id = str(uuid.uuid4())
    with _connect() as db:
        db.execute(
            "INSERT INTO favorites (id, title, author, themes, metaphors, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (favorite_id, title.strip(), author.strip(), json.dumps(themes), json.dumps(metaphors), datetime.now(timezone.utc).isoformat()),
        )
    return favorite_id


def update_favorite(favorite_id: str, title: str, author: str, themes: list[str], metaphors: list[str]) -> None:
    with _connect() as db:
        db.execute(
            "UPDATE favorites SET title = ?, author = ?, themes = ?, metaphors = ? WHERE id = ?",
            (title.strip(), author.strip(), json.dumps(themes), json.dumps(metaphors), favorite_id),
        )


def get_favorites() -> list[dict]:
    with _connect() as db:
        rows = db.execute("SELECT * FROM favorites ORDER BY created_at DESC").fetchall()
    return [
        {**dict(row), "themes": json.loads(row["themes"]), "metaphors": json.loads(row["metaphors"])}
        for row in rows
    ]


def delete_favorite(favorite_id: str) -> None:
    with _connect() as db:
        db.execute("DELETE FROM favorites WHERE id = ?", (favorite_id,))
