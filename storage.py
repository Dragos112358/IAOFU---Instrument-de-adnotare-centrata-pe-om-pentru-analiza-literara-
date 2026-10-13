"""Persistent favorites and review feedback for the Streamlit app."""

from __future__ import annotations

import json
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATABASE = Path(os.getenv("LITERARYLENS_DB", ROOT / "data" / "literarylens.sqlite3"))
PBKDF2_ITERATIONS = 600_000


def _connect() -> sqlite3.Connection:
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_store() -> None:
    with _connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            email TEXT NOT NULL COLLATE NOCASE UNIQUE,
            password_salt BLOB NOT NULL,
            password_hash BLOB NOT NULL,
            password_scheme TEXT NOT NULL DEFAULT 'pbkdf2_sha256',
            created_at TEXT NOT NULL
        )""")
        user_columns = {row["name"] for row in db.execute("PRAGMA table_info(users)")}
        if "password_scheme" not in user_columns:
            # Accounts from the first version used scrypt.
            db.execute("ALTER TABLE users ADD COLUMN password_scheme TEXT NOT NULL DEFAULT 'scrypt'")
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
        columns = {row["name"] for row in db.execute("PRAGMA table_info(favorites)")}
        if "user_id" not in columns:
            # Existing favorites stay unassigned instead of being exposed to a new account.
            db.execute("ALTER TABLE favorites ADD COLUMN user_id TEXT REFERENCES users(id)")


def create_account(email: str, password: str) -> dict[str, str]:
    email = email.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise ValueError("Enter a valid email address.")
    if len(password) < 10:
        raise ValueError("Use a password with at least 10 characters.")
    if len(password) > 128:
        raise ValueError("Password must be 128 characters or fewer.")
    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    user_id = str(uuid.uuid4())
    try:
        with _connect() as db:
            db.execute(
                "INSERT INTO users (id, email, password_salt, password_hash, password_scheme, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, email, salt, password_hash, "pbkdf2_sha256", datetime.now(timezone.utc).isoformat()),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("An account with this email already exists.") from exc
    return {"id": user_id, "email": email}


def authenticate(email: str, password: str) -> dict[str, str] | None:
    with _connect() as db:
        row = db.execute("SELECT * FROM users WHERE email = ? COLLATE NOCASE", (email.strip(),)).fetchone()
    if row is None or len(password) > 128:
        return None
    if row["password_scheme"] == "pbkdf2_sha256":
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), row["password_salt"], PBKDF2_ITERATIONS)
    elif row["password_scheme"] == "scrypt":
        scrypt = getattr(hashlib, "scrypt", None)
        if scrypt is None:
            return None
        candidate = scrypt(password.encode("utf-8"), salt=row["password_salt"], n=2**14, r=8, p=1, dklen=64)
    else:
        return None
    if not hmac.compare_digest(candidate, row["password_hash"]):
        return None
    return {"id": row["id"], "email": row["email"]}


def record_feedback(analysis_id: str, index: int, action: str, label: str, reason: str = "") -> None:
    with _connect() as db:
        db.execute(
            "INSERT INTO streamlit_feedback (analysis_id, annotation_index, action, label, reason, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (analysis_id, index, action, label, reason, datetime.now(timezone.utc).isoformat()),
        )


def add_favorite(user_id: str, title: str, author: str, themes: list[str], metaphors: list[str]) -> str:
    favorite_id = str(uuid.uuid4())
    with _connect() as db:
        db.execute(
            "INSERT INTO favorites (id, title, author, themes, metaphors, created_at, user_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (favorite_id, title.strip(), author.strip(), json.dumps(themes), json.dumps(metaphors), datetime.now(timezone.utc).isoformat(), user_id),
        )
    return favorite_id


def update_favorite(user_id: str, favorite_id: str, title: str, author: str, themes: list[str], metaphors: list[str]) -> None:
    with _connect() as db:
        db.execute(
            "UPDATE favorites SET title = ?, author = ?, themes = ?, metaphors = ? WHERE id = ? AND user_id = ?",
            (title.strip(), author.strip(), json.dumps(themes), json.dumps(metaphors), favorite_id, user_id),
        )


def get_favorites(user_id: str) -> list[dict]:
    with _connect() as db:
        rows = db.execute("SELECT * FROM favorites WHERE user_id = ? ORDER BY created_at DESC", (user_id,)).fetchall()
    return [
        {**dict(row), "themes": json.loads(row["themes"]), "metaphors": json.loads(row["metaphors"])}
        for row in rows
    ]


def delete_favorite(user_id: str, favorite_id: str) -> None:
    with _connect() as db:
        db.execute("DELETE FROM favorites WHERE id = ? AND user_id = ?", (favorite_id, user_id))
