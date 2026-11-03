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
import xml.etree.ElementTree as ET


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

        #Added for addnotations
        db.execute("""CREATE TABLE IF NOT EXISTS gold_annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,          -- 'manual', 'vua', 'user_accepted' ...
            doc_id TEXT NOT NULL,
            text TEXT NOT NULL,
            start INTEGER NOT NULL, end INTEGER NOT NULL, span TEXT NOT NULL,
            category TEXT NOT NULL,        -- theme / metaphor / emotion
            label TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS suggestions (
            analysis_id TEXT NOT NULL,
            annotation_index INTEGER NOT NULL,
            user_id TEXT, model TEXT,
            category TEXT NOT NULL, label TEXT NOT NULL,
            evidence TEXT, explanation TEXT, confidence REAL,
            status TEXT NOT NULL DEFAULT 'pending',
            final_label TEXT, reason TEXT DEFAULT '',
            reward REAL NOT NULL DEFAULT 0,
            used_examples INTEGER NOT NULL DEFAULT 0,   -- pentru A/B
            created_at TEXT NOT NULL,
            PRIMARY KEY (analysis_id, annotation_index)
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS ratings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT, analysis_id TEXT, stars INTEGER, comment TEXT, created_at TEXT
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
    update_suggestion(analysis_id, index, action, label, reason)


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


# ---------- Reward learning ----------
REWARDS = {"accept": 1.0, "edit": 0.5, "reject": -1.0}
STATUS = {"accept": "accepted", "edit": "edited", "reject": "rejected"}
KEPT = "('accepted','edited')"


def log_suggestions(user_id: str, analysis_id: str, annotations: list[dict], model: str, used_examples: bool) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as db:
        for i, a in enumerate(annotations):
            db.execute(
                "INSERT OR REPLACE INTO suggestions (analysis_id, annotation_index, user_id, model, category, label, "
                "evidence, explanation, confidence, used_examples, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (analysis_id, i, user_id, model, a["category"], a["label"], a.get("evidence"),
                 a.get("explanation"), a.get("confidence"), int(used_examples), now),
            )


def update_suggestion(analysis_id: str, index: int, action: str, final_label: str, reason: str = "") -> None:
    if action not in REWARDS:
        return
    with _connect() as db:
        db.execute(
            "UPDATE suggestions SET status=?, final_label=?, reason=?, reward=? WHERE analysis_id=? AND annotation_index=?",
            (STATUS[action], final_label, reason, REWARDS[action], analysis_id, index),
        )


def restore_suggestion(analysis_id: str, index: int, annotation: dict) -> None:
    """Restore the persisted suggestion state when the user undoes a decision."""
    status = annotation.get("status", "pending")
    if status not in {"pending", *STATUS.values()}:
        return
    final_label = None if status == "pending" else annotation.get("label")
    reason = annotation.get("reason", "") if status == "rejected" else ""
    reward_by_status = {"pending": 0.0, "accepted": 1.0, "edited": 0.5, "rejected": -1.0}
    with _connect() as db:
        db.execute(
            "UPDATE suggestions SET status=?, final_label=?, reason=?, reward=? WHERE analysis_id=? AND annotation_index=?",
            (status, final_label, reason, reward_by_status[status], analysis_id, index),
        )
        db.execute(
            "INSERT INTO streamlit_feedback (analysis_id, annotation_index, action, label, reason, created_at) VALUES (?, ?, 'undo', ?, ?, ?)",
            (analysis_id, index, annotation.get("label", ""), reason, datetime.now(timezone.utc).isoformat()),
        )


def save_rating(user_id: str, analysis_id: str, stars: int, comment: str = "") -> None:
    with _connect() as db:
        db.execute(
            "INSERT INTO ratings (user_id, analysis_id, stars, comment, created_at) VALUES (?,?,?,?,?)",
            (user_id, analysis_id, stars, comment.strip(), datetime.now(timezone.utc).isoformat()),
        )


def build_examples_block(user_id: str, k: int = 3) -> str:
    """Build personal feedback examples plus shared gold annotations."""
    lines: list[str] = []

    def quoted(value: object, limit: int = 600) -> str:
        return json.dumps(str(value or "")[:limit], ensure_ascii=False)

    with _connect() as db:
        for cat in ("theme", "metaphor", "emotion"):
            good = db.execute(
                "SELECT evidence, COALESCE(final_label, label) AS label FROM suggestions "
                "WHERE user_id=? AND category=? AND status IN ('accepted','edited') AND evidence IS NOT NULL "
                "ORDER BY reward DESC, created_at DESC LIMIT ?", (user_id, cat, k)).fetchall()
            gold = db.execute(
                "SELECT span AS evidence, label FROM gold_annotations WHERE category=? ORDER BY RANDOM() LIMIT ?",
                (cat, k)).fetchall()
            bad = db.execute(
                "SELECT evidence, label, reason FROM suggestions WHERE user_id=? AND category=? AND status='rejected' AND evidence IS NOT NULL "
                "ORDER BY created_at DESC LIMIT ?", (user_id, cat, k)).fetchall()
            lines += [
                f"GOOD {cat}: evidence={quoted(r['evidence'])}; label={quoted(r['label'], 160)}"
                for r in [*good, *gold]
            ]
            lines += [
                f"BAD {cat}: evidence={quoted(r['evidence'])}; label={quoted(r['label'], 160)}; "
                f"annotator_rejection_reason={quoted(r['reason'], 300)}"
                for r in bad
            ]
    return "\n".join(lines)


def adjust_annotations(user_id: str, annotations: list[dict], min_n: int = 5) -> list[dict]:
    """Rerank/filter using this user's label history (Beta(1,1) posterior mean)."""
    out = []
    with _connect() as db:
        for a in annotations:
            r = db.execute(
                f"SELECT COUNT(*) AS n, SUM(status IN {KEPT}) AS kept FROM suggestions "
                "WHERE user_id=? AND category=? AND LOWER(label)=LOWER(?) AND status!='pending'",
                (user_id, a["category"], a["label"]),
            ).fetchone()
            n, kept = r["n"] or 0, r["kept"] or 0
            if n >= min_n:
                p = (kept + 1) / (n + 2)
                if p < 0.1:
                    continue  # users consistently reject this label
                a["confidence"] = 0.7 * float(a.get("confidence", 0.5)) + 0.3 * p
            out.append(a)
    return sorted(out, key=lambda x: -float(x.get("confidence", 0)))


# ---------- XML gold annotations (imported from the UI) ----------
CATEGORIES = {"theme", "metaphor", "emotion"}


def _walk(node, st: dict) -> None:
    start = st["pos"]
    if node.text:
        st["buf"].append(node.text)
        st["pos"] += len(node.text)
    for child in node:
        _walk(child, st)
        if child.tail:
            st["buf"].append(child.tail)
            st["pos"] += len(child.tail)
    if node.tag in CATEGORIES:
        st["spans"].append((node.tag, node.get("label", "").strip(), start, st["pos"]))


def import_gold_xml(data: bytes, default_source: str = "manual") -> int:
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML: {exc}") from exc
    now = datetime.now(timezone.utc).isoformat()
    count = 0
    with _connect() as db:
        for n, doc in enumerate(root.iter("document"), 1):
            st = {"buf": [], "pos": 0, "spans": []}
            _walk(doc, st)
            text = "".join(st["buf"])
            source, doc_id = doc.get("source", default_source), doc.get("id", f"doc{n}")
            db.execute("DELETE FROM gold_annotations WHERE source=? AND doc_id=?", (source, doc_id))  # re-upload = replace
            for category, label, s, e in st["spans"]:
                span = text[s:e].strip()
                if not span:
                    continue
                db.execute(
                    'INSERT INTO gold_annotations (source, doc_id, text, "start", "end", span, category, label, created_at) '
                    "VALUES (?,?,?,?,?,?,?,?,?)",
                    (source, doc_id, text, s, e, span, category, label or span.lower(), now),
                )
                count += 1
    if count == 0:
        raise ValueError("No <theme>, <metaphor> or <emotion> tags found inside <document> elements.")
    return count


def get_gold_overview() -> tuple[list[dict], list[dict]]:
    with _connect() as db:
        counts = db.execute("SELECT source, category, COUNT(*) AS n FROM gold_annotations GROUP BY source, category").fetchall()
        recent = db.execute(
            "SELECT source, doc_id, category, label, span FROM gold_annotations ORDER BY id DESC LIMIT 50").fetchall()
    return [dict(r) for r in counts], [dict(r) for r in recent]


# ---------- Stats for evaluation ----------
def get_ab_stats() -> tuple[list[dict], list[dict]]:
    with _connect() as db:
        sugg = db.execute(f"""SELECT CASE used_examples WHEN 1 THEN 'with examples (learning)' ELSE 'baseline' END AS variant,
            COUNT(*) AS reviewed,
            SUM(status IN {KEPT}) AS kept,
            ROUND(100.0 * SUM(status IN {KEPT}) / COUNT(*), 1) AS acceptance_pct,
            SUM(category='metaphor' AND status IN {KEPT}) AS metaphors_kept,
            SUM(category='theme' AND status IN {KEPT}) AS themes_kept,
            ROUND(AVG(reward), 2) AS mean_reward
            FROM suggestions WHERE status != 'pending' GROUP BY used_examples""").fetchall()
        rates = db.execute("""SELECT CASE s.used_examples WHEN 1 THEN 'with examples (learning)' ELSE 'baseline' END AS variant,
            COUNT(*) AS ratings, ROUND(AVG(r.stars), 2) AS avg_stars
            FROM ratings r JOIN (SELECT DISTINCT analysis_id, used_examples FROM suggestions) s
            ON s.analysis_id = r.analysis_id GROUP BY s.used_examples""").fetchall()
    return [dict(r) for r in sugg], [dict(r) for r in rates]
