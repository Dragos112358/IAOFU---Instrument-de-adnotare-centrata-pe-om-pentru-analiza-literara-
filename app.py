"""Flask MVP: Groq suggestions, human review, feedback log, and undo."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, flash, redirect, render_template, request, session, url_for

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from ai.groq_client import AnnotationError, annotate_with_groq


DATABASE = Path(os.getenv("LITERARYLENS_DB", ROOT / "data" / "literarylens.sqlite3"))
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "local-development-key-change-me")
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024


def connect_db() -> sqlite3.Connection:
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with connect_db() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY, text TEXT NOT NULL, annotations TEXT NOT NULL,
            history TEXT NOT NULL, model TEXT NOT NULL, created_at TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT, analysis_id TEXT NOT NULL,
            annotation_index INTEGER NOT NULL, action TEXT NOT NULL,
            original_label TEXT NOT NULL, final_label TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")


def current_analysis() -> dict | None:
    analysis_id = session.get("analysis_id")
    if not analysis_id:
        return None
    with connect_db() as db:
        row = db.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    if not row:
        return None
    return {**dict(row), "annotations": json.loads(row["annotations"]), "history": json.loads(row["history"])}


@app.get("/")
def index():
    return render_template("index.html", analysis=current_analysis())


@app.post("/analyze")
def analyze():
    text = request.form.get("text", "")
    try:
        result = annotate_with_groq(text)
    except AnnotationError as exc:
        flash(str(exc), "error")
        return render_template("index.html", analysis=None, text=text), 400
    analysis_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with connect_db() as db:
        db.execute(
            "INSERT INTO analyses (id, text, annotations, history, model, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (analysis_id, result["text"], json.dumps(result["annotations"], ensure_ascii=False), "[]", result["model"], now),
        )
    session["analysis_id"] = analysis_id
    return redirect(url_for("index"))


@app.post("/annotation/<int:annotation_index>/action")
def annotation_action(annotation_index: int):
    analysis = current_analysis()
    if not analysis or annotation_index >= len(analysis["annotations"]):
        flash("Sugestia nu mai este disponibilă.", "error")
        return redirect(url_for("index"))
    action = request.form.get("action", "")
    if action not in {"accept", "reject", "edit"}:
        flash("Acțiune necunoscută.", "error")
        return redirect(url_for("index"))
    annotations = analysis["annotations"]
    history = analysis["history"]
    history.append(json.loads(json.dumps(annotations)))
    annotation = annotations[annotation_index]
    original_label = annotation["label"]
    final_label = request.form.get("label", "").strip() if action == "edit" else original_label
    if action == "edit" and not final_label:
        flash("Eticheta editată nu poate fi goală.", "error")
        return redirect(url_for("index"))
    annotation["label"] = final_label
    annotation["status"] = {"accept": "accepted", "reject": "rejected", "edit": "edited"}[action]
    now = datetime.now(timezone.utc).isoformat()
    with connect_db() as db:
        db.execute("UPDATE analyses SET annotations = ?, history = ? WHERE id = ?", (
            json.dumps(annotations, ensure_ascii=False), json.dumps(history, ensure_ascii=False), analysis["id"],
        ))
        db.execute("INSERT INTO feedback (analysis_id, annotation_index, action, original_label, final_label, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                   (analysis["id"], annotation_index, action, original_label, final_label, now))
    return redirect(url_for("index"))


@app.post("/undo")
def undo():
    analysis = current_analysis()
    if not analysis or not analysis["history"]:
        flash("Nu există modificări de anulat.", "info")
        return redirect(url_for("index"))
    previous = analysis["history"].pop()
    with connect_db() as db:
        db.execute("UPDATE analyses SET annotations = ?, history = ? WHERE id = ?", (
            json.dumps(previous, ensure_ascii=False), json.dumps(analysis["history"], ensure_ascii=False), analysis["id"],
        ))
    return redirect(url_for("index"))


init_db()

if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG") == "1")
