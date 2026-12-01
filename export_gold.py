"""Export gold_annotations from SQLite to JSONL for baseline.evaluation."""

import json
import sqlite3
import sys
from collections import defaultdict

from storage import DATABASE


def main(out_path: str) -> None:
    db = sqlite3.connect(DATABASE)
    db.row_factory = sqlite3.Row
    docs: dict[str, dict] = defaultdict(lambda: {"text": "", "gold": []})
    query = 'SELECT source, doc_id, text, "start", "end", category, label FROM gold_annotations'
    for row in db.execute(query):
        doc = docs[f"{row['source']}:{row['doc_id']}"]
        doc["text"] = row["text"]
        doc["gold"].append({"category": row["category"], "label": row["label"],
                            "start": row["start"], "end": row["end"]})
    with open(out_path, "w", encoding="utf-8") as out:
        for key, doc in docs.items():
            out.write(json.dumps({"id": key, **doc}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])