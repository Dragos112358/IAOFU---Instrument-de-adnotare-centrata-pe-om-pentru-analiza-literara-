"""Merge Groq suggestions with the lexicon baseline on overlapping spans."""

from __future__ import annotations

AGREEMENT_BONUS = 0.15


def _overlap(a: dict, b: dict) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def merge(groq_annotations: list[dict], baseline_annotations: list[dict]) -> list[dict]:
    merged: list[dict] = []
    matched: set[int] = set()
    for item in groq_annotations:
        item = dict(item)
        agreed = False
        for i, base in enumerate(baseline_annotations):
            if base["category"] == item["category"] and _overlap(item, base):
                matched.add(i)
                agreed = True
        if agreed:
            item["confidence"] = min(1.0, float(item["confidence"]) + AGREEMENT_BONUS)
            item["source"] = "groq+baseline"
        merged.append(item)
    merged.extend(base for i, base in enumerate(baseline_annotations) if i not in matched)
    merged.sort(key=lambda a: (-float(a["confidence"]), a["start"]))
    return merged