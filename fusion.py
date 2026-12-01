"""Merge Groq suggestions with the lexicon baseline on overlapping spans."""

from __future__ import annotations

CONFIDENCE_CAP = 0.95


def _overlap(a: dict, b: dict) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def _agrees(groq_item: dict, base: dict) -> bool:
    if groq_item["category"] != base["category"] or not _overlap(groq_item, base):
        return False
    if groq_item["category"] == "metaphor":
        return True
    return groq_item["label"].lower() == base["label"].lower()


def merge(groq_annotations: list[dict], baseline_annotations: list[dict],
          keep_baseline_only: tuple[str, ...] = ()) -> list[dict]:
    supported: set[int] = set()
    merged: list[dict] = []
    for item in groq_annotations:
        item = dict(item)
        support = [i for i, base in enumerate(baseline_annotations) if _agrees(item, base)]
        confidence = float(item["confidence"])
        if support:
            supported.update(support)
            boost = max(float(baseline_annotations[i]["confidence"]) for i in support)
            confidence = 1 - (1 - confidence) * (1 - boost)
            item["source"] = "groq+baseline"
        item["confidence"] = min(CONFIDENCE_CAP, confidence)
        merged.append(item)
    merged.extend(
        base for i, base in enumerate(baseline_annotations)
        if i not in supported and base["category"] in keep_baseline_only
    )
    merged.sort(key=lambda a: (-float(a["confidence"]), a["start"]))
    return merged