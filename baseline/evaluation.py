"""Small dependency-free multi-label evaluation utilities."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Iterable

from .annotator import annotate


def scores(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _span_counts(gold: list[dict], predicted: list[dict]) -> tuple[int, int, int]:
    tp = fp = 0
    matched: set[int] = set()
    for p in predicted:
        hit = next((i for i, g in enumerate(gold)
                    if i not in matched and p["start"] < g["end"] and g["start"] < p["end"]), None)
        if hit is None:
            fp += 1
        else:
            tp += 1
            matched.add(hit)
    return tp, fp, len(gold) - len(matched)


def evaluate(records: Iterable[dict[str, object]],
             annotate_fn: Callable[[str], dict] = annotate) -> dict[str, object]:
    totals = [0, 0, 0]
    metaphor = [0, 0, 0]
    by_category: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    count = 0
    for record in records:
        count += 1
        text = str(record["text"])
        predictions = annotate_fn(text)["annotations"]  # type: ignore[index]
        gold_items = record["gold"]  # type: ignore[assignment]
        gold = {(str(i["category"]), str(i["label"])) for i in gold_items if i["category"] != "metaphor"}
        predicted = {(str(i["category"]), str(i["label"])) for i in predictions if i["category"] != "metaphor"}
        tp, fp, fn = len(gold & predicted), len(predicted - gold), len(gold - predicted)
        totals[0] += tp
        totals[1] += fp
        totals[2] += fn
        for category in {category for category, _ in gold | predicted}:
            cat_gold = {item for item in gold if item[0] == category}
            cat_pred = {item for item in predicted if item[0] == category}
            values = by_category[category]
            values[0] += len(cat_gold & cat_pred)
            values[1] += len(cat_pred - cat_gold)
            values[2] += len(cat_gold - cat_pred)
        gold_spans = [i for i in gold_items if i["category"] == "metaphor" and "start" in i]
        if gold_spans:
            counts = _span_counts(gold_spans, [p for p in predictions if p["category"] == "metaphor"])
            for k in range(3):
                metaphor[k] += counts[k]
    result: dict[str, object] = {
        "examples": count,
        "micro": scores(*totals),
        "by_category": {name: scores(*values) for name, values in sorted(by_category.items())},
    }
    if any(metaphor):
        result["metaphor_spans"] = scores(*metaphor)
    return result