"""Small dependency-free multi-label evaluation utilities."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .annotator import annotate


def scores(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate(records: Iterable[dict[str, object]]) -> dict[str, object]:
    totals = [0, 0, 0]
    by_category: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    count = 0
    for record in records:
        count += 1
        text = str(record["text"])
        gold = {(str(item["category"]), str(item["label"])) for item in record["gold"]}  # type: ignore[index]
        predicted = {
            (str(item["category"]), str(item["label"]))
            for item in annotate(text)["annotations"]  # type: ignore[index]
        }
        tp, fp, fn = len(gold & predicted), len(predicted - gold), len(gold - predicted)
        totals[0] += tp
        totals[1] += fp
        totals[2] += fn
        categories = {category for category, _ in gold | predicted}
        for category in categories:
            category_gold = {item for item in gold if item[0] == category}
            category_pred = {item for item in predicted if item[0] == category}
            values = by_category[category]
            values[0] += len(category_gold & category_pred)
            values[1] += len(category_pred - category_gold)
            values[2] += len(category_gold - category_pred)
    return {
        "examples": count,
        "micro": scores(*totals),
        "by_category": {name: scores(*values) for name, values in sorted(by_category.items())},
    }
