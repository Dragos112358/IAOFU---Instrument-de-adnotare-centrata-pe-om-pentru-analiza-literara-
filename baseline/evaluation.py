"""Evaluation helpers for JSONL gold, VUAMC metaphor spans, and PO-EMO lines."""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .annotator import annotate_many


def scores(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _span(annotation: dict[str, object]) -> tuple[int, int] | None:
    start, end = annotation.get("start"), annotation.get("end")
    if isinstance(start, int) and isinstance(end, int) and end > start:
        return start, end
    return None


def _maximum_overlap_matches(gold: list[dict[str, object]], predicted: list[dict[str, object]]) -> int:
    """Maximum one-to-one matching of spans with any character overlap."""
    gold_spans = [_span(item) for item in gold]
    pred_spans = [_span(item) for item in predicted]
    adjacency: list[list[int]] = []
    for gold_span in gold_spans:
        matches = []
        if gold_span is not None:
            for index, pred_span in enumerate(pred_spans):
                if pred_span is None:
                    continue
                overlap = min(gold_span[1], pred_span[1]) - max(gold_span[0], pred_span[0])
                if overlap > 0:
                    matches.append(index)
        adjacency.append(matches)

    pred_to_gold: dict[int, int] = {}

    def assign(gold_index: int, visited: set[int]) -> bool:
        for pred_index in adjacency[gold_index]:
            if pred_index in visited:
                continue
            visited.add(pred_index)
            if pred_index not in pred_to_gold or assign(pred_to_gold[pred_index], visited):
                pred_to_gold[pred_index] = gold_index
                return True
        return False

    return sum(assign(index, set()) for index in range(len(gold)))


def evaluate(
    records: Iterable[dict[str, object]],
    *,
    categories: set[str] | None = None,
    labels: set[str] | None = None,
) -> dict[str, object]:
    """Evaluate exact (category, label) matches and metaphor span overlap.

    Theme and emotion labels are exact. Metaphors are matched by one-to-one
    character-span overlap when offsets are present, independent of label text.
    JSONL demo records without offsets retain exact-label fallback behavior.
    """
    examples = list(records)
    texts = [str(record["text"]) for record in examples]
    outputs = annotate_many(texts)
    totals = [0, 0, 0]
    per_category: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    per_label: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    span_examples = 0

    def allowed(item: dict[str, object]) -> bool:
        category, label = str(item.get("category", "")), str(item.get("label", ""))
        return (categories is None or category in categories) and (labels is None or label in labels)

    for record, output in zip(examples, outputs):
        gold = [item for item in record.get("gold", []) if isinstance(item, dict) and allowed(item)]  # type: ignore[union-attr]
        predicted = [item for item in output["annotations"] if allowed(item)]
        categories_in_record = {str(item["category"]) for item in gold + predicted}

        for category in categories_in_record - {"metaphor"}:
            gold_items = {(str(item["category"]), str(item["label"])) for item in gold if item["category"] == category}
            pred_items = {(str(item["category"]), str(item["label"])) for item in predicted if item["category"] == category}
            matched = gold_items & pred_items
            for label in {label for _, label in gold_items | pred_items}:
                label_gold = {(category, label)} if (category, label) in gold_items else set()
                label_pred = {(category, label)} if (category, label) in pred_items else set()
                values = per_label[f"{category}/{label}"]
                values[0] += len(label_gold & label_pred)
                values[1] += len(label_pred - label_gold)
                values[2] += len(label_gold - label_pred)
            values = per_category[category]
            values[0] += len(matched)
            values[1] += len(pred_items - gold_items)
            values[2] += len(gold_items - pred_items)

        if "metaphor" in categories_in_record:
            gold_meta = [item for item in gold if item["category"] == "metaphor"]
            pred_meta = [item for item in predicted if item["category"] == "metaphor"]
            span_available = bool(gold_meta or pred_meta) and all(
                _span(item) is not None for item in gold_meta + pred_meta
            )
            if span_available:
                tp = _maximum_overlap_matches(gold_meta, pred_meta)
                span_examples += 1
            else:
                gold_labels = {str(item["label"]) for item in gold_meta}
                pred_labels = {str(item["label"]) for item in pred_meta}
                tp = len(gold_labels & pred_labels)
                gold_meta = [{"label": label} for label in gold_labels]
                pred_meta = [{"label": label} for label in pred_labels]
            values = per_category["metaphor"]
            values[0] += tp
            values[1] += len(pred_meta) - tp
            values[2] += len(gold_meta) - tp
    for values in per_category.values():
        for index, amount in enumerate(values):
            totals[index] += amount

    return {
        "examples": len(examples),
        "micro": scores(*totals),
        "by_category": {name: scores(*values) for name, values in sorted(per_category.items())},
        "by_label": {name: scores(*values) for name, values in sorted(per_label.items())},
        "metaphor_span_examples": span_examples,
        "metaphor_matching": "maximum one-to-one character overlap; exact label fallback when offsets are missing",
    }


def read_jsonl(path: str | Path) -> list[dict[str, object]]:
    records = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
            if not isinstance(record, dict) or not isinstance(record.get("text"), str) or not isinstance(record.get("gold"), list):
                raise ValueError(f"Line {line_number} must contain string `text` and list `gold` fields.")
            records.append(record)
    return records


def _inline_document(document: ET.Element) -> dict[str, object]:
    chunks: list[str] = []
    annotations: list[dict[str, object]] = []
    length = 0

    def append(value: str | None) -> None:
        nonlocal length
        if value:
            chunks.append(value)
            length += len(value)

    def visit(node: ET.Element) -> None:
        append(node.text)
        for child in list(node):
            tag = child.tag.rsplit("}", 1)[-1]
            if tag in {"theme", "emotion", "metaphor"}:
                start = length
                visit(child)
                end = length
                if end > start:
                    rendered = "".join(chunks)
                    span = rendered[start:end]
                    annotations.append({
                        "category": tag,
                        "label": child.get("label", span.strip().lower()),
                        "start": start,
                        "end": end,
                        "evidence": span,
                    })
            else:
                visit(child)
            append(child.tail)

    visit(document)
    return {"text": "".join(chunks), "gold": annotations}


def evaluate_xml(
    path: str | Path,
    max_documents: int | None = None,
    *,
    categories: set[str] | None = None,
) -> dict[str, object]:
    """Evaluate any hand-labelled inline-tag XML corpus."""
    root = ET.parse(path).getroot()
    documents = root.findall(".//document")
    if max_documents is not None:
        if max_documents < 1:
            raise ValueError("max_documents must be positive")
        documents = documents[:max_documents]
    records = [_inline_document(document) for document in documents]
    report = evaluate(records, categories=categories)
    report.update({
        "dataset": "inline-tag XML gold",
        "gold_documents": len(records),
        "gold_annotations": sum(len(record["gold"]) for record in records),  # type: ignore[arg-type]
    })
    return report


def evaluate_vuamc(path: str | Path, max_documents: int | None = None) -> dict[str, object]:
    """Evaluate metaphor spans against the repository's converted VUAMC XML."""
    report = evaluate_xml(path, max_documents, categories={"metaphor"})
    report.update({
        "dataset": "VU Amsterdam Metaphor Corpus (converted XML)",
        "scope_note": "This converted file contains annotated fragments and may omit unannotated context; recall is not corpus-wide.",
    })
    return report


def _poemo_labels(cell: str) -> set[str]:
    return {part.strip().casefold() for part in cell.split("---") if part.strip()}


def evaluate_poemo_tsv(path: str | Path) -> dict[str, object]:
    """Evaluate sadness only on PO-EMO lines where both annotators agree.

    PO-EMO uses aesthetic emotion labels, not the app's complete Plutchik set;
    only the directly shared "Sadness" label is mapped to `emotion/sadness`.
    Disagreements about sadness are excluded and counted.
    """
    records: list[dict[str, object]] = []
    excluded_disagreements = 0
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.reader(source, delimiter="\t"):
            if len(row) < 3 or not row[0].strip():
                continue
            first, second = _poemo_labels(row[1]), _poemo_labels(row[2])
            if not first or not second:
                continue
            first_sad = "sadness" in first
            second_sad = "sadness" in second
            if first_sad != second_sad:
                excluded_disagreements += 1
                continue
            records.append({
                "text": row[0].strip(),
                "gold": [{"category": "emotion", "label": "sadness"}] if first_sad else [],
            })
    report = evaluate(records, categories={"emotion"}, labels={"sadness"})
    report.update({
        "dataset": "PO-EMO English poetry, two-annotator agreement",
        "label_scope": "sadness only; other PO-EMO labels are not mapped to Plutchik emotions",
        "agreement_lines": len(records),
        "excluded_sadness_disagreements": excluded_disagreements,
    })
    return report
