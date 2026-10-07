"""Deterministic Romanian lexical baseline for themes and emotions."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    category: str
    label: str
    phrases: tuple[str, ...]


RULES = (
    Rule("theme", "singuratate", ("singurătate", "singuratate", "singur", "izolat", "părăsit", "parasit")),
    Rule("theme", "iubire", ("iubire", "iubesc", "dragoste", "îndrăgostit", "indragostit", "dor de tine")),
    Rule("theme", "moarte", ("moarte", "mort", "mormânt", "mormant", "a murit", "sfârșit", "sfarsit")),
    Rule("theme", "libertate", ("libertate", "liber", "eliberare", "lanțuri", "lanturi")),
    Rule("emotion", "tristete", ("tristețe", "tristete", "trist", "plânge", "plângea", "plange", "plangea", "lacrimă", "lacrima", "durere")),
    Rule("emotion", "bucurie", ("bucurie", "fericit", "fericire", "zâmbet", "zambet", "zâmbește", "zambeste", "râde", "rade")),
    Rule("emotion", "frica", ("frică", "frica", "teamă", "teama", "groază", "groaza", "se teme")),
    Rule("emotion", "furie", ("furie", "furios", "mânie", "mânia", "manie", "mania", "ură", "ura", "se înfurie", "se infurie")),
)


def _matches(text: str, phrase: str) -> list[re.Match[str]]:
    # Boundaries prevent e.g. "mort" matching inside an unrelated longer word.
    pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
    return list(re.finditer(pattern, text, flags=re.IGNORECASE))


def annotate(text: str) -> dict[str, object]:
    """Return deterministic annotations with evidence spans in the input text."""
    annotations: list[dict[str, object]] = []
    seen: set[tuple[str, str, int, int]] = set()
    for rule in RULES:
        for phrase in rule.phrases:
            for match in _matches(text, phrase):
                key = (rule.category, rule.label, match.start(), match.end())
                if key in seen:
                    continue
                seen.add(key)
                annotations.append({
                    "category": rule.category,
                    "label": rule.label,
                    "start": match.start(),
                    "end": match.end(),
                    "evidence": text[match.start():match.end()],
                    "source": "keyword_baseline",
                })
    annotations.sort(key=lambda item: (item["start"], item["end"], item["category"], item["label"]))
    return {"text": text, "annotations": annotations}
