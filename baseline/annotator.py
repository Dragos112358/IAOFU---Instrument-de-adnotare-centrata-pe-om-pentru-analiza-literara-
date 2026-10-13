"""Deterministic English lexical baseline for themes and emotions."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    category: str
    label: str
    phrases: tuple[str, ...]


RULES = (
    Rule("theme", "loneliness", ("loneliness", "lonely", "alone", "isolated", "isolation", "abandoned", "solitude")),
    Rule("theme", "love", ("love", "loved", "loving", "beloved", "affection", "adore", "adored")),
    Rule("theme", "death", ("death", "dead", "dying", "grave", "funeral", "passed away", "end of life")),
    Rule("theme", "freedom", ("freedom", "free", "liberation", "unbound", "chains", "unchained")),
    Rule("emotion", "sadness", ("sadness", "sad", "sorrow", "grief", "cry", "cried", "crying", "tears", "pain", "mourn", "mourning")),
    Rule("emotion", "joy", ("joy", "happy", "happiness", "smile", "smiled", "smiling", "laugh", "laughed", "laughter", "delighted")),
    Rule("emotion", "fear", ("fear", "afraid", "scared", "terror", "dread", "frightened", "fearful")),
    Rule("emotion", "anger", ("anger", "angry", "rage", "furious", "wrath", "hate", "hatred")),
)


def _matches(text: str, phrase: str) -> list[re.Match[str]]:
    # Boundaries prevent a keyword from matching inside an unrelated longer word.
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
