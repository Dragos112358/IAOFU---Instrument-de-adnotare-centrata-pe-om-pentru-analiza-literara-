<<<<<<< HEAD
"""Deterministic English lexical baseline: lemma matching against an external lexicon."""
=======
"""Deterministic English lexical baseline for themes and emotions."""
>>>>>>> origin/main

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import spacy
from nltk.corpus import wordnet

LEXICON_PATH = Path(__file__).with_name("lexicon_en.json")
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}


<<<<<<< HEAD
@lru_cache(maxsize=1)
def _nlp():
    return spacy.load("en_core_web_sm", disable=["ner"])


@lru_cache(maxsize=1)
def _lexicon() -> dict[str, list[tuple[str, str]]]:
    raw = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    index: dict[str, list[tuple[str, str]]] = {}
    for category, labels in raw.items():
        for label, lemmas in labels.items():
            for lemma in lemmas:
                index.setdefault(lemma, []).append((category, label))
    return index
=======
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
>>>>>>> origin/main

def _lexname(lemma: str) -> str | None:
    synsets = wordnet.synsets(lemma, pos=wordnet.NOUN)
    return synsets[0].lexname() if synsets else None


def _domains_differ(first: str, second: str) -> bool:
    a, b = _lexname(first), _lexname(second)
    return a is not None and b is not None and a != b

def _copular_candidates(doc) -> list[dict[str, object]]:
    found = []
    for token in doc:
        if token.lemma_ != "be":
            continue
        subjects = [c for c in token.children if c.dep_ == "nsubj" and c.pos_ in {"NOUN", "PROPN"}]
        attributes = [c for c in token.children if c.dep_ == "attr" and c.pos_ == "NOUN"]
        if not subjects or not attributes:
            continue
        if not _domains_differ(subjects[0].lemma_, attributes[0].lemma_):
            continue
        start = subjects[0].left_edge.idx
        last = attributes[0].right_edge
        end = last.idx + len(last.text)
        found.append({
            "category": "metaphor",
            "label": f"{subjects[0].lemma_} is {attributes[0].lemma_}",
            "start": start,
            "end": end,
            "evidence": doc.text[start:end],
            "explanation": "Copular pattern linking two nouns; a candidate for metaphor, not a confirmed one.",
            "confidence": 0.25,
            "status": "pending",
            "source": "lexicon_baseline",
        })
    return found

def annotate(text: str) -> dict[str, object]:
    index = _lexicon()
    doc = _nlp()(text)
    annotations: list[dict[str, object]] = []
    for token in doc:
        if token.is_punct or token.pos_ not in CONTENT_POS:
            continue
        for category, label in index.get(token.lemma_.lower(), []):
            annotations.append({
                "category": category,
                "label": label,
                "start": token.idx,
                "end": token.idx + len(token.text),
                "evidence": token.text,
                "explanation": f'The lemma "{token.lemma_}" appears in the {label} lexicon.',
                "confidence": 0.4,
                "status": "pending",
                "source": "lexicon_baseline",
            })
    annotations.extend(_copular_candidates(doc))
    annotations.sort(key=lambda a: (a["start"], a["end"], a["category"], a["label"]))
    return {"text": text, "annotations": annotations}