"""Deterministic English lexical baseline: lemma matching against an external lexicon."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import spacy
from nltk.corpus import wordnet

LEXICON_PATH = Path(__file__).with_name("lexicon_en.json")
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}


@lru_cache(maxsize=1)
def _nlp():
    return spacy.load("en_core_web_sm")

HYPERNYM_MIN_DEPTH = 3


@lru_cache(maxsize=4096)
def _noun_synsets(lemma: str) -> frozenset:
    return frozenset(wordnet.synsets(lemma, pos=wordnet.NOUN))


@lru_cache(maxsize=4096)
def _ancestors(lemma: str) -> frozenset:
    """Toate sensurile substantivului, plus strămoșii lor suficient de specifici."""
    return frozenset(
        h
        for synset in _noun_synsets(lemma)
        for path in synset.hypernym_paths()
        for h in path
        if h.min_depth() >= HYPERNYM_MIN_DEPTH
    )

@lru_cache(maxsize=1)
def _lexicon() -> dict[str, list[tuple[str, str]]]:
    raw = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    index: dict[str, list[tuple[str, str]]] = {}
    for category, labels in raw.items():
        for label, lemmas in labels.items():
            for lemma in lemmas:
                index.setdefault(lemma, []).append((category, label))
    return index

def _is_hyponym_related(first: str, second: str) -> bool:
    """True dacă oricare sens al unuia e hiponim/hipernim al oricărui sens al celuilalt."""
    return bool(_noun_synsets(second) & _ancestors(first)) or bool(
        _noun_synsets(first) & _ancestors(second)
    )

def _lexname(lemma: str) -> str | None:
    synsets = wordnet.synsets(lemma, pos=wordnet.NOUN)
    return synsets[0].lexname() if synsets else None


def _domains_differ(first: str, second: str, first_lexname: str | None = None) -> bool:
    a = first_lexname or _lexname(first)
    b = _lexname(second)
    if a is None or b is None:
        return False
    if _is_hyponym_related(first, second):
        return False
    return a != b

COPULAR_LEMMAS = {"be", "become", "seem", "remain"}

ENT_LEXNAME = {
    "PERSON": "noun.person",
    "GPE": "noun.location",
    "LOC": "noun.location",
    "FAC": "noun.location",
    "ORG": "noun.group",
}

def _copular_candidates(doc) -> list[dict[str, object]]:
    found = []
    for token in doc:
        if token.lemma_ not in COPULAR_LEMMAS:
            continue
        subjects = [c for c in token.children if c.dep_ == "nsubj" and c.pos_ in {"NOUN", "PROPN"}]
        attributes = [c for c in token.children if c.dep_ == "attr" and c.pos_ == "NOUN"]
        if not subjects or not attributes:
            continue
        subject = subjects[0]
        override = None
        if subject.pos_ == "PROPN" and _lexname(subject.lemma_) is None:
            override = ENT_LEXNAME.get(subject.ent_type_)
            if override is None:
                continue
        if not _domains_differ(subject.lemma_, attributes[0].lemma_, override):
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