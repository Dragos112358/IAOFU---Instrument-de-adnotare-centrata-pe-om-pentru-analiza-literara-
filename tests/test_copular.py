import pytest

from baseline.annotator import _copular_candidates, _nlp

POSITIVE = [
    "Time is a thief.",
    "Life is a journey.",
    "Love is a battlefield.",
    "Dreams are seeds.",
    "Memory is a river.",
    "Her words were daggers.",
    "Juliet is the sun.",
]

NEGATIVE = [
    "My sister is a teacher.",
    "He is a doctor.",
    "Paris is a city.",
    "This is a book.",
    "The dog is an animal.",
    "A rose is a flower.",
    "A sparrow is a bird.",
    "My sister is a person.",
    "Zorblax is a city.",
]

KNOWN_GAPS = [
    "Life became a nightmare.",
]

LIMITS = ["Xanadu is a place."]


def _evidence(text: str) -> list[str]:
    return [c["evidence"] for c in _copular_candidates(_nlp()(text))]

def test_label_is_source_noun():
    c = _copular_candidates(_nlp()("Time is a thief."))
    assert c[0]["label"] == "thief"

@pytest.mark.parametrize("text", POSITIVE)
def test_metaphors_are_found(text):
    assert _evidence(text), text


@pytest.mark.parametrize("text", NEGATIVE)
def test_literal_statements_are_skipped(text):
    assert not _evidence(text), text


@pytest.mark.xfail(reason="known gap: same lexname on first sense (state/state)", strict=True)
@pytest.mark.parametrize("text", KNOWN_GAPS)
def test_known_gaps(text):
    assert _evidence(text), text

@pytest.mark.xfail(reason="NER labels rare proper nouns unreliably (Xanadu -> ORG)", strict=True)
@pytest.mark.parametrize("text", LIMITS)
def test_ner_limits(text):
    assert not _evidence(text), text