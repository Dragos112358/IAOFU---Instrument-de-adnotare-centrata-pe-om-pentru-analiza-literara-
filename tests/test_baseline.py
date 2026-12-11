import json

import pytest
import spacy

from ai.labels import EMOTIONS, THEMES
from baseline import annotator
from baseline.evaluation import _inline_document, _maximum_overlap_matches
from fusion import merge


@pytest.fixture(scope="module")
def configured_nlp():
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("Install en_core_web_sm to run spaCy pipeline tests")
    if "parser" not in nlp.pipe_names:
        pytest.skip("The English dependency parser is required")
    return nlp


@pytest.fixture
def use_nlp(monkeypatch, configured_nlp):
    monkeypatch.setattr(annotator, "_nlp", lambda: configured_nlp)


@pytest.fixture
def use_wordnet(use_nlp):
    if not annotator._wordnet_available():
        pytest.skip("Download WordNet with python3 -m nltk.downloader wordnet omw-1.4")


def test_curated_lexicon_covers_all_closed_labels_with_five_to_ten_lemmas():
    raw = json.loads(annotator.LEXICON_PATH.read_text(encoding="utf-8"))
    assert set(raw) == {"theme", "emotion"}
    assert set(raw["theme"]) == set(THEMES)
    assert set(raw["emotion"]) == set(EMOTIONS)
    assert all(5 <= len(set(terms)) <= 10 for labels in raw.values() for terms in labels.values())
    assert len(annotator._lexicon()) > 100


def test_preprocessing_keeps_stop_words_but_filters_lexical_pos(use_nlp):
    processed = annotator.preprocess("Time is not a thief.")
    words = {item["text"].lower(): item for item in processed["tokens"]}
    assert words["is"]["is_stop"] is True
    assert processed["stop_words_removed"] is False
    assert processed["dependency_parser"] is True
    assert all(item["pos"] in annotator.CONTENT_POS for item in processed["content_tokens"])


def test_copular_noun_metaphor_uses_exact_text_offsets(use_wordnet):
    text = "Time is a thief."
    annotations = annotator.annotate(text)["annotations"]
    candidate = next(item for item in annotations if item["category"] == "metaphor")
    assert candidate["evidence"] == text[candidate["start"]:candidate["end"]]
    assert "time" in candidate["label"] and "thief" in candidate["label"]
    assert candidate["confidence"] == annotator.METAPHOR_CONFIDENCE


def test_verbal_metaphor_pattern_covers_time_steals_youth(use_wordnet):
    text = "Time steals our youth."
    annotations = annotator.annotate(text)["annotations"]
    candidate = next(item for item in annotations if item["category"] == "metaphor")
    assert "steal" in candidate["label"]
    assert "youth" in candidate["evidence"].lower()


def test_unresolved_pronoun_subject_can_produce_a_review_candidate(use_wordnet):
    annotations = annotator.annotate("It steals our youth.")["annotations"]
    assert any(item["category"] == "metaphor" and item["label"].startswith("it steal") for item in annotations)


def test_adjectival_personification_pattern(use_wordnet):
    annotations = annotator.annotate("The sea was angry.")["annotations"]
    assert any(item["category"] == "metaphor" and "angry" in item["label"] for item in annotations)


def test_love_as_desire_and_negated_emotion_are_filtered(use_nlp):
    annotations = annotator.annotate("I would love a cup of tea, but I am not happy.")["annotations"]
    assert not any(item["category"] == "theme" and item["label"] == "love" for item in annotations)
    assert not any(item["category"] == "emotion" and item["label"] == "joy" for item in annotations)


def test_love_with_human_object_is_kept(use_nlp):
    annotations = annotator.annotate("I love you.")["annotations"]
    assert any(item["category"] == "theme" and item["label"] == "love" for item in annotations)


def test_sentence_initial_abstract_noun_tagged_propn_is_looked_up(use_nlp):
    annotations = annotator.annotate("Fear waited at the gate while the night covered the road.")["annotations"]
    assert any(
        item["category"] == "emotion" and item["label"] == "fear" and item["evidence"] == "Fear"
        for item in annotations
    )


def test_named_entity_is_not_looked_up_in_the_lexicon(use_nlp):
    annotations = annotator.annotate("Mr. Hope arrived in London.")["annotations"]
    assert not any(item["evidence"] == "Hope" for item in annotations)


def test_span_evaluation_matches_any_overlap_one_to_one():
    gold = [{"start": 0, "end": 10}, {"start": 20, "end": 28}]
    predictions = [{"start": 5, "end": 14}, {"start": 7, "end": 12}, {"start": 22, "end": 25}]
    assert _maximum_overlap_matches(gold, predictions) == 2


def test_inline_xml_converter_preserves_metaphor_character_offsets():
    import xml.etree.ElementTree as ET

    document = ET.fromstring('<document>Time is a <metaphor label="time is a thief">thief</metaphor>.</document>')
    record = _inline_document(document)
    gold = record["gold"][0]
    assert record["text"] == "Time is a thief."
    assert record["text"][gold["start"]:gold["end"]] == "thief"


def test_wordnet_filter_uses_context_selected_senses(monkeypatch):
    class Sense:
        def __init__(self, name, lexname):
            self._name = name
            self._lexname = lexname

        def name(self):
            return self._name

        def lexname(self):
            return self._lexname

        def path_similarity(self, other):
            return 0.0

    class Token:
        ent_type_ = ""

        def __init__(self, lemma):
            self.lemma_ = lemma

    senses = {
        "time": Sense("time.n.01", "noun.time"),
        "thief": Sense("thief.n.01", "noun.person"),
    }
    monkeypatch.setattr(annotator, "_wordnet_available", lambda: True)
    monkeypatch.setattr(annotator, "_sense_for", lambda token: senses[token.lemma_])
    is_distinct, explanation = annotator._wordnet_contrast(Token("time"), Token("thief"))
    assert is_distinct is True
    assert "context sense time.n.01" in explanation


def test_fusion_marks_overlapping_baseline_support():
    groq = [{"category": "emotion", "label": "joy", "start": 3, "end": 7, "confidence": 0.6, "source": "groq"}]
    baseline = [{"category": "emotion", "label": "joy", "start": 5, "end": 7, "confidence": 0.4, "source": "lexicon_baseline"}]
    result = merge(groq, baseline)
    assert len(result) == 1
    assert result[0]["source"] == "groq+baseline"
    assert result[0]["confidence"] == pytest.approx(0.75)


def test_evaluator_reports_span_metrics_and_label_scores(monkeypatch):
    from baseline import evaluation

    monkeypatch.setattr(evaluation, "annotate_many", lambda texts: [{"annotations": [
        {"category": "theme", "label": "love"},
        {"category": "metaphor", "label": "time steal youth", "start": 0, "end": 10},
    ]}])
    report = evaluation.evaluate([{
        "text": "Time steals youth",
        "gold": [
            {"category": "theme", "label": "love"},
            {"category": "metaphor", "label": "stealing time", "start": 5, "end": 12},
        ],
    }])
    assert report["by_category"]["theme"]["f1"] == 1.0
    assert report["by_category"]["metaphor"]["f1"] == 1.0
    assert report["by_label"]["theme/love"]["f1"] == 1.0
