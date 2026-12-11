"""Local stem-based NLP pipeline for themes, emotions, and metaphor candidates.

The pipeline stems English lemmas, selects sentence/poetry-line passages with
lexicon evidence, and assigns theme/emotion labels with context rules. WordNet
dependency patterns add metaphor candidates for human review.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import spacy
from nltk.corpus import wordnet
from nltk.stem import PorterStemmer
from nltk.wsd import lesk

from ai.labels import EMOTIONS, THEMES

LEXICON_PATH = Path(__file__).with_name("lexicon_en.json")
METAPHOR_DATABASE_PATH = Path(__file__).with_name("metaphor_lexicon_en.json")
STEMMER = PorterStemmer()
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}
BASELINE_CONFIDENCE = 0.4
METAPHOR_CONFIDENCE = 0.25
CONTEXT_THRESHOLD = 0.3
NEGATORS = {"not", "n't", "never", "no", "neither", "nor", "cannot", "without"}
COPULAR_LEMMAS = {"be", "become", "seem", "remain", "turn", "grow", "feel", "look", "sound"}

# These are context signals, not additional labels. They reduce ambiguous
# matches such as "class" in "first-class seat" and "love" in "love some tea".
CONTEXT_CUES: dict[tuple[str, str], set[str]] = {
    ("theme", "loneliness"): {"alone", "lonely", "solitude", "isolated", "abandoned", "empty", "separate"},
    ("theme", "love"): {"beloved", "heart", "romance", "kiss", "affection", "together", "passion", "devotion", "dear"},
    ("theme", "death"): {"funeral", "grave", "bury", "mortal", "perish", "corpse", "dead", "die", "death"},
    ("theme", "freedom"): {"chain", "escape", "prison", "liberty", "liberate", "oppression", "captive", "free", "finally", "last"},
    ("theme", "time"): {"past", "future", "hour", "day", "year", "eternity", "moment", "age"},
    ("theme", "nature"): {"forest", "river", "tree", "flower", "ocean", "mountain", "earth", "wind", "nature"},
    ("theme", "war"): {"battle", "soldier", "weapon", "enemy", "fight", "army", "wound", "conflict"},
    ("theme", "identity"): {"self", "name", "belong", "stranger", "mirror", "who", "person", "become"},
    ("theme", "memory"): {"remember", "recall", "forget", "reminisce", "past", "childhood", "recollection"},
    ("theme", "faith"): {"believe", "prayer", "pray", "god", "religion", "sacred", "soul", "holy"},
    ("theme", "family"): {"mother", "father", "child", "parent", "kin", "brother", "sister", "home"},
    ("theme", "beauty"): {"beautiful", "beauty", "grace", "lovely", "gorgeous", "radiant", "flower", "bloom"},
    ("theme", "justice"): {"justice", "judge", "law", "right", "fair", "equality", "punish", "wrong", "court"},
    ("theme", "growth"): {"grow", "growth", "mature", "develop", "transform", "blossom", "change", "become", "flower", "plant", "seed", "personal"},
    ("theme", "marriage"): {"marry", "wedding", "bride", "groom", "spouse", "husband", "wife", "vow"},
    ("theme", "wealth"): {"wealth", "rich", "fortune", "gold", "treasure", "poverty", "poor", "money"},
    ("theme", "social class"): {"class", "caste", "noble", "peasant", "servant", "aristocrat", "rank", "privilege", "poor", "rich", "hierarchy"},
    ("emotion", "joy"): {"joy", "happy", "delight", "smile", "laugh", "cheerful", "rejoice", "pleased"},
    ("emotion", "sadness"): {"sad", "sorrow", "weep", "cry", "grief", "mourn", "melancholy", "loss"},
    ("emotion", "fear"): {"fear", "afraid", "terror", "dread", "tremble", "fright", "panic", "anxious"},
    ("emotion", "anger"): {"anger", "rage", "furious", "wrath", "hate", "angry", "resent", "fury"},
    ("emotion", "trust"): {"trust", "confidence", "rely", "loyal", "loyalty", "faithful", "depend", "safe"},
    ("emotion", "surprise"): {"surprise", "astonish", "amaze", "wonder", "startle", "shock", "unexpected", "marvel"},
    ("emotion", "disgust"): {"disgust", "repulse", "nauseate", "revolt", "loathe", "vile", "gross", "sicken"},
    ("emotion", "anticipation"): {"anticipate", "expect", "await", "hope", "eager", "predict", "foresee", "prepare"},
}

AMBIGUOUS_LEMMAS = {
    ("theme", "nature"): {"nature"},
    ("theme", "social class"): {"class", "rank"},
    ("theme", "justice"): {"right", "fair"},
    ("theme", "freedom"): {"free"},
    ("theme", "growth"): {"grow"},
}
REQUIRES_CONTEXT = {
    ("theme", "nature"),
    ("theme", "social class"),
    ("theme", "justice"),
    ("theme", "freedom"),
    ("theme", "growth"),
}
NONHUMAN_OBJECTS = {
    "book", "car", "coffee", "cup", "food", "job", "meal", "money", "music",
    "place", "song", "tea", "weather", "wine",
}

ABSTRACT_NOUNS = {
    "ambition", "anger", "anxiety", "beauty", "courage", "death", "debt", "desire",
    "despair", "destiny", "dream", "faith", "fear", "freedom", "future", "grief", "guilt",
    "happiness", "heart", "history", "hope", "idea", "identity", "joy", "justice", "life",
    "loss", "love", "memory", "mind", "night", "pain", "past", "peace", "pride", "regret",
    "shame", "silence", "smile", "sorrow", "soul", "spirit", "suffering", "thought", "time",
    "trouble", "truth", "war", "wealth", "will", "winter", "youth",
}
METAPHOR_VERBS = {
    "absorb", "attack", "awaken", "battle", "breathe", "bridge", "break", "build", "burn",
    "bury", "carry", "choke", "cloud", "consume", "crush", "devour", "dance", "die", "drown",
    "eat", "embrace", "feed", "fight", "fly", "flow", "forge", "freeze", "fuel", "grip",
    "haunt", "heal", "hold", "ignite", "imprison", "kill", "lead", "lose", "melt", "nurse",
    "open", "paint", "pass", "plant", "poison", "rise", "run", "rescue", "ride", "scream",
    "shape", "shatter", "shine", "sing", "sleep", "steal", "swallow", "trap", "wake", "wear",
    "whisper", "weep", "wound",
}
PERSONIFICATION_VERBS = {
    "argue", "breathe", "complain", "dance", "dream", "fear", "forget", "laugh", "mourn",
    "refuse", "remember", "scream", "sing", "sleep", "smile", "speak", "wait", "wake",
    "want", "weep", "whisper", "wish",
}
METAPHOR_ADJECTIVES = {
    "ancient", "angry", "afraid", "bare", "bitter", "blind", "broken", "bright", "burning",
    "calm", "cold", "cruel", "dark", "deep", "empty", "fierce", "frozen", "golden",
    "happy", "heavy", "hungry", "jealous", "kind", "living", "lonely", "mute", "restless",
    "sad", "sharp", "silent", "soft", "sweet", "tender", "thick", "tired", "warm", "weary",
    "wild", "wounded",
}
PERSONIFICATION_ADJECTIVES = {"afraid", "angry", "hungry", "jealous", "lonely", "sad", "happy", "tired", "kind", "cruel", "restless", "weary"}
ABSTRACT_ADJECTIVE_PAIRS = {
    "bitter": {"truth", "memory", "lesson", "end"},
    "blind": {"love", "justice", "faith"},
    "broken": {"heart", "promise", "spirit", "dream"},
    "bright": {"future", "idea", "hope", "prospect"},
    "cold": {"heart", "welcome", "silence", "fear"},
    "dark": {"thought", "secret", "future", "soul", "mood"},
    "deep": {"thought", "silence", "truth", "love", "wound"},
    "empty": {"life", "heart", "soul", "silence"},
    "frozen": {"fear", "time", "smile", "heart"},
    "golden": {"silence", "memory", "age", "opportunity", "heart"},
    "heavy": {"heart", "silence", "burden", "grief", "thought"},
    "sharp": {"pain", "truth", "memory", "silence", "wit"},
    "soft": {"heart", "light", "answer"},
    "warm": {"welcome", "smile", "heart", "memory"},
    "burning": {"desire", "ambition", "anger", "shame"},
    "fierce": {"love", "hope", "loyalty", "joy"},
    "restless": {"mind", "memory", "sea", "night"},
    "silent": {"grief", "anger", "prayer", "protest"},
    "sweet": {"memory", "revenge", "sorrow", "victory"},
    "tender": {"light", "memory", "hope", "silence"},
    "wild": {"hope", "dream", "desire", "imagination"},
}
METAPHOR_SOURCE_NOUNS = {
    "abyss", "anchor", "angel", "armor", "battle", "bat", "bee", "bird", "blade", "bomb",
    "bridge", "burden", "butterfly", "cage", "candle", "canvas", "chain", "clock", "coal",
    "cocoon", "compass", "crown", "desert", "devil", "eel", "feather", "fire", "flame", "flood",
    "flower", "fountain", "garden", "ghost", "grave", "hare", "hammer", "ice", "iceberg", "jail",
    "journey", "jungle", "key", "labyrinth", "lion", "machine", "mask", "mirror", "mole", "moon",
    "monster", "moth", "mountain", "mouse", "ocean", "owl", "ox", "path", "phoenix", "prison",
    "ray", "river", "road", "rock", "root", "rope", "sail", "sea", "seed", "serpent", "shadow",
    "shield", "ship", "skeleton", "snake", "snow", "star", "storm", "stone", "sun", "sword", "thief",
    "tide", "tiger", "train", "tree", "tunnel", "volcano", "wall", "web", "weapon", "wheel",
    "wilderness", "wind", "wolf", "world",
}
ABSTRACT_OBJECT_VERBS = {
    "battle", "break", "build", "bury", "carry", "choke", "consume", "crush", "drown", "feed",
    "forge", "fuel", "grip", "haunt", "hold", "ignite", "kill", "lose", "nurse", "open", "paint",
    "plant", "poison", "shape", "shatter", "steal", "swallow", "trap", "wear", "wound",
}


def _load_metaphor_database() -> dict[str, object]:
    """Load curated source/target pairs and rule vocabulary for local metaphors."""
    raw = json.loads(METAPHOR_DATABASE_PATH.read_text(encoding="utf-8"))
    required = {
        "abstract_targets", "source_nouns", "conceptual_pairs", "figurative_verbs",
        "abstract_object_verbs", "personification_verbs", "metaphorical_adjectives",
        "personification_adjectives", "abstract_adjective_pairs",
    }
    if set(raw) != required:
        raise ValueError(f"Metaphor database keys must be {sorted(required)}.")

    def terms(value) -> set[str]:
        return {str(item).strip().lower() for item in value if str(item).strip()}

    conceptual_pairs = {
        str(target).strip().lower(): terms(sources)
        for target, sources in raw["conceptual_pairs"].items()
    }
    source_nouns = terms(raw["source_nouns"])
    abstract_targets = terms(raw["abstract_targets"])
    for target, sources in conceptual_pairs.items():
        abstract_targets.add(target)
        source_nouns.update(sources)
    adjective_pairs = {
        str(adjective).strip().lower(): terms(targets)
        for adjective, targets in raw["abstract_adjective_pairs"].items()
    }
    return {
        "abstract_targets": abstract_targets,
        "source_nouns": source_nouns,
        "conceptual_pairs": conceptual_pairs,
        "figurative_verbs": terms(raw["figurative_verbs"]),
        "abstract_object_verbs": terms(raw["abstract_object_verbs"]),
        "personification_verbs": terms(raw["personification_verbs"]),
        "metaphorical_adjectives": terms(raw["metaphorical_adjectives"]),
        "personification_adjectives": terms(raw["personification_adjectives"]),
        "abstract_adjective_pairs": adjective_pairs,
    }


METAPHOR_DATABASE = _load_metaphor_database()
ABSTRACT_NOUNS.update(METAPHOR_DATABASE["abstract_targets"])
METAPHOR_SOURCE_NOUNS.update(METAPHOR_DATABASE["source_nouns"])
METAPHOR_VERBS.update(METAPHOR_DATABASE["figurative_verbs"])
ABSTRACT_OBJECT_VERBS.update(METAPHOR_DATABASE["abstract_object_verbs"])
PERSONIFICATION_VERBS.update(METAPHOR_DATABASE["personification_verbs"])
METAPHOR_ADJECTIVES.update(METAPHOR_DATABASE["metaphorical_adjectives"])
PERSONIFICATION_ADJECTIVES.update(METAPHOR_DATABASE["personification_adjectives"])
for _adjective, _targets in METAPHOR_DATABASE["abstract_adjective_pairs"].items():
    ABSTRACT_ADJECTIVE_PAIRS.setdefault(_adjective, set()).update(_targets)
CONCEPTUAL_METAPHOR_PAIRS = METAPHOR_DATABASE["conceptual_pairs"]


@lru_cache(maxsize=1)
def _nlp():
    """Load spaCy with the dependency parser enabled (and NER for named entities)."""
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError as exc:
        raise RuntimeError(
            "The spaCy English model is missing. Install it with "
            "`python3 -m spacy download en_core_web_sm`."
        ) from exc
    if "parser" not in nlp.pipe_names:
        raise RuntimeError("The en_core_web_sm dependency parser is required by the metaphor detector.")
    return nlp


@lru_cache(maxsize=1)
def _wordnet_available() -> bool:
    try:
        wordnet.ensure_loaded()
        return True
    except LookupError:
        return False


@lru_cache(maxsize=1)
def _lexicon() -> dict[str, list[tuple[str, str]]]:
    """Load and validate the curated lemma list against the closed label sets."""
    raw = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    expected = {"theme": set(THEMES), "emotion": set(EMOTIONS)}
    if set(raw) != set(expected):
        raise ValueError(f"Lexicon categories must be {sorted(expected)}.")

    index: dict[str, list[tuple[str, str]]] = {}
    for category, labels in raw.items():
        if set(labels) != expected[category]:
            missing = expected[category] - set(labels)
            extra = set(labels) - expected[category]
            raise ValueError(f"Invalid {category} labels; missing={sorted(missing)}, extra={sorted(extra)}.")
        for label, lemmas in labels.items():
            normalized = {str(lemma).strip().lower() for lemma in lemmas if str(lemma).strip()}
            if not 5 <= len(normalized) <= 10:
                raise ValueError(f"{category}/{label} must have 5–10 distinct lemmas; got {len(normalized)}.")
            for lemma in normalized:
                index.setdefault(lemma, []).append((category, label))
    return index


@lru_cache(maxsize=1)
def _stemmed_lexicon() -> dict[str, list[tuple[str, str, str]]]:
    """Index curated lemmas by Porter stem for morphology-tolerant matching."""
    index: dict[str, list[tuple[str, str, str]]] = {}
    for lemma, labels in _lexicon().items():
        index.setdefault(STEMMER.stem(lemma), []).extend(
            (category, label, lemma) for category, label in labels
        )
    return index


def _lexicon_matches(lemma: str) -> list[tuple[str, str, str]]:
    """Return unique label matches for a lemma's stem, preferring exact forms."""
    normalized = lemma.lower()
    matches = _stemmed_lexicon().get(STEMMER.stem(normalized), [])
    ordered = sorted(matches, key=lambda match: (match[2] != normalized, match[0], match[1], match[2]))
    unique: dict[tuple[str, str], tuple[str, str, str]] = {}
    for category, label, lexeme in ordered:
        unique.setdefault((category, label), (category, label, lexeme))
    return list(unique.values())


def _token_data(token) -> dict[str, object]:
    return {
        "text": token.text,
        "lemma": token.lemma_.lower(),
        "stem": STEMMER.stem(token.lemma_.lower()),
        "pos": token.pos_,
        "tag": token.tag_,
        "dependency": token.dep_,
        "start": token.idx,
        "end": token.idx + len(token.text),
        "is_stop": token.is_stop,
    }


def preprocess(text: str) -> dict[str, object]:
    """Return spaCy tokens, POS tags, lemmas, Porter stems and dependencies.

    All words remain in the parsed document. Only lexical lookup is restricted
    to NOUN/VERB/ADJ/ADV, plus PROPN tokens that are not named entities (see
    _is_lexical_token). Stop words are deliberately not removed.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    nlp = _nlp()
    doc = nlp(text)
    tokens = [_token_data(token) for token in doc if not token.is_space]
    content = [item for item in tokens if item["pos"] in CONTENT_POS and item["text"] not in {".", ",", ";", ":", "!", "?"}]
    return {
        "text": text,
        "tokens": tokens,
        "content_tokens": content,
        "stop_words_removed": False,
        "dependency_parser": "parser" in nlp.pipe_names,
    }


def _is_lexical_token(token) -> bool:
    """Return whether a token may be looked up in the theme/emotion lexicon.

    en_core_web_sm often tags a capitalised abstract noun at the start of a
    sentence ("Hope is a small flame", "Fear waited at the gate") as PROPN.
    Such a token is looked up too, unless spaCy marks it as a named entity,
    so names such as "Grace Kelly" or "Mr. Hope" stay excluded.
    """
    if token.is_punct or token.is_space:
        return False
    if token.pos_ in CONTENT_POS:
        return True
    return token.pos_ == "PROPN" and not token.ent_type_


def _context_words(token) -> set[str]:
    # Keep every token in context; this is not a stop-word-removal step.
    return {item.lemma_.lower() for item in token.sent if not item.is_punct and not item.is_space}


def _is_negated(token) -> bool:
    for child in token.children:
        if child.dep_ == "neg" or child.lower_ in NEGATORS:
            if child.lower_ == "not" and any(
                following.lower_ == "only" for following in token.doc[child.i + 1:token.i]
            ):
                continue
            return True
    left = max(token.sent.start, token.i - 3)
    prefix = list(token.doc[left:token.i])
    for index, item in enumerate(prefix):
        if item.lower_ not in NEGATORS:
            continue
        if item.lower_ == "not" and any(following.lower_ == "only" for following in prefix[index + 1:]):
            continue
        return True
    return False


def _is_animate(token) -> bool:
    if token.pos_ == "PRON" and token.lower_ in {"i", "me", "we", "us", "you", "he", "him", "she", "her", "they", "them"}:
        return True
    if getattr(token, "ent_type_", "") == "PERSON":
        return True
    if token.lemma_.lower() in NONHUMAN_OBJECTS:
        return False
    if not _wordnet_available():
        return False
    try:
        senses = wordnet.synsets(token.lemma_.lower(), pos=wordnet.NOUN)
        return any(sense.lexname() == "noun.person" for sense in senses[:5])
    except LookupError:
        return False


def _context_score(
    token,
    category: str,
    label: str,
    context_words: set[str] | None = None,
) -> tuple[float, set[str]]:
    cues = CONTEXT_CUES.get((category, label), set())
    words = context_words if context_words is not None else _context_words(token)
    hits = words.intersection(cues) - {token.lemma_.lower()}
    ambiguous = token.lemma_.lower() in AMBIGUOUS_LEMMAS.get((category, label), set())
    base = 0.15 if ambiguous or (category, label) in REQUIRES_CONTEXT else 0.4
    score = min(1.0, base + min(0.6, 0.28 * len(hits)))

    if category == "theme" and label == "love" and token.pos_ == "VERB":
        objects = [child for child in token.children if child.dep_ in {"dobj", "obj", "iobj"}]
        if objects:
            if any(_is_animate(obj) for obj in objects):
                score = max(score, 0.62)
            elif not hits:
                # "I would love a cup of tea" is a request/desire, not a love theme.
                score = min(score, CONTEXT_THRESHOLD - 0.01)
        elif not hits:
            score = min(score, CONTEXT_THRESHOLD - 0.01)

    if _is_negated(token):
        return 0.0, hits
    return score, hits


def _extract_candidate_passages(doc) -> list[dict[str, object]]:
    """Select sentence/poetry-line spans containing a lexicon-matching stem."""
    index = _stemmed_lexicon()
    passages: list[dict[str, object]] = []
    for sentence in doc.sents:
        cursor = 0
        lines = sentence.text.splitlines(keepends=True) or [sentence.text]
        for line in lines:
            content = line.rstrip("\r\n")
            trimmed = content.strip()
            if trimmed:
                leading = len(content) - len(content.lstrip())
                start = sentence.start_char + cursor + leading
                end = start + len(trimmed)
                stems = {
                    STEMMER.stem(token.lemma_.lower())
                    for token in sentence
                    if start <= token.idx < end
                    and _is_lexical_token(token)
                    and STEMMER.stem(token.lemma_.lower()) in index
                }
                if stems:
                    passages.append({
                        "start": start,
                        "end": end,
                        "text": doc.text[start:end],
                        "trigger_stems": sorted(stems),
                    })
            cursor += len(line)

    # Keep adjacent poetry lines together as one readable passage while
    # leaving stanza breaks intact.
    merged: list[dict[str, object]] = []
    for passage in passages:
        if merged:
            previous = merged[-1]
            gap = doc.text[int(previous["end"]):int(passage["start"])]
            if not gap.strip() and gap.count("\n") <= 1:
                previous["end"] = passage["end"]
                previous["text"] = doc.text[int(previous["start"]):int(previous["end"])]
                previous["trigger_stems"] = sorted(
                    set(previous["trigger_stems"]) | set(passage["trigger_stems"])
                )
                continue
        merged.append(dict(passage))
    return merged


def _lexical_annotations(doc, passages: list[dict[str, object]]) -> list[dict[str, object]]:
    """Classify candidate passages with stemmed lexicon and context rules."""
    found: list[dict[str, object]] = []
    for passage in passages:
        start, end = int(passage["start"]), int(passage["end"])
        context_words = {
            token.lemma_.lower()
            for token in doc
            if start <= token.idx < end and not token.is_punct and not token.is_space
        }
        for token in doc:
            if not (start <= token.idx < end):
                continue
            if not _is_lexical_token(token):
                continue
            lemma = token.lemma_.lower()
            stem = STEMMER.stem(lemma)
            for category, label, lexeme in _lexicon_matches(lemma):
                score, cues = _context_score(token, category, label, context_words)
                if score < CONTEXT_THRESHOLD:
                    continue
                cue_note = f" Context support: {', '.join(sorted(cues))}." if cues else ""
                if lemma == lexeme:
                    match_note = f'The lemma "{lemma}" exactly matches the curated {label} lexicon.'
                else:
                    match_note = f'The stem "{stem}" matches the curated lexicon entry "{lexeme}" for {label}.'
                found.append({
                    "category": category,
                    "label": label,
                    "start": token.idx,
                    "end": token.idx + len(token.text),
                    "evidence": token.text,
                    "explanation": f"{match_note}{cue_note}",
                    "confidence": BASELINE_CONFIDENCE,
                    "context_score": round(score, 3),
                    "status": "pending",
                    "source": "stem_lexicon_baseline",
                    "matched_stem": stem,
                    "matched_lexeme": lexeme,
                })
    return found


def _classify_candidate_passages(
    passages: list[dict[str, object]],
    annotations: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Summarize supported theme and emotion labels for each extracted span."""
    classified: list[dict[str, object]] = []
    for passage in passages:
        start, end = int(passage["start"]), int(passage["end"])
        matches = [
            item for item in annotations
            if start <= int(item["start"]) and int(item["end"]) <= end
            and item["category"] in {"theme", "emotion"}
        ]
        categories: dict[str, dict[str, dict[tuple[int, int], str]]] = {
            "theme": {}, "emotion": {},
        }
        for item in matches:
            key = (int(item["start"]), int(item["end"]))
            categories[str(item["category"])].setdefault(str(item["label"]), {})[key] = str(item["evidence"])

        def summarize(category: str) -> list[dict[str, object]]:
            return [
                {
                    "label": label,
                    "support_count": len(evidence),
                    "evidence": list(evidence.values()),
                }
                for label, evidence in sorted(categories[category].items())
            ]

        themes, emotions = summarize("theme"), summarize("emotion")
        if not themes and not emotions:
            continue
        classified.append({
            **passage,
            "themes": themes,
            "emotions": emotions,
        })
    return classified


def _wordnet_pos(pos: str):
    return {"NOUN": wordnet.NOUN, "PROPN": wordnet.NOUN, "VERB": wordnet.VERB, "ADJ": wordnet.ADJ}.get(pos)


def _sense_for(token):
    pos = _wordnet_pos(token.pos_)
    if pos is None or not _wordnet_available():
        return None
    context = [item.lemma_.lower() for item in token.sent if not item.is_punct and not item.is_space]
    try:
        return lesk(context, token.lemma_.lower(), pos=pos)
    except LookupError:
        return None


def _semantically_distinct(first, second) -> bool:
    if first.lexname() == second.lexname():
        return False
    try:
        similarity = first.path_similarity(second)
    except (AttributeError, LookupError):
        similarity = None
    return similarity is None or similarity <= 0.2


def _wordnet_contrast(first, second) -> tuple[bool, str]:
    """Compare context-selected senses, then all senses instead of sense #1."""
    if not _wordnet_available():
        return False, "WordNet corpus unavailable"
    first_entity, second_entity = _entity_domain(first), _entity_domain(second)
    if first_entity or second_entity:
        try:
            first_domains = {sense.lexname() for sense in wordnet.synsets(first.lemma_.lower(), pos=wordnet.NOUN)}
            second_domains = {sense.lexname() for sense in wordnet.synsets(second.lemma_.lower(), pos=wordnet.NOUN)}
        except LookupError:
            first_domains, second_domains = set(), set()
        if first_entity:
            first_domains = {first_entity}
        if second_entity:
            second_domains = {second_entity}
        if first_domains and second_domains:
            shared = first_domains.intersection(second_domains)
            if not shared:
                return True, f"named-entity semantic domains {sorted(first_domains)} / {sorted(second_domains)}"
    first_sense, second_sense = _sense_for(first), _sense_for(second)
    try:
        first_senses = [first_sense] if first_sense else wordnet.synsets(first.lemma_.lower(), pos=wordnet.NOUN)
        second_senses = [second_sense] if second_sense else wordnet.synsets(second.lemma_.lower(), pos=wordnet.NOUN)
    except LookupError:
        return False, "WordNet corpus unavailable"
    if not first_senses or not second_senses:
        return False, "WordNet has no noun senses for one of the words"
    pairs = [(a, b) for a in first_senses[:8] for b in second_senses[:8]]
    distinct_count = sum(_semantically_distinct(a, b) for a, b in pairs)
    ratio = distinct_count / len(pairs)
    first_description = f"context sense {first_sense.name()}" if first_sense else "all senses"
    second_description = f"context sense {second_sense.name()}" if second_sense else "all senses"
    return ratio >= 0.5, f"{first_description} / {second_description}; contrast={ratio:.2f} across {len(pairs)} sense pairs"


def _entity_domain(token) -> str | None:
    return {
        "PERSON": "noun.person",
        "ORG": "noun.group",
        "GPE": "noun.location",
        "LOC": "noun.location",
        "FAC": "noun.artifact",
        "DATE": "noun.time",
        "TIME": "noun.time",
    }.get(getattr(token, "ent_type_", ""))


def _is_adjectival_metaphor(subject, adjective) -> bool:
    lemma = adjective.lemma_.lower()
    if _is_human(subject):
        return False
    if lemma in PERSONIFICATION_ADJECTIVES:
        return True
    if subject.lemma_.lower() in ABSTRACT_ADJECTIVE_PAIRS.get(lemma, set()):
        return True
    abstract_property_adjectives = {
        "ancient", "bare", "bitter", "blind", "bright", "broken", "burning", "calm", "dark",
        "deep", "empty", "fierce", "frozen", "golden", "heavy", "living", "mute", "restless",
        "sharp", "silent", "soft", "sweet", "tender", "thick", "warm", "wild", "wounded",
    }
    return _is_abstract(subject) and lemma in abstract_property_adjectives


def _is_human(token) -> bool:
    if token.pos_ == "PRON":
        return token.lower_ in {"i", "me", "we", "us", "you", "he", "him", "she", "her", "they", "them"}
    if _entity_domain(token) == "noun.person":
        return True
    if not _wordnet_available():
        return token.lemma_.lower() in {"man", "woman", "person", "boy", "girl", "child", "people"}
    try:
        return any(s.lexname() == "noun.person" for s in wordnet.synsets(token.lemma_.lower(), pos=wordnet.NOUN)[:5])
    except LookupError:
        return False


def _is_abstract(token) -> bool:
    if token.lemma_.lower() in ABSTRACT_NOUNS:
        return True
    if _entity_domain(token) is not None:
        return _entity_domain(token) in {"noun.time", "noun.group"}
    if not _wordnet_available():
        return False
    try:
        senses = wordnet.synsets(token.lemma_.lower(), pos=wordnet.NOUN)
        abstract_domains = {"noun.cognition", "noun.communication", "noun.feeling", "noun.state", "noun.time", "noun.event", "noun.attribute"}
        return any(sense.lexname() in abstract_domains for sense in senses[:5])
    except LookupError:
        return False


def _subjects(clause):
    return [child for child in clause.children if child.dep_ in {"nsubj", "nsubjpass", "csubj"}]


def _resolve_pronoun(subject):
    if subject.pos_ != "PRON" or subject.lower_ not in {"it", "this", "that", "they", "he", "she"}:
        return subject
    candidates = [
        token for token in subject.doc[:subject.i]
        if token.pos_ in {"NOUN", "PROPN"}
        and token.sent == subject.sent
        and token.dep_ in {"nsubj", "nsubjpass", "dobj", "obj", "pobj", "attr", "appos"}
    ]
    return candidates[-1] if candidates else subject


def _predicate_tokens(link) -> tuple[object | None, list[object]]:
    """Return (clause root, predicate complements) for a copular/linking verb."""
    if link.dep_ == "cop":
        root = link.head
        return root, [root]
    complements = [child for child in link.children if child.dep_ in {"attr", "acomp", "oprd", "xcomp"}]
    for prep in (
        child for child in link.children
        if child.dep_ == "prep" and (
            child.lemma_ == "like"
            or (link.lemma_.lower() in {"become", "grow", "turn"} and child.lemma_ in {"to", "into"})
        )
    ):
        complements.extend(child for child in prep.children if child.dep_ == "pobj")
    if complements:
        return link, complements
    if link.head is not link and link.head.pos_ in {"NOUN", "PROPN", "ADJ"}:
        return link.head, [link.head]
    return link, []


def _make_metaphor(doc, start_token, end_token, label: str, explanation: str) -> dict[str, object]:
    start = start_token.left_edge.idx
    final = end_token.right_edge
    end = final.idx + len(final.text)
    return {
        "category": "metaphor",
        "label": label,
        "start": start,
        "end": end,
        "evidence": doc.text[start:end],
        "explanation": explanation,
        "confidence": METAPHOR_CONFIDENCE,
        "status": "pending",
        "source": "wordnet_rule_baseline",
    }


def _copular_candidates(doc) -> list[dict[str, object]]:
    """Detect noun and adjective metaphors around copular/linking predicates."""
    found: list[dict[str, object]] = []
    seen: set[tuple[int, int, str]] = set()
    for link in doc:
        if link.lemma_.lower() not in COPULAR_LEMMAS:
            continue
        clause, predicates = _predicate_tokens(link)
        subjects = _subjects(clause)
        if not subjects:
            subjects = _subjects(link)
        for raw_subject in subjects:
            if raw_subject.pos_ not in {"NOUN", "PROPN", "PRON"}:
                continue
            subject = _resolve_pronoun(raw_subject)
            for predicate in predicates:
                if predicate.pos_ in {"NOUN", "PROPN"}:
                    distinct, reason = _wordnet_contrast(subject, predicate)
                    curated_pair = predicate.lemma_.lower() in CONCEPTUAL_METAPHOR_PAIRS.get(
                        subject.lemma_.lower(), set()
                    )
                    lexical_source_match = (
                        predicate.lemma_.lower() in METAPHOR_SOURCE_NOUNS
                        and (_is_abstract(subject) or _entity_domain(subject) is not None)
                    )
                    if distinct or lexical_source_match or curated_pair:
                        label = f"{subject.lemma_.lower()} is {predicate.lemma_.lower()}"
                        if distinct:
                            basis = reason
                        elif curated_pair:
                            basis = "curated conceptual target/source pair"
                        else:
                            basis = "known concrete source noun paired with an abstract or named-entity target"
                        explanation = f"Copular noun-domain contrast ({basis}); candidate for human review."
                    elif raw_subject.pos_ == "PRON" and predicate.lemma_.lower() in METAPHOR_SOURCE_NOUNS:
                        label = f"{raw_subject.lemma_.lower()} is {predicate.lemma_.lower()}"
                        explanation = "Unresolved pronoun is linked to a source-domain noun; candidate for human review."
                    else:
                        continue
                elif predicate.pos_ == "ADJ":
                    adjective = predicate.lemma_.lower()
                    if adjective not in METAPHOR_ADJECTIVES or not _is_adjectival_metaphor(subject, predicate):
                        continue
                    label = f"{subject.lemma_.lower()} is {adjective}"
                    explanation = "Adjective normally describing a human or physical property is applied to a non-human subject; candidate for human review."
                else:
                    continue

                candidate = _make_metaphor(doc, raw_subject, predicate, label, explanation)
                key = (candidate["start"], candidate["end"], candidate["label"])
                if key not in seen:
                    seen.add(key)
                    found.append(candidate)
    return found


def _verbal_candidates(doc) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for verb in doc:
        lemma = verb.lemma_.lower()
        if verb.pos_ != "VERB" or lemma not in METAPHOR_VERBS:
            continue
        subjects = _subjects(verb)
        if not subjects:
            continue
        raw_subject = subjects[0]
        if raw_subject.pos_ not in {"NOUN", "PROPN", "PRON"}:
            continue
        subject = _resolve_pronoun(raw_subject)
        objects = [child for child in verb.children if child.dep_ in {"dobj", "obj", "dative", "attr", "oprd"}]
        for prep in (child for child in verb.children if child.dep_ in {"prep", "agent"}):
            objects.extend(child for child in prep.children if child.dep_ == "pobj")
        abstract_objects = [item for item in objects if item.pos_ in {"NOUN", "PROPN"} and _is_abstract(item)]
        object_token = (abstract_objects or objects or [None])[0]
        is_nonhuman = not _is_human(subject)
        abstract_subject = _is_abstract(subject)
        figurative_nonhuman_use = is_nonhuman and (
            abstract_subject or lemma in PERSONIFICATION_VERBS or bool(abstract_objects)
        )
        figurative_abstract_object = (
            _is_human(subject)
            and bool(abstract_objects)
            and lemma in ABSTRACT_OBJECT_VERBS
        )
        unresolved_pronoun = (
            subject.i == raw_subject.i
            and raw_subject.pos_ == "PRON"
            and raw_subject.lower_ in {"it", "this", "that"}
            and (
                lemma in PERSONIFICATION_VERBS
                or (object_token is not None and object_token.lemma_.lower() in ABSTRACT_NOUNS)
            )
        )
        if not (figurative_nonhuman_use or figurative_abstract_object) and not unresolved_pronoun:
            continue
        end_token = object_token or verb
        label = f"{subject.lemma_.lower()} {lemma}"
        if object_token is not None:
            label += f" {object_token.lemma_.lower()}"
        explanation = (
            "Unresolved pronoun is paired with a personifying predicate or abstract object; candidate for human review."
            if unresolved_pronoun
            else "Figurative-use verb links an abstract subject/object or a non-human subject; candidate for human review."
        )
        candidate = _make_metaphor(doc, subject, end_token, label, explanation)
        found.append(candidate)
    return found


def _adjectival_candidates(doc) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for adjective in doc:
        if adjective.pos_ != "ADJ" or adjective.lemma_.lower() not in METAPHOR_ADJECTIVES:
            continue
        if adjective.dep_ != "amod" or adjective.head.pos_ not in {"NOUN", "PROPN"}:
            continue
        subject = adjective.head
        if not _is_adjectival_metaphor(subject, adjective):
            continue
        label = f"{subject.lemma_.lower()} is {adjective.lemma_.lower()}"
        explanation = "Metaphorical adjective modifier applied to a non-human noun; candidate for human review."
        found.append(_make_metaphor(doc, adjective, subject, label, explanation))
    return found


def _nominal_candidates(doc) -> list[dict[str, object]]:
    """Find source-domain nouns modifying or linked to an abstract target noun."""
    found: list[dict[str, object]] = []
    seen: set[tuple[int, int, str]] = set()

    def add(target, source, relation: str) -> None:
        curated_pair = source.lemma_.lower() in CONCEPTUAL_METAPHOR_PAIRS.get(
            target.lemma_.lower(), set()
        )
        if source.lemma_.lower() not in METAPHOR_SOURCE_NOUNS or not (_is_abstract(target) or curated_pair):
            return
        label = f"{target.lemma_.lower()} is {source.lemma_.lower()}"
        candidate = _make_metaphor(
            doc,
            target if target.i <= source.i else source,
            source if target.i <= source.i else target,
            label,
            f"Known concrete source noun linked to an abstract target by {relation}; candidate for human review.",
        )
        key = (candidate["start"], candidate["end"], candidate["label"])
        if key not in seen:
            seen.add(key)
            found.append(candidate)

    for head in doc:
        if head.pos_ not in {"NOUN", "PROPN"}:
            continue
        for child in head.children:
            if child.pos_ not in {"NOUN", "PROPN"}:
                continue
            if child.dep_ in {"compound", "appos", "nmod", "attr"}:
                add(head, child, "a noun compound or apposition")

        # spaCy attaches an of-phrase as a preposition child of its head.
        for prep in (child for child in head.children if child.dep_ == "prep" and child.lemma_ == "of"):
            for complement in prep.children:
                if complement.dep_ not in {"pobj", "obj"} or complement.pos_ not in {"NOUN", "PROPN"}:
                    continue
                if head.lemma_.lower() in METAPHOR_SOURCE_NOUNS:
                    add(complement, head, "an of-phrase")
                else:
                    add(head, complement, "an of-phrase")
    return found


def _simile_source_is_distinct(subject, source) -> bool:
    if (
        source.lemma_.lower() in METAPHOR_SOURCE_NOUNS
        or source.lemma_.lower() in CONCEPTUAL_METAPHOR_PAIRS.get(subject.lemma_.lower(), set())
    ):
        return True
    if subject.pos_ not in {"NOUN", "PROPN"} or source.pos_ not in {"NOUN", "PROPN"}:
        return False
    distinct, _ = _wordnet_contrast(subject, source)
    return distinct


def _conceptual_pair_candidates(doc) -> list[dict[str, object]]:
    """Match curated target/source pairs in explicit local grammatical frames."""
    found: list[dict[str, object]] = []
    seen: set[tuple[int, int, str]] = set()
    for sentence in doc.sents:
        nouns = [token for token in sentence if token.pos_ in {"NOUN", "PROPN"}]
        for target in nouns:
            sources = CONCEPTUAL_METAPHOR_PAIRS.get(target.lemma_.lower(), set())
            if not sources:
                continue
            for source in nouns:
                if source.i == target.i or source.lemma_.lower() not in sources:
                    continue
                left, right = (target, source) if target.i < source.i else (source, target)
                between = list(doc[left.i + 1:right.i])
                relation_words = {token.lemma_.lower() for token in between}
                has_explicit_frame = (
                    bool(relation_words.intersection(COPULAR_LEMMAS))
                    or bool(relation_words.intersection({"like", "as", "of"}))
                    or target.dep_ == "appos"
                    or source.dep_ == "appos"
                )
                if not has_explicit_frame:
                    continue
                label = f"{target.lemma_.lower()} is {source.lemma_.lower()}"
                frame = ", ".join(sorted(relation_words.intersection(COPULAR_LEMMAS | {"like", "as", "of"})))
                candidate = _make_metaphor(
                    doc,
                    left,
                    right,
                    label,
                    f"Curated conceptual metaphor pair matched in an explicit frame ({frame or 'apposition'}); candidate for human review.",
                )
                key = (candidate["start"], candidate["end"], candidate["label"])
                if key not in seen:
                    seen.add(key)
                    found.append(candidate)
    return found


def _simile_candidates(doc) -> list[dict[str, object]]:
    """Find noun comparisons introduced by like and as...as constructions."""
    found: list[dict[str, object]] = []
    seen: set[tuple[int, int, str]] = set()

    def add(subject, source, adjective=None) -> None:
        if source.pos_ not in {"NOUN", "PROPN"} or not _simile_source_is_distinct(subject, source):
            return
        subject_text = subject.lemma_.lower()
        source_text = source.lemma_.lower()
        if adjective is None:
            label = f"{subject_text} is like {source_text}"
            reason = "like-comparison with a contrasting or curated source noun"
        else:
            adjective_text = adjective.lemma_.lower()
            label = f"{subject_text} is {adjective_text} as {source_text}"
            reason = "as...as comparison with a contrasting or curated source noun"
        left, right = (subject, source) if subject.i <= source.i else (source, subject)
        candidate = _make_metaphor(
            doc,
            left,
            right,
            label,
            f"A comparison crosses source and target domains ({reason}); candidate for human review.",
        )
        key = (candidate["start"], candidate["end"], candidate["label"])
        if key not in seen:
            seen.add(key)
            found.append(candidate)

    for marker in doc:
        if marker.lower_ != "like" or marker.pos_ not in {"ADP", "SCONJ"}:
            continue
        sources = [child for child in marker.children if child.dep_ in {"pobj", "obj"} and child.pos_ in {"NOUN", "PROPN"}]
        if not sources:
            sources = [
                token for token in marker.doc[marker.i + 1:min(marker.i + 6, marker.sent.end)]
                if token.pos_ in {"NOUN", "PROPN"}
            ][:1]
        subjects = _subjects(marker.head)
        if not subjects:
            subjects = [
                token for token in reversed(list(marker.doc[marker.sent.start:marker.i]))
                if token.pos_ in {"NOUN", "PROPN", "PRON"}
            ][:1]
        for raw_subject in subjects:
            if raw_subject.pos_ not in {"NOUN", "PROPN", "PRON"}:
                continue
            for source in sources:
                add(_resolve_pronoun(raw_subject), source)

    # Handle explicit adjective comparisons such as "as cold as ice".
    for sentence in doc.sents:
        as_tokens = [token for token in sentence if token.lower_ == "as"]
        for second_as in as_tokens[1:]:
            first_options = [token for token in as_tokens if token.i < second_as.i]
            for first_as in reversed(first_options):
                adjectives = [token for token in doc[first_as.i + 1:second_as.i] if token.pos_ == "ADJ"]
                if not adjectives:
                    continue
                subjects = [
                    token for token in reversed(list(doc[sentence.start:first_as.i]))
                    if token.pos_ in {"NOUN", "PROPN", "PRON"}
                ][:1]
                sources = [
                    token for token in doc[second_as.i + 1:sentence.end]
                    if token.pos_ in {"NOUN", "PROPN"}
                ][:1]
                if subjects and sources:
                    add(_resolve_pronoun(subjects[0]), sources[0], adjectives[-1])
                    break
    return found


def _metaphor_annotations(doc) -> list[dict[str, object]]:
    candidates = (
        _conceptual_pair_candidates(doc)
        + _copular_candidates(doc)
        + _verbal_candidates(doc)
        + _adjectival_candidates(doc)
        + _nominal_candidates(doc)
        + _simile_candidates(doc)
    )
    unique: dict[tuple[int, int, str], dict[str, object]] = {}
    for candidate in candidates:
        key = (candidate["start"], candidate["end"], candidate["label"])
        unique.setdefault(key, candidate)
    return list(unique.values())


def _annotate_doc(doc) -> dict[str, object]:
    candidate_spans = _extract_candidate_passages(doc)
    annotations = _lexical_annotations(doc, candidate_spans)
    candidate_passages = _classify_candidate_passages(candidate_spans, annotations)
    annotations.extend(_metaphor_annotations(doc))
    annotations.sort(key=lambda item: (item["start"], item["end"], item["category"], item["label"]))
    warnings = []
    if not _wordnet_available():
        warnings.append(
            "WordNet is unavailable; semantic filtering for metaphors is reduced. "
            "Install it with `python3 -m nltk.downloader wordnet omw-1.4`."
        )
    return {
        "text": doc.text,
        "annotations": annotations,
        "candidate_passages": candidate_passages,
        "pipeline": [
            "spaCy preprocessing", "Porter stemming", "candidate passage extraction",
            "stemmed lexicon classification", "rule-based metaphor candidate generation",
        ],
        "warnings": warnings,
    }


def annotate(text: str) -> dict[str, object]:
    """Stem the text, extract candidate spans, and assign local labels."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return _annotate_doc(_nlp()(text))


def annotate_many(texts: Iterable[str]) -> list[dict[str, object]]:
    """Batch annotation for corpus evaluation; spaCy loads once and uses nlp.pipe."""
    values = list(texts)
    if any(not isinstance(text, str) for text in values):
        raise TypeError("every item in texts must be a string")
    nlp = _nlp()
    return [_annotate_doc(doc) for doc in nlp.pipe(values, batch_size=64)]
