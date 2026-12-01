"""Closed label sets shared by Groq, the lexicon baseline and the gold data."""

THEMES = (
    "loneliness", "love", "death", "freedom", "time", "nature", "war",
    "identity", "memory", "faith", "family", "beauty", "justice", "growth",
    "marriage", "wealth", "social class",
)

EMOTIONS = (
    "joy", "sadness", "fear", "anger", "trust", "surprise", "disgust", "anticipation",
)

SYNONYMS = {
    "emotion": {
        "grief": "sadness", "sorrow": "sadness", "happiness": "joy", "delight": "joy",
        "dread": "fear", "terror": "fear", "rage": "anger", "fury": "anger",
        "hope": "anticipation", "expectation": "anticipation",
        "astonishment": "surprise", "revulsion": "disgust", "loathing": "disgust",
    },
    "theme": {
        "mortality": "death", "isolation": "loneliness", "solitude": "loneliness",
        "liberty": "freedom", "romance": "love", "money": "wealth", "class": "social class",
        "social_class": "social class", "religion": "faith", "remembrance": "memory",
    },
}


def normalize(category: str, label: str) -> str | None:
    """Return the closed-list label for a theme/emotion, or None if it cannot be mapped."""
    label = label.strip().lower()
    label = SYNONYMS.get(category, {}).get(label, label)
    allowed = THEMES if category == "theme" else EMOTIONS
    return label if label in allowed else None