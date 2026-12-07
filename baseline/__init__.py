"""Stem-based local NLP pipeline for LiteraryLens."""

from .annotator import annotate, annotate_many, preprocess

__all__ = ["annotate", "annotate_many", "preprocess"]
