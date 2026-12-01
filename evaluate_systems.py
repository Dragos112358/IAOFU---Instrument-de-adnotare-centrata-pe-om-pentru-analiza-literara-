"""Compare baseline, Groq and hybrid variants on the same gold file."""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from ai.groq_client import annotate_with_groq
from baseline import annotate as baseline_annotate
from baseline.evaluation import evaluate
from fusion import merge


def hybrid(text: str) -> dict:
    groq = annotate_with_groq(text)
    return {"annotations": merge(groq["annotations"], baseline_annotate(text)["annotations"])}


def hybrid_recall(text: str) -> dict:
    groq = annotate_with_groq(text)
    return {"annotations": merge(groq["annotations"], baseline_annotate(text)["annotations"],
                                 keep_baseline_only=("theme", "emotion", "metaphor"))}


if __name__ == "__main__":
    records = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if line.strip()]
    systems = {"baseline": baseline_annotate, "groq": annotate_with_groq, "hybrid": hybrid, "hybrid_recall": hybrid_recall}
    for name, fn in systems.items():
        print(name, json.dumps(evaluate(records, fn), indent=2))