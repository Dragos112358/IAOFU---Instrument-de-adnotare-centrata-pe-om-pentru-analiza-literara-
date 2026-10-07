"""Command line entry points for annotation and evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .annotator import annotate
from .evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(prog="literarylens-baseline")
    commands = parser.add_subparsers(dest="command", required=True)
    annotate_parser = commands.add_parser("annotate", help="Annotate a text")
    annotate_parser.add_argument("text")
    evaluate_parser = commands.add_parser("evaluate", help="Evaluate against JSONL gold labels")
    evaluate_parser.add_argument("--gold", required=True, type=Path)
    args = parser.parse_args()

    if args.command == "annotate":
        result = annotate(args.text)
    else:
        with args.gold.open(encoding="utf-8") as source:
            records = [json.loads(line) for line in source if line.strip()]
        result = evaluate(records)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
