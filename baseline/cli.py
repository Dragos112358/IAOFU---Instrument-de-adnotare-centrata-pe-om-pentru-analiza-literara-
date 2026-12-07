"""Command line entry points for annotation and evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .annotator import annotate
from .evaluation import evaluate, evaluate_poemo_tsv, evaluate_vuamc, evaluate_xml, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(prog="literarylens-baseline")
    commands = parser.add_subparsers(dest="command", required=True)
    annotate_parser = commands.add_parser("annotate", help="Annotate a text")
    annotate_parser.add_argument("text")
    evaluate_parser = commands.add_parser("evaluate", help="Evaluate against an annotated corpus")
    gold_source = evaluate_parser.add_mutually_exclusive_group(required=True)
    gold_source.add_argument("--gold", type=Path, help="JSONL with text and gold annotation records")
    gold_source.add_argument("--gold-xml", type=Path, help="XML with inline theme/emotion/metaphor gold tags")
    gold_source.add_argument("--vuamc-xml", type=Path, help="Converted VUAMC XML with inline metaphor spans")
    gold_source.add_argument("--poemo-tsv", type=Path, help="PO-EMO English TSV; evaluates sadness on annotator-agreement lines")
    evaluate_parser.add_argument("--max-documents", type=int, help="Evaluate only the first N VUAMC fragments")
    args = parser.parse_args()

    if args.command == "annotate":
        result = annotate(args.text)
    elif args.gold:
        if args.max_documents is not None:
            parser.error("--max-documents can be used only with XML evaluation")
        result = evaluate(read_jsonl(args.gold))
    elif args.gold_xml:
        result = evaluate_xml(args.gold_xml, max_documents=args.max_documents)
    elif args.vuamc_xml:
        result = evaluate_vuamc(args.vuamc_xml, max_documents=args.max_documents)
    else:
        if args.max_documents is not None:
            parser.error("--max-documents can be used only with XML evaluation")
        result = evaluate_poemo_tsv(args.poemo_tsv)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
