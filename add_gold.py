"""Usage:
  python3 add_gold.py <id> theme|emotion <label>
  python3 add_gold.py <id> metaphor <label> "<exact evidence>"
"""
import json
import sys
from pathlib import Path

from baseline.annotator import LEXICON_PATH

PATH = Path("data/demo/gold/passages.jsonl")
lexicon = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))

pid, category, label, *rest = sys.argv[1:]
evidence = rest[0] if rest else None

records = [json.loads(l) for l in PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
record = next((r for r in records if r["id"] == pid), None)
if record is None:
    sys.exit(f"Nu există pasajul {pid!r}. Ai: {[r['id'] for r in records]}")

if category == "metaphor":
    if not evidence:
        sys.exit("Metaforele cer evidence.")
    if evidence not in record["text"]:
        sys.exit("Evidența nu apare exact în text (verifică apostrofurile și rândurile).")
else:
    if evidence:
        sys.exit("Temele și emoțiile nu au evidence.")
    if label not in lexicon.get(category, {}):
        print(f"ATENȚIE: {category}/{label} nu e în lexicon. Îl adaug oricum; "
              "va apărea ca ratare până îl adaugi.")

item = {"category": category, "label": label}
if evidence:
    item["evidence"] = evidence
if item in record["gold"]:
    sys.exit("Există deja.")
record["gold"].append(item)

PATH.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
print(f"{pid}: {len(record['gold'])} adnotări")