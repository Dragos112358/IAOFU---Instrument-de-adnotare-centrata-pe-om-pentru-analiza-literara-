import json, re
from pathlib import Path

out = Path("passages.jsonl")
if out.exists():
    raise SystemExit("passages.jsonl există deja; nu îl suprascriu (ai adnotări în el).")

raw = Path("passages.txt").read_text(encoding="utf-8")
records = []
for block in re.split(r"^### ", raw, flags=re.M)[1:]:
    head, _, body = block.partition("\n")
    records.append({"id": head.strip(), "text": body.strip(), "gold": [], "metaphors_annotated": True})

out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
print(len(records), "pasaje")