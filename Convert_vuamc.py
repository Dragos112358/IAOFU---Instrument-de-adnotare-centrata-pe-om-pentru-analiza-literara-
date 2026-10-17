#!/usr/bin/env python3
"""Convert the VU Amsterdam Metaphor Corpus (TEI XML) to the inline-tag XML
that the LiteraryLens "Dataset" page imports (storage.import_gold_xml):

    <corpus>
      <document id="..." source="...">
        text with <metaphor label="...">tagged spans</metaphor>
      </document>
    </corpus>

Usage:
    python convert_vuamc.py VUAMC.xml gold.xml
    python convert_vuamc.py VUAMC.xml gold.xml --include-borderline
    python convert_vuamc.py VUAMC.xml gold.xml --include-conversation

By default only written registers (news, academic, fiction) are converted,
because spoken-conversation fragments are not literary text.
"""
from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from xml.sax.saxutils import escape, quoteattr

try:
    from lxml import etree
    PARSER = etree.XMLParser(recover=True, huge_tree=True)  # tolerates truncated files
except ImportError:  # fallback to the standard library (needs well-formed input)
    import xml.etree.ElementTree as etree
    PARSER = None

TEI = "{http://www.tei-c.org/ns/1.0}"
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"

# CLAWS5 tags of content words (nouns, lexical verbs, adjectives, adverbs/particles).
CONTENT_PREFIXES = ("NN", "VV", "AJ", "AV")
NO_SPACE_BEFORE = set(",.;:!?)]}%…”’")
NO_SPACE_AFTER = set("([{‘“")
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def first_tag(tag: str) -> str:
    return (tag or "").split("-")[0]


def tokens_of(s_el):
    """Every <w>/<c> inside a sentence, in order (also inside <sic>, <hi>, <corr>...)."""
    for el in s_el.iter(TEI + "w", TEI + "c"):
        text = CTRL.sub("", " ".join("".join(el.itertext()).split()))
        if not text:
            continue
        seg = next((x for x in el.iter(TEI + "seg")), None)
        is_met = seg is not None and seg.get("function") == "mrw"
        yield {
            "text": text,
            "lemma": (el.get("lemma") or text).lower(),
            "tag": el.get("type") or "",
            "kind": local(el.tag),
            "is_met": is_met,
            "borderline": is_met and seg.get("subtype") == "WIDLII",
        }


def needs_space(prev: str, tok: str) -> bool:
    if not prev:
        return False
    if tok[0] in NO_SPACE_BEFORE:
        return False
    if prev[-1] in NO_SPACE_AFTER:
        return False
    if tok.startswith("'") and len(tok) > 1 and tok[1].isalpha():  # 's, 've, 're, 'll
        return False
    if tok.lower() in ("n't", "’s", "’ve", "’re", "’ll", "’d", "’m"):
        return False
    return True


def render(sentences, args, labels: Counter):
    """Return (inline-tagged text, number of metaphor spans) for a list of <s>."""
    flat = []
    for s in sentences:
        flat.extend(tokens_of(s))

    for t in flat:
        t["keep"] = (
            t["is_met"] and t["kind"] == "w"
            and (args.include_borderline or not t["borderline"])
            and (args.include_function_words or first_tag(t["tag"]).startswith(CONTENT_PREFIXES))
        )

    out, prev, i, n_spans = [], "", 0, 0
    while i < len(flat):
        t = flat[i]
        if t["keep"]:
            j = i
            while j + 1 < len(flat) and flat[j + 1]["keep"]:
                j += 1
            group = flat[i:j + 1]
            label = " ".join(g["lemma"] for g in group)
            span, p = "", ""
            for g in group:
                span += (" " if needs_space(p, g["text"]) else "") + g["text"]
                p = g["text"]
            lead = " " if needs_space(prev, group[0]["text"]) else ""
            out.append(f'{lead}<metaphor label={quoteattr(label)}>{escape(span)}</metaphor>')
            labels[label] += 1
            prev = group[-1]["text"]
            n_spans += 1
            i = j + 1
        else:
            out.append((" " if needs_space(prev, t["text"]) else "") + escape(t["text"]))
            prev = t["text"]
            i += 1
    return "".join(out), n_spans


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--include-borderline", action="store_true", help="also keep WIDLII (borderline) cases")
    ap.add_argument("--include-function-words", action="store_true",
                    help="also tag prepositions, determiners, etc. (very noisy)")
    ap.add_argument("--include-conversation", action="store_true",
                    help="also convert spoken-conversation fragments (<u> utterances)")
    ap.add_argument("--keep-unannotated", action="store_true", help="keep paragraphs without any metaphor")
    ap.add_argument("--min-words", type=int, default=5, help="skip documents shorter than this (default 5)")
    ap.add_argument("--utterances-per-doc", type=int, default=8)
    ap.add_argument("--source", default="vuamc")
    args = ap.parse_args()

    tree = etree.parse(args.input, PARSER) if PARSER else etree.parse(args.input)
    root = tree.getroot()
    parent = {c: p for p in root.iter() for c in p}

    def fragment_id(el):
        while el is not None:
            if el.get(XML_ID):
                return el.get(XML_ID)
            el = parent.get(el)
        return "frag"

    # Units of text, in document order: a paragraph/head, or a block of N utterances.
    units: list[tuple[str, list[list]]] = []  # (fragment id, [list of <s> per line])
    seen_parents: dict = {}
    for s in root.iter(TEI + "s"):
        par = parent[s]
        if local(par.tag) == "u":
            if not args.include_conversation:
                continue
            block_key = parent.get(par)  # the <div> holding the utterances
            if units and seen_parents.get("last_block") is block_key and len(units[-1][1]) < args.utterances_per_doc \
                    or (units and seen_parents.get("last_u") is par):
                if seen_parents.get("last_u") is par:
                    units[-1][1][-1].append(s)
                else:
                    units[-1][1].append([s])
            else:
                units.append((fragment_id(par), [[s]]))
            seen_parents["last_block"], seen_parents["last_u"] = block_key, par
        else:
            seen_parents["last_u"] = None
            if seen_parents.get("last_par") is par:
                units[-1][1][0].append(s)
            else:
                units.append((fragment_id(par), [[s]]))
            seen_parents["last_par"] = par

    labels: Counter = Counter()
    counters: dict[str, int] = {}
    docs, total_spans = [], 0
    for frag, lines in units:
        parts, n = [], 0
        for sents in lines:
            text, k = render(sents, args, labels)
            parts.append(text)
            n += k
        inner = "\n    ".join(p for p in parts if p.strip())
        plain_words = len(re.sub(r"<[^>]+>", "", inner).split())
        if (n == 0 and not args.keep_unannotated) or plain_words < args.min_words:
            continue
        counters[frag] = counters.get(frag, 0) + 1
        docs.append(f'  <document id="{frag}-{counters[frag]}" source={quoteattr(args.source)}>\n'
                    f'    {inner}\n  </document>')
        total_spans += n

    xml_out = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<corpus>\n" + "\n".join(docs) + "\n</corpus>\n"
    ET.fromstring(xml_out.encode("utf-8"))  # sanity check: output must be well-formed
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(xml_out)
    print(f"Wrote {len(docs)} documents, {total_spans} metaphor spans, "
          f"{len(labels)} distinct labels -> {args.output}")
    print("Top labels:", ", ".join(f"{l} ({c})" for l, c in labels.most_common(10)))
    return 0


if __name__ == "__main__":
    sys.exit(main())