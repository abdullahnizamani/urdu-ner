import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

REPLACE = [
    ("\u0648\u0674", "\u0624"),  # waw + high hamza -> precomposed
    ("\ufe85", "\u0624"), ("\ufe86", "\u0624"),
    ("\u2026", "..."),
    ("\u2018", "'"), ("\u2019", "'"),
    ("\u201c", '"'), ("\u201d", '"'),
]
HONORIFIC = re.compile("[\u0610-\u0614]")
PLACEHOLDER = "*"


def normalize_token(tok):
    s = unicodedata.normalize("NFC", tok)
    for a, b in REPLACE:
        s = s.replace(a, b)
    s = HONORIFIC.sub("", s)
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("C"))
    return s or PLACEHOLDER


if __name__ == "__main__":
    from transformers import AutoTokenizer

    ROOT = Path(__file__).resolve().parent.parent
    recs = [json.loads(l) for l in open(ROOT / "data/mkpucit/train.jsonl", encoding="utf8")]

    changed, placeholder_tags = Counter(), Counter()
    norm = []
    for r in recs:
        new = [normalize_token(t) for t in r["tokens"]]
        for old, n, tag in zip(r["tokens"], new, r["ner_tags"]):
            if old != n:
                changed[(old, n)] += 1
            if n == PLACEHOLDER and old != PLACEHOLDER:
                placeholder_tags[tag] += 1
        assert len(new) == len(r["tokens"]) and all(" " not in t for t in new)
        norm.append(new)

    print("tokens changed:", sum(changed.values()))
    for (o, n), c in changed.most_common(12):
        print(f"  {c:5d}  {o!r} -> {n!r}")
    print("labels of tokens that became placeholders:", dict(placeholder_tags))

    for name, path in (("xlmr", "xlm-roberta-base"), ("mbert", "bert-base-multilingual-cased")):
        tok = AutoTokenizer.from_pretrained(path, use_fast=True)
        for tag, data in (("raw ", [r["tokens"] for r in recs]), ("norm", norm)):
            enc = tok(data, is_split_into_words=True, truncation=False)
            unk = sum(ids.count(tok.unk_token_id) for ids in enc["input_ids"])
            empty = sum(len(d) - len(set(w for w in enc.word_ids(i) if w is not None))
                        for i, d in enumerate(data))
            print(f"{name} {tag}: unk={unk}, zero-subword words={empty}")