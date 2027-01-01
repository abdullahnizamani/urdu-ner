import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/mkpucit"
MODELS = {"xlmr": "xlm-roberta-base", "mbert": "bert-base-multilingual-cased"}
CANDIDATES = [128, 192, 256, 384, 512]


def load_mkpucit(split):
    with open(DATA / f"{split}.jsonl", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def load_wikiann_test():
    ds = load_dataset("unimelb-nlp/wikiann", "ur", split="test")
    names = ds.features["ner_tags"].feature.names
    return [{"tokens": r["tokens"], "ner_tags": [names[t] for t in r["ner_tags"]]} for r in ds]


def pct(sorted_vals, p):
    return sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * p))]


def analyze(label, tok, records):
    enc = tok([r["tokens"] for r in records], is_split_into_words=True,
              truncation=False, add_special_tokens=True)

    # 1) sequence lengths in subwords (including special tokens)
    lengths = sorted(len(ids) for ids in enc["input_ids"])
    print(f"\n--- {label} ({len(records)} sentences) ---")
    print("subword len p50/p90/p99/max:",
          pct(lengths, .5), pct(lengths, .9), pct(lengths, .99), lengths[-1])
    for m in CANDIDATES:
        over = sum(l > m for l in lengths)
        print(f"  > {m}: {over} sentences ({over / len(lengths) * 100:.2f}%)")

    # 2) fragmentation: subwords per word, entity vs non-entity
    sub = {"ent": 0, "oth": 0}
    words = {"ent": 0, "oth": 0}
    frag3 = {"ent": 0, "oth": 0}   # words split into 3+ pieces
    empty = 0                       # words that produce zero subwords (alignment risk!)
    for i, r in enumerate(records):
        counts = Counter(w for w in enc.word_ids(i) if w is not None)
        for w, tag in enumerate(r["ner_tags"]):
            k = "oth" if tag == "O" else "ent"
            n = counts.get(w, 0)
            if n == 0:
                empty += 1
            words[k] += 1
            sub[k] += n
            frag3[k] += n >= 3
    for k, name in (("ent", "entity words"), ("oth", "non-entity words")):
        print(f"{name}: {sub[k] / words[k]:.2f} subwords/word, "
              f"{frag3[k] / words[k] * 100:.1f}% split into 3+ pieces ({words[k]} words)")
    print("words with zero subwords:", empty)

    # 3) unknown-token rate
    unk = sum(ids.count(tok.unk_token_id) for ids in enc["input_ids"])
    total = sum(len(ids) for ids in enc["input_ids"])
    print(f"unk tokens: {unk} ({unk / total * 100:.3f}% of subwords)")


def main():
    sets = {
        "MK-PUCIT train": load_mkpucit("train"),
        "MK-PUCIT test": load_mkpucit("test"),
        "WikiANN test": load_wikiann_test(),
    }
    for mname, path in MODELS.items():
        tok = AutoTokenizer.from_pretrained(path, use_fast=True)
        print(f"\n================ {mname} ({path}) ================")
        for label, recs in sets.items():
            analyze(label, tok, recs)


if __name__ == "__main__":
    main()