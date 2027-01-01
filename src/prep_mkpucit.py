import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/mkpucit/raw"
OUT = ROOT / "data/mkpucit"
SEED = 42

TAG_MAP = {
    "Person": "PER",
    "Location": "LOC",
    "Organization": "ORG",
    "Other": "O",
    "Others": "O",  # stray typo on a single token in the raw data
}
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


def read_file(path):
    """Yield sentences as lists of (word, raw_tag). Blank line = sentence boundary."""
    sent = []
    with open(path, encoding="utf8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if sent:
                    yield sent
                    sent = []
                continue
            word, tag = line.split("\t")
            sent.append((word, tag.strip()))
    if sent:
        yield sent


def to_bio(raw_tags):
    """Merge runs of same-type tokens into one span: B- on first, I- on the rest."""
    out, prev = [], "O"
    for t in raw_tags:
        typ = TAG_MAP[t]
        if typ == "O":
            out.append("O")
        else:
            out.append(("I-" if typ == prev else "B-") + typ)
        prev = typ
    return out


def main():
    files = sorted(RAW.rglob("urduData*fold*.txt"))
    assert files, f"no fold files found under {RAW}"
    print(f"found {len(files)} files")

    # pool + dedupe on the token sequence (so no sentence can leak across splits)
    pool, conflicts, n_read = {}, 0, 0
    for fp in files:
        for sent in read_file(fp):
            n_read += 1
            tokens = tuple(w for w, _ in sent)
            tags = tuple(t for _, t in sent)
            if tokens in pool:
                if pool[tokens] != tags:
                    conflicts += 1
                continue
            pool[tokens] = tags
    print(f"sentences read: {n_read}, unique by tokens: {len(pool)}, "
          f"duplicates with conflicting tags: {conflicts}")

    # deterministic order -> seeded shuffle -> 80/10/10 split
    keys = sorted(pool)
    random.Random(SEED).shuffle(keys)
    n = len(keys)
    n_train, n_val = int(n * 0.8), int(n * 0.1)
    splits = {
        "train": keys[:n_train],
        "val": keys[n_train:n_train + n_val],
        "test": keys[n_train + n_val:],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "labels.json").write_text(json.dumps(LABELS))
    for name, ks in splits.items():
        with open(OUT / f"{name}.jsonl", "w", encoding="utf8") as f:
            for tokens in ks:
                rec = {"tokens": list(tokens), "ner_tags": to_bio(pool[tokens])}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- sanity checks ----
    print("\n== checks ==")
    sets = {k: set(v) for k, v in splits.items()}
    print("overlap train/val:", len(sets["train"] & sets["val"]),
          "| train/test:", len(sets["train"] & sets["test"]),
          "| val/test:", len(sets["val"] & sets["test"]))
    for name, ks in splits.items():
        tags = [t for tokens in ks for t in to_bio(pool[tokens])]
        c = Counter(tags)
        spans = sum(v for k, v in c.items() if k.startswith("B-"))
        # an I- tag must follow a B- or I- of the same type
        bad = 0
        for tokens in ks:
            prev = "O"
            for t in to_bio(pool[tokens]):
                if t.startswith("I-") and prev[2:] != t[2:]:
                    bad += 1
                prev = t
        lens = sorted(len(t) for t in ks)
        print(f"\n{name}: {len(ks)} sentences, {len(tags)} tokens, {spans} entity spans, "
              f"invalid I- tags: {bad}")
        print("  len p50/p99/max:", lens[len(lens) // 2], lens[int(len(lens) * .99)], lens[-1])
        print("  tags:", {l: c[l] for l in LABELS})


if __name__ == "__main__":
    main()