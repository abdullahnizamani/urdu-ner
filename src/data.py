import json
from pathlib import Path

from normalize import normalize_token

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/mkpucit"
LABELS = json.loads((DATA / "labels.json").read_text())
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
MAX_LENGTH = 320


def load_split(split, normalize=True):
    with open(DATA / f"{split}.jsonl", encoding="utf8") as f:
        recs = [json.loads(line) for line in f]
    if normalize:
        for r in recs:
            r["tokens"] = [normalize_token(t) for t in r["tokens"]]
    return recs


def encode(tok, records, max_length=MAX_LENGTH):
    """Tokenize and align labels: first subword of each word gets the word's
    label id; other subwords and special tokens get -100 (ignored by the loss)."""
    enc = tok([r["tokens"] for r in records], is_split_into_words=True,
              truncation=True, max_length=max_length)
    all_labels = []
    for i, r in enumerate(records):
        prev, labs = None, []
        for w in enc.word_ids(i):
            if w is None or w == prev:
                labs.append(-100)
            else:
                labs.append(LABEL2ID[r["ner_tags"][w]])
            prev = w
        all_labels.append(labs)
    enc["labels"] = all_labels
    return enc