import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
recs = [json.loads(l) for l in open(ROOT / "data/mkpucit/train.jsonl", encoding="utf8")]
tok = AutoTokenizer.from_pretrained("bert-base-multilingual-cased", use_fast=True)

enc = tok([r["tokens"] for r in recs], is_split_into_words=True, truncation=False)

empty, unk_words, unk_chars = Counter(), Counter(), Counter()
for i, r in enumerate(recs):
    ids = enc["input_ids"][i]
    wids = enc.word_ids(i)
    seen = set(w for w in wids if w is not None)
    for w, word in enumerate(r["tokens"]):
        if w not in seen:
            empty[word] += 1
    for pos, w in enumerate(wids):
        if w is not None and ids[pos] == tok.unk_token_id:
            word = r["tokens"][w]
            unk_words[word] += 1
            for ch in word:
                if tok.convert_tokens_to_ids(ch) == tok.unk_token_id:
                    unk_chars[ch] += 1

print("zero-subword words:")
for w, c in empty.most_common(15):
    print(f"  {c:4d}  {w!r}  {[hex(ord(ch)) for ch in w]}")

print("\ntop words producing [UNK]:")
for w, c in unk_words.most_common(10):
    print(f"  {c:4d}  {w!r}")

print("\nmost common characters missing from mBERT vocab:")
for ch, c in unk_chars.most_common(15):
    print(f"  {c:4d}  {ch!r}  U+{ord(ch):04X}")