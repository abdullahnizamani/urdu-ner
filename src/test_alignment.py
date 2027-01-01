from transformers import AutoTokenizer

from data import LABEL2ID, ID2LABEL, encode, load_split

MODELS = {"xlmr": "xlm-roberta-base", "mbert": "bert-base-multilingual-cased"}

for name, path in MODELS.items():
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    for split in ("train", "val", "test"):
        recs = load_split(split)
        enc = encode(tok, recs)
        bad = truncated = 0
        for i, r in enumerate(recs):
            labs = enc["labels"][i]
            assert len(labs) == len(enc["input_ids"][i])
            assert labs[0] == -100 and labs[-1] == -100, "special tokens must be ignored"
            kept = [l for l in labs if l != -100]
            gold = [LABEL2ID[t] for t in r["ner_tags"]]
            if kept != gold:
                if kept == gold[:len(kept)]:
                    truncated += 1
                else:
                    bad += 1
        print(f"{name} {split}: {len(recs)} sentences, misaligned={bad}, truncated={truncated}")
        assert bad == 0

    # eyeball one sentence
    r = load_split("test")[3]
    enc = encode(tok, [r])
    print(f"\n{name} example:")
    for t, l in zip(tok.convert_ids_to_tokens(enc["input_ids"][0]), enc["labels"][0]):
        print(f"  {t:15s} {ID2LABEL[l] if l != -100 else '-100'}")
    print()