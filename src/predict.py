import sys
from pathlib import Path
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from normalize import normalize_token

MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "models/urdu_ner_outputs/checkpoints/xlmr_s42_lr3e-05/checkpoint-5367"
)

tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), use_fast=True, local_files_only=True)
model = AutoModelForTokenClassification.from_pretrained(str(MODEL_DIR), local_files_only=True)

model.eval()


def predict_sentence(text: str):
    raw_words = text.strip().split()
    norm_words = [normalize_token(w) for w in raw_words]

    enc = tok(norm_words, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=320)
    with torch.no_grad():
        logits = model(**enc).logits[0]  # (seq_len, num_labels)

    pred_ids = torch.argmax(logits, dim=-1).tolist()
    word_ids = enc.word_ids(0)

    results = []
    prev_w = None
    for idx, w in enumerate(word_ids):
        if w is not None and w != prev_w:
            tag = model.config.id2label[pred_ids[idx]]
            results.append((raw_words[w], tag))
        prev_w = w
    return results


if __name__ == "__main__":
    sentence = " ".join(sys.argv[1:]) or "عمران خان نے لاہور میں جلسے سے خطاب کیا۔"
    for word, tag in predict_sentence(sentence):
        print(f"{word}\t{tag}")
