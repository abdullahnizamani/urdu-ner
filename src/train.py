import argparse
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification, Trainer,
                          TrainingArguments, set_seed)

from data import ID2LABEL, LABEL2ID, LABELS, encode, load_split
from eval import save_run, score

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"xlmr": "xlm-roberta-base", "mbert": "bert-base-multilingual-cased"}


def to_ds(enc):
    return Dataset.from_dict({k: enc[k] for k in ("input_ids", "attention_mask", "labels")})


def word_tags(logits, label_ids):
    """Keep only first-subword positions (label != -100) -> per-word tag strings."""
    pred_ids = np.argmax(logits, axis=-1)
    pred, gold = [], []
    for p, l in zip(pred_ids, label_ids):
        keep = l != -100
        pred.append([ID2LABEL[int(x)] for x in p[keep]])
        gold.append([ID2LABEL[int(x)] for x in l[keep]])
    return gold, pred


def compute_metrics(eval_pred):
    gold, pred = word_tags(*eval_pred)
    m = score(gold, pred)
    return {"micro_f1": m["micro_f1"], "macro_f1": m["macro_f1"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="use only N sentences (smoke test)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--ckpt_dir", default=str(ROOT / "checkpoints"))
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    name = a.name or f"{a.model}_s{a.seed}_lr{a.lr}"
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(MODELS[a.model], use_fast=True)

    recs = {s: load_split(s) for s in ("train", "val", "test")}
    if a.limit:
        recs = {s: r[:a.limit] for s, r in recs.items()}
    ds = {s: to_ds(encode(tok, r)) for s, r in recs.items()}

    model = AutoModelForTokenClassification.from_pretrained(
        MODELS[a.model], num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    total_steps = -(-len(ds["train"]) // a.bs) * a.epochs  # ceil(n / bs) * epochs
    args = TrainingArguments(
        output_dir=str(Path(a.ckpt_dir) / name),
        per_device_train_batch_size=a.bs, per_device_eval_batch_size=32,
        learning_rate=a.lr, num_train_epochs=a.epochs, weight_decay=0.01,
        warmup_steps=int(0.1 * total_steps),
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="micro_f1",
        fp16=torch.cuda.is_available(), seed=a.seed, report_to="none", logging_steps=50)

    # Trainer 1: trains (needs train + eval datasets)
    trainer = Trainer(model=model, args=args,
                      train_dataset=ds["train"], eval_dataset=ds["val"],
                      data_collator=DataCollatorForTokenClassification(tok),
                      compute_metrics=compute_metrics)
    trainer.train(resume_from_checkpoint=True if a.resume else None)

    best_ckpt, best_val = trainer.state.best_model_checkpoint, trainer.state.best_metric
    print(f"best checkpoint: {best_ckpt} (val micro-F1 when saved: {best_val:.4f})")

    # Reload the best checkpoint through the normal from_pretrained path (the Trainer's
    # own reload reported missing/unexpected LayerNorm keys for mBERT).
    model = AutoModelForTokenClassification.from_pretrained(best_ckpt)
    # Trainer 2: predict only (eval_dataset needed because args.eval_strategy is "epoch")
    trainer = Trainer(model=model, args=args, eval_dataset=ds["val"],
                      data_collator=DataCollatorForTokenClassification(tok),
                      compute_metrics=compute_metrics)

    for split in ("val", "test"):
        out = trainer.predict(ds[split])
        gold, pred = word_tags(out.predictions, out.label_ids)
        assert gold == [r["ner_tags"] for r in recs[split]], "gold mismatch: alignment bug"
        m = score(gold, pred)
        m["config"] = vars(a)
        m["best_ckpt"] = best_ckpt
        m["best_val_during_training"] = best_val
        save_run(f"{name}_{split}", gold, pred, m)
        print(f"\n{split.upper()} micro-F1={m['micro_f1']:.4f} macro-F1={m['macro_f1']:.4f}")
        if split == "val":
            print(f"  (best during training: {best_val:.4f})")
        for k, v in m["per_class"].items():
            print(f"  {k}: P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1-score']:.3f}")


if __name__ == "__main__":
    main()