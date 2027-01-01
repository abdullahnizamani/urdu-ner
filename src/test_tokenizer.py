import json
from datasets import load_dataset, Dataset, DatasetDict
from transformers import AutoTokenizer

LABEL_LIST = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}

MODEL_NAME = "xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def load_mkpucit_jsonl(data_dir="data/cleaned_mkpucit"):
    splits = {}
    for split in ["train", "val", "test"]:
        rows = []
        with open(f"{data_dir}/{split}.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                rows.append({
                    "tokens": item["tokens"],
                    "ner_tags": [LABEL2ID[t] for t in item["ner_tags"]],
                })
        splits[split] = Dataset.from_list(rows)
    return DatasetDict(splits)

def tokenize_and_align_labels(examples):
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        max_length=128,
        is_split_into_words=True,
    )
    aligned_labels = []
    for i, labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        prev_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                # Special tokens (<s>, </s>, <pad>)
                label_ids.append(-100)
            elif word_idx != prev_word_idx:
                # First subword of a word gets the real entity label
                label_ids.append(labels[word_idx])
            else:
                # Extra subwords of the same Urdu word get -100
                label_ids.append(-100)
            prev_word_idx = word_idx
        aligned_labels.append(label_ids)

    tokenized["labels"] = aligned_labels
    return tokenized

if __name__ == "__main__":
    # 1. Load cleaned MK-PUCIT
    mk_ds = load_mkpucit_jsonl()
    print("MK-PUCIT loaded:", mk_ds)

    # 2. Load WikiANN Urdu (already uses the exact same 0..6 IDs!)
    wiki_ds = load_dataset("unimelb-nlp/wikiann", "ur")
    print("WikiANN loaded:", wiki_ds)

    # 3. Test alignment on 1 sample sentence from MK-PUCIT
    sample = mk_ds["train"].select([0]).map(tokenize_and_align_labels, batched=True)[0]
    tokens = tokenizer.convert_ids_to_tokens(sample["input_ids"])

    print("\nSubword Alignment Check:")
    for tok, lbl in zip(tokens, sample["labels"]):
        tag_str = "IGNORE (-100)" if lbl == -100 else ID2LABEL[lbl]
        print(f"  {tok:18s} -> {tag_str}")
