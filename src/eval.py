import json
from pathlib import Path

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

RESULTS = Path(__file__).resolve().parent.parent / "results"


def score(gold, pred):
    """Strict entity-level scoring. gold/pred: list of lists of BIO tag strings."""
    rep = classification_report(gold, pred, mode="strict", scheme=IOB2,
                                output_dict=True, zero_division=0)
    return {
        "micro_f1": rep["micro avg"]["f1-score"],
        "macro_f1": rep["macro avg"]["f1-score"],
        "per_class": {k: rep[k] for k in ("PER", "ORG", "LOC")},
    }

def _py(o):
    if hasattr(o, "item"):  # numpy scalar -> plain Python number
        return o.item()
    raise TypeError(f"not serializable: {type(o)}")

def save_run(name, gold, pred, metrics):
    RESULTS.mkdir(exist_ok=True)
    gold = [[str(t) for t in s] for s in gold]
    pred = [[str(t) for t in s] for s in pred]
    (RESULTS / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2, default=_py))
    (RESULTS / f"{name}_preds.json").write_text(json.dumps({"gold": gold, "pred": pred}, ensure_ascii=False))