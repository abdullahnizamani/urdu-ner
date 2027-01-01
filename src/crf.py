import time

import sklearn_crfsuite

from data import load_split
from eval import save_run, score


def word_feats(sent, i):
    w = sent[i]
    f = {"bias": 1.0, "w": w, "len": min(len(w), 10), "digit": w.isdigit(),
         "punct": not any(c.isalnum() for c in w)}
    for k in (1, 2, 3):
        f[f"p{k}"] = w[:k]
        f[f"s{k}"] = w[-k:]
    for off in (-2, -1, 1, 2):
        j = i + off
        if 0 <= j < len(sent):
            f[f"{off}:w"] = sent[j]
            f[f"{off}:s2"] = sent[j][-2:]
        else:
            f[f"{off}:pad"] = True
    return f


def featurize(recs):
    return [[word_feats(r["tokens"], i) for i in range(len(r["tokens"]))] for r in recs]


def main():
    tr, va, te = (load_split(s) for s in ("train", "val", "test"))
    Xtr, Xva, Xte = featurize(tr), featurize(va), featurize(te)
    ytr, yva, yte = ([r["ner_tags"] for r in s] for s in (tr, va, te))

    best = None
    for c1, c2 in [(0.05, 0.05), (0.1, 0.1), (0.3, 0.05), (0.1, 0.01)]:
        t0 = time.time()
        crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=100,
                                   all_possible_transitions=True, min_freq=2)
        crf.fit(Xtr, ytr)
        f1 = score(yva, crf.predict(Xva))["micro_f1"]
        print(f"c1={c1} c2={c2}: val micro-F1={f1:.4f} ({time.time() - t0:.0f}s)")
        if best is None or f1 > best[0]:
            best = (f1, c1, c2, crf)

    _, c1, c2, crf = best
    pred = crf.predict(Xte)
    m = score(yte, pred)
    m["config"] = {"c1": c1, "c2": c2}
    save_run("crf", yte, pred, m)
    print(f"\nbest c1={c1} c2={c2}")
    print(f"TEST micro-F1={m['micro_f1']:.4f} macro-F1={m['macro_f1']:.4f}")
    for k, v in m["per_class"].items():
        print(f"  {k}: P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1-score']:.3f}")


if __name__ == "__main__":
    main()