"""Test-set metrics for final runs: macro-F1, balanced accuracy, per-class precision/recall/F1, confusion
matrix; for binary tasks also attack-class F1, PR-AUC (average precision) and metrics at the decision
threshold chosen on source val (never on the target)."""
from __future__ import annotations

import numpy as np


def _cm(y: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def from_predictions(y: np.ndarray, pred: np.ndarray, k: int) -> dict:
    cm = _cm(y, pred, k).astype(np.int64)
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(predicted > 0, tp / predicted, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(support + predicted > 0, 2 * tp / (support + predicted), 0.0)
    present = support > 0
    return {"macro_f1": float(f1[present].mean()), "balanced_acc": float(rec[present].mean()),
            "accuracy": float(tp.sum() / max(cm.sum(), 1)),
            "per_class": {"precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(),
                          "support": support.tolist(), "predicted": predicted.tolist()},
            "confusion": cm.tolist()}


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve, step interpolation) for positive class 1."""
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    hits = y[order] == 1
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(y) + 1)
    return float(precision[hits].sum() / n_pos)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def val_threshold(y_val: np.ndarray, p_attack: np.ndarray, n_grid: int = 999) -> float:
    """Binary decision threshold on P(attack) that maximises macro-F1 on source val (quantile grid)."""
    cands = np.unique(np.quantile(p_attack, np.linspace(0.001, 0.999, n_grid)))
    best_t, best = 0.5, -1.0
    for t in cands:
        m = from_predictions(y_val, (p_attack >= t).astype(np.int64), 2)["macro_f1"]
        if m > best:
            best, best_t = m, float(t)
    return best_t


def score(y: np.ndarray, logits: np.ndarray, k: int, threshold: float | None = None) -> dict:
    out = {"argmax": from_predictions(y, logits.argmax(1), k), "n": int(len(y))}
    if k == 2:
        p = softmax(logits.astype(np.float64))[:, 1]
        out["pr_auc"] = average_precision(y, p)
        out["attack_f1"] = out["argmax"]["per_class"]["f1"][1]
        if threshold is not None:
            t = from_predictions(y, (p >= threshold).astype(np.int64), 2)
            out["val_threshold"] = {"threshold": threshold, **t, "attack_f1": t["per_class"]["f1"][1]}
    return out
