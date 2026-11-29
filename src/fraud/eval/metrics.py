"""Model metrics: PR-AUC, recall at a fixed FPR (count and amount), Brier, ROC-AUC."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def recall_at_fpr(y, score, fpr: float = 0.01, amount=None) -> float:
    """Share of fraud (by count, or by amount if given) scored above the threshold
    that flags `fpr` of legit transactions."""
    y, score = np.asarray(y), np.asarray(score)
    threshold = np.quantile(score[y == 0], 1 - fpr)
    caught = (score > threshold) & (y == 1)
    w = np.ones_like(score, dtype=float) if amount is None else np.asarray(amount, dtype=float)
    return float(w[caught].sum() / w[y == 1].sum())


def bootstrap_pr_auc(y, score, n: int, seed: int, score_b=None) -> dict:
    """95% interval of PR-AUC by resampling transactions with replacement.
    With score_b: interval of the PAIRED difference (score - score_b) on the same resamples."""
    y, score = np.asarray(y), np.asarray(score)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        s = average_precision_score(y[idx], score[idx])
        if score_b is not None:
            s -= average_precision_score(y[idx], np.asarray(score_b)[idx])
        stats.append(s)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"low": float(lo), "high": float(hi)}


def model_metrics(y, score, amount, fpr: float = 0.01) -> dict:
    y = np.asarray(y)
    if y.min() == y.max():  # one class only (e.g. a tiny bucket): ranking metrics undefined
        return {"n": len(y), "fraud_rate": float(y.mean())}
    return {
        "n": len(y),
        "fraud_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, score)),
        "recall_at_fpr": recall_at_fpr(y, score, fpr),
        "amount_recall_at_fpr": recall_at_fpr(y, score, fpr, amount),
        "brier": float(brier_score_loss(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),  # reference only
    }
