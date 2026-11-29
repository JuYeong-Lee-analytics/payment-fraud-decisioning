import numpy as np
import pytest

from fraud.eval.metrics import bootstrap_pr_auc, model_metrics, recall_at_fpr

# 100 legit with scores 0.00..0.99, 4 fraud
Y = np.array([0] * 100 + [1] * 4)
SCORE = np.concatenate([np.arange(100) / 100, [0.995, 0.999, 0.5, 0.1]])
AMOUNT = np.array([10.0] * 100 + [100, 300, 50, 50])


def test_recall_at_fpr_count():
    # threshold = 99th pct of legit (~0.98) -> only legit 0.99 flagged (FPR 1%);
    # fraud 0.995 and 0.999 caught -> 2/4
    assert recall_at_fpr(Y, SCORE, 0.01) == pytest.approx(0.5)


def test_recall_at_fpr_amount():
    # caught fraud amounts 100 + 300 out of 500
    assert recall_at_fpr(Y, SCORE, 0.01, AMOUNT) == pytest.approx(0.8)


def test_model_metrics_single_class_skips_ranking():
    m = model_metrics(np.zeros(5), np.linspace(0, 1, 5), np.ones(5))
    assert m == {"n": 5, "fraud_rate": 0.0}


def test_random_scores_pr_auc_near_fraud_rate():
    rng = np.random.default_rng(0)
    y = (rng.random(200_000) < 0.035).astype(int)
    m = model_metrics(y, rng.random(len(y)), np.ones(len(y)))
    assert m["pr_auc"] == pytest.approx(0.035, abs=0.003)
    assert m["roc_auc"] == pytest.approx(0.5, abs=0.01)


def test_bootstrap_perfect_scores_interval_is_one():
    ci = bootstrap_pr_auc(Y, Y.astype(float), n=20, seed=0)
    assert ci == {"low": 1.0, "high": 1.0}


def test_paired_bootstrap_same_scores_diff_is_zero():
    ci = bootstrap_pr_auc(Y, SCORE, n=20, seed=0, score_b=SCORE)
    assert ci == {"low": 0.0, "high": 0.0}
