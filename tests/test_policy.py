import numpy as np

from fraud.decision.cost import tx_cost
from fraud.decision.policy import expected_cost_decision, search_thresholds, threshold_bands

C = {"chargeback_fee": 20, "margin_rate": 0.1, "churn_cost": 10, "stepup_friction_cost": 1,
     "stepup_fraud_stop_rate": 0.7, "stepup_legit_abandon_rate": 0.1}


def test_threshold_bands():
    d = threshold_bands([0.01, 0.2, 0.9], t_stepup=0.1, t_decline=0.5)
    assert d.tolist() == ["approve", "stepup", "decline"]


def test_expected_cost_by_hand():
    # amount 100: approve = 120p, stepup = 1 + 36p + 2(1-p), decline = 20(1-p)
    # -> stepup from p > 0.035, decline from p > 0.315
    d = expected_cost_decision([0.0, 0.05, 0.2, 0.5], [100] * 4, C)
    assert d.tolist() == ["approve", "stepup", "stepup", "decline"]
    # same p=0.02: $10 -> approve (0.6 vs stepup 2.3), $1000 -> stepup (17.9 vs approve 20.4)
    small, large = expected_cost_decision([0.02, 0.02], [10, 1000], C)
    assert small == "approve" and large == "stepup"


def test_search_finds_minimum():
    rng = np.random.default_rng(0)
    p = rng.beta(1, 30, 5000)
    y = rng.random(p.size) < p
    amt = rng.lognormal(4, 1, p.size)
    cands = np.quantile(p, np.linspace(0.5, 0.999, 15))
    ts, td, total = search_thresholds(p, y, amt, C, cands)
    assert ts <= td
    assert np.isclose(total, tx_cost(y, amt, threshold_bands(p, ts, td), C).sum())
    # brute force over the same grid agrees
    brute = min(tx_cost(y, amt, threshold_bands(p, a, b), C).sum()
                for b in cands for a in cands if a <= b)
    assert np.isclose(total, brute)
