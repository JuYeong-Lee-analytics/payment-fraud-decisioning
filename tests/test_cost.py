import pytest

from fraud.decision.cost import cost_summary, tx_cost

C = {
    "chargeback_fee": 20, "margin_rate": 0.1, "churn_cost": 10,
    "stepup_friction_cost": 1, "stepup_fraud_stop_rate": 0.7, "stepup_legit_abandon_rate": 0.1,
}
# every (label, decision) pair, all amounts 100
ISFRAUD = [1, 0, 1, 0, 1, 0]
DECISION = ["approve", "approve", "decline", "decline", "stepup", "stepup"]
AMOUNT = [100] * 6


def test_tx_cost_by_hand():
    expected = [
        120,              # fraud approved: 100 + fee 20
        0,                # legit approved
        0,                # fraud declined
        20,               # legit declined: 100 * 0.1 + churn 10
        1 + 0.3 * 120,    # fraud step-up: friction + 30% gets through = 37
        1 + 0.1 * 20,     # legit step-up: friction + 10% abandon = 3
    ]
    assert tx_cost(ISFRAUD, AMOUNT, DECISION, C).tolist() == pytest.approx(expected)


def test_cost_summary():
    s = cost_summary(ISFRAUD, AMOUNT, DECISION, C)
    assert s["total_cost"] == pytest.approx(180)
    assert s["approve_all_cost"] == pytest.approx(360)   # 3 frauds x 120
    assert s["cost_saving_vs_approve_all"] == pytest.approx(0.5)
    assert s["alert_rate"] == pytest.approx(4 / 6)


def test_unknown_decision_rejected():
    with pytest.raises(AssertionError):
        tx_cost([1], [100], ["block"], C)
