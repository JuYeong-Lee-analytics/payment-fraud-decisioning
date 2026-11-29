"""Cost of approve / stepup / decline decisions under the assumptions in configs/base.yaml."""

import numpy as np

DECISIONS = ("approve", "stepup", "decline")


def tx_cost(isfraud, amount, decision, c: dict) -> np.ndarray:
    """Per-transaction cost. c = config['cost']."""
    isfraud = np.asarray(isfraud).astype(bool)
    amount = np.asarray(amount, dtype=float)
    decision = np.asarray(decision)
    assert np.isin(decision, DECISIONS).all(), "unknown decision"

    missed_fraud = amount + c["chargeback_fee"]                    # fraud approved
    false_decline = amount * c["margin_rate"] + c["churn_cost"]    # legit declined
    # step-up: fixed friction; fraud that gets through is missed, legit who abandon = false decline
    stepup = c["stepup_friction_cost"] + np.where(
        isfraud,
        (1 - c["stepup_fraud_stop_rate"]) * missed_fraud,
        c["stepup_legit_abandon_rate"] * false_decline,
    )
    approve = np.where(isfraud, missed_fraud, 0.0)
    decline = np.where(isfraud, 0.0, false_decline)
    return np.select([decision == "approve", decision == "stepup"], [approve, stepup], decline)


def cost_summary(isfraud, amount, decision, c: dict) -> dict:
    decision = np.asarray(decision)
    total = float(tx_cost(isfraud, amount, decision, c).sum())
    approve_all = float(tx_cost(isfraud, amount, np.full(len(decision), "approve"), c).sum())
    return {
        "total_cost": total,
        "cost_per_tx": total / len(decision),
        "approve_all_cost": approve_all,  # reference: no fraud control at all
        "cost_saving_vs_approve_all": 1 - total / approve_all,
        "alert_rate": float((decision != "approve").mean()),
        "stepup_rate": float((decision == "stepup").mean()),
        "decline_rate": float((decision == "decline").mean()),
    }
