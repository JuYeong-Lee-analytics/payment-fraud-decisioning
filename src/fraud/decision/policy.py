"""Turn scores into approve / stepup / decline."""

import numpy as np

from fraud.decision.cost import DECISIONS, tx_cost


def rank_bands(score, decline_rate: float, stepup_rate: float) -> np.ndarray:
    """Top `decline_rate` of scores -> decline, next `stepup_rate` -> stepup, rest approve.
    Placeholder policy (fixed alert rate) so experiments compare ranking quality; exp-09 adds cost-based policies."""
    score = np.asarray(score)
    t_decline = np.quantile(score, 1 - decline_rate)
    t_stepup = np.quantile(score, 1 - decline_rate - stepup_rate)
    return np.select([score > t_decline, score > t_stepup], ["decline", "stepup"], "approve")


def threshold_bands(prob, t_stepup: float, t_decline: float) -> np.ndarray:
    """prob >= t_decline -> decline, >= t_stepup -> stepup. t_stepup == t_decline: no stepup band."""
    prob = np.asarray(prob)
    return np.select([prob >= t_decline, prob >= t_stepup], ["decline", "stepup"], "approve")


def action_costs(amount, c: dict) -> dict:
    """{decision: (cost if fraud, cost if legit)} per transaction."""
    n = len(amount)
    return {a: (tx_cost(np.ones(n), amount, np.full(n, a), c),
                tx_cost(np.zeros(n), amount, np.full(n, a), c)) for a in DECISIONS}


def expected_cost_decision(prob, amount, c: dict) -> np.ndarray:
    """Per transaction, the decision with the lowest expected cost p*cost_fraud + (1-p)*cost_legit.
    Needs calibrated prob; uses the amount, so a large payment is stepped up at a lower prob."""
    prob = np.asarray(prob, dtype=float)
    exp = np.stack([prob * f + (1 - prob) * l for f, l in action_costs(amount, c).values()])
    return np.array(DECISIONS)[exp.argmin(axis=0)]


def search_thresholds(prob, isfraud, amount, c: dict, candidates) -> tuple[float, float, float]:
    """Grid search (t_stepup <= t_decline) over candidate thresholds for the lowest total cost.
    Returns (t_stepup, t_decline, total_cost)."""
    prob, isfraud = np.asarray(prob), np.asarray(isfraud).astype(bool)
    real = {a: np.where(isfraud, f, l) for a, (f, l) in action_costs(amount, c).items()}
    cands = np.sort(np.unique(candidates))
    best = (np.inf, np.inf, np.inf)
    for i, td in enumerate(cands):
        dec = prob >= td
        for ts in cands[: i + 1]:
            step = ~dec & (prob >= ts)
            total = real["decline"][dec].sum() + real["stepup"][step].sum() + \
                real["approve"][~dec & ~step].sum()
            if total < best[2]:
                best = (float(ts), float(td), float(total))
    return best
