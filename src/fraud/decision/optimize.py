"""exp-09 (Step 10): which decision policy on the calibrated exp-05 score costs least?

Policies: approve all, placeholder bands (top 1% decline, next 4% stepup), one threshold
(decline only), two thresholds (grid search), and per-transaction expected-cost decision
(no search: uses calibrated prob and the amount).
Platt and thresholds are fit on early valid (days <= calibration.fit_end_day) and evaluated on
late valid, so the reported cost is not tuned on the rows it is measured on. (exp-05 itself was
early-stopped on all of valid: late-valid numbers are slightly optimistic, as in exp-06.)
Sensitivity: each cost assumption swapped to a low / high value, policies refit, re-evaluated.

Run: uv run python -m fraud.decision.optimize
"""

import json
from datetime import date

import numpy as np
import polars as pl

from fraud.config import load_config
from fraud.db import ROOT, query
from fraud.decision.cost import cost_summary, tx_cost
from fraud.decision.policy import (
    expected_cost_decision,
    rank_bands,
    search_thresholds,
    threshold_bands,
)
from fraud.models.calibrate import fit_calibrator


def fit_policies(p, y, amt, c, cands) -> dict:
    """Fit the threshold policies on (p, y, amt); return {name: decide(p, amt)}."""
    one = min(cands, key=lambda t: tx_cost(y, amt, threshold_bands(p, t, t), c).sum())
    ts, td, _ = search_thresholds(p, y, amt, c, cands)
    return {
        "one_threshold": (lambda q, a: threshold_bands(q, one, one), {"t_decline": float(one)}),
        "two_thresholds": (lambda q, a: threshold_bands(q, ts, td),
                           {"t_stepup": ts, "t_decline": td}),
        "expected_cost": (lambda q, a: expected_cost_decision(q, a, c), {}),
    }


def evaluate(fit, ev, c, pol_cfg, d_cfg) -> dict:
    p_fit, y_fit, a_fit = fit
    p, y, a = ev
    rates = np.geomspace(pol_cfg["grid_alert_rate_min"], pol_cfg["grid_alert_rate_max"],
                         pol_cfg["grid_n"])
    cands = np.quantile(p_fit, 1 - rates)
    out = {"approve_all": {**cost_summary(y, a, np.full(len(p), "approve"), c), "params": {}},
           "placeholder_bands": {**cost_summary(y, a, rank_bands(
               p, d_cfg["placeholder_decline_rate"], d_cfg["placeholder_stepup_rate"]), c),
               "params": {}}}
    for name, (decide, params) in fit_policies(p_fit, y_fit, a_fit, c, cands).items():
        dec = decide(p, a)
        caught = (dec != "approve") & (y == 1)
        out[name] = {**cost_summary(y, a, dec, c), "params": params,
                     "fraud_amount_alerted": float(a[caught].sum() / a[y == 1].sum())}
    return out


def main() -> None:
    cfg = load_config()
    cal, pol = cfg["calibration"], cfg["policy"]
    scores = pl.read_parquet(ROOT / "experiments" / "scores" / f"{cal['model_exp']}.parquet")
    d = scores.join(query("select transactionid, day from staging.stg_transactions"),
                    on="transactionid")
    assert d.height == scores.height
    early = d.filter(pl.col("day") <= cal["fit_end_day"])
    late = d.filter(pl.col("day") > cal["fit_end_day"])
    platt = fit_calibrator("platt", early["score"], early["isfraud"])

    def arrays(part):
        return (platt(part["score"]), part["isfraud"].to_numpy(),
                part["transactionamt"].to_numpy())

    fit, ev = arrays(early), arrays(late)
    print(f"fit: early valid {early.height} rows, evaluate: late valid {late.height} rows")

    main_res = evaluate(fit, ev, cfg["cost"], pol, cfg["decision"])
    print(f"\n{'policy':18s} {'cost':>10s} {'saving':>7s} {'stepup':>7s} {'decline':>8s}  params")
    for name, r in main_res.items():
        print(f"{name:18s} {r['total_cost']:10,.0f} {r['cost_saving_vs_approve_all']:7.1%} "
              f"{r['stepup_rate']:7.2%} {r['decline_rate']:8.2%}  "
              + " ".join(f"{k}={v:.4f}" for k, v in r["params"].items()))

    sens = []
    print(f"\nsensitivity (saving vs approve-all, late valid)\n{'assumption':28s} "
          f"{'bands':>7s} {'two_thr':>8s} {'exp_cost':>9s}")
    for key, values in pol["sensitivity"].items():
        for v in values:
            r = evaluate(fit, ev, {**cfg["cost"], key: v}, pol, cfg["decision"])
            row = {"assumption": key, "value": v,
                   **{n: {k: r[n][k] for k in ("total_cost", "cost_saving_vs_approve_all",
                                               "stepup_rate", "decline_rate", "params")}
                      for n in ("placeholder_bands", "two_thresholds", "expected_cost")}}
            sens.append(row)
            print(f"{key + '=' + str(v):28s} "
                  + " ".join(f"{row[n]['cost_saving_vs_approve_all']:8.1%}"
                             for n in ("placeholder_bands", "two_thresholds", "expected_cost")))

    out = {"exp_id": "exp-09", "date": date.today().isoformat(),
           "description": f"decision policies on Platt-calibrated {cal['model_exp']} scores; "
                          f"fit on valid days <= {cal['fit_end_day']}, evaluate on later valid",
           "split": "valid (late)", "n_fit": early.height, "n_eval": late.height,
           "policies": main_res, "sensitivity": sens,
           "config": {"cost": cfg["cost"], "policy": pol}}
    (ROOT / "experiments" / "exp-09.json").write_text(json.dumps(out, indent=2),
                                                      encoding="utf-8")
    print("\nsaved experiments/exp-09.json")


if __name__ == "__main__":
    main()
