"""Final test evaluation (run once): exp-05 params retrained on recent data, Platt, cost policy.

Point-in-time as in production: at test start (day 146) labels are known only up to day 131
(14-day label gap). Model trains on days 1-117, Platt and the two-threshold policy are fit on
days 118-131 (scores the model has not seen), test = days 146-182.
Trees fixed to exp-05's best_iteration (2,138): no early stopping, nothing is tuned on test.
Main decision = per-transaction expected cost (exp-09 winner); other policies for comparison.

Run: uv run python -m fraud.models.final_test
"""

import json

import lightgbm as lgb
import numpy as np
import polars as pl

from fraud.config import load_config
from fraud.db import ROOT, query
from fraud.decision.cost import cost_summary
from fraud.decision.policy import (
    expected_cost_decision,
    rank_bands,
    search_thresholds,
    threshold_bands,
)
from fraud.eval.harness import load_features, run_eval
from fraud.eval.metrics import model_metrics
from fraud.models.baseline import log, pandas_converter
from fraud.models.calibrate import fit_calibrator
from fraud.models.tune_lgbm import lgbm_params


def main() -> None:
    cfg = load_config()
    s, c, pol = cfg["split"], cfg["cost"], cfg["policy"]
    test_start = s["valid_end_day"] + 1
    label_end = test_start - 1 - s["gap_days"]          # last day with known labels: 131
    train_end = label_end - cfg["final"]["calib_days"]  # 117
    exp05 = json.loads((ROOT / "experiments" / "exp-05.json").read_text(encoding="utf-8"))
    best, n_trees = exp05["best_params"], exp05["best_iteration"]

    log(f"train 1-{train_end}, calibrate {train_end + 1}-{label_end}, test {test_start}+")
    pre = query(f"""select *, uid_n_prior as n_prior from features.fct_features
                    where day <= {label_end} order by transactionid""")
    train = pre.filter(pl.col("day") <= train_end)
    calib = pre.filter(pl.col("day") > train_end)
    test = load_features("test")
    y_tr = train["isfraud"].to_numpy()
    log(f"rows: train {train.height} (fraud {y_tr.mean():.4f}), calib {calib.height}, "
        f"test {test.height}; {n_trees} trees")

    to_pd = pandas_converter(train)
    d_tr = lgb.Dataset(to_pd(train), y_tr, params={"feature_pre_filter": False})
    d_ca = lgb.Dataset(to_pd(calib), calib["isfraud"].to_numpy(), reference=d_tr)
    # calib only printed for progress (not test): nothing is selected on it here
    booster = lgb.train(lgbm_params(best, y_tr), d_tr, num_boost_round=n_trees,
                        valid_sets=[d_ca], callbacks=[lgb.log_evaluation(250)])
    booster.save_model(ROOT / "experiments" / "scores" / "final.lgbm.txt")

    raw_ca = booster.predict(to_pd(calib))
    y_ca, a_ca = calib["isfraud"].to_numpy(), calib["transactionamt"].to_numpy()
    platt = fit_calibrator("platt", raw_ca, y_ca)
    p_ca = platt(raw_ca)
    rates = np.geomspace(pol["grid_alert_rate_min"], pol["grid_alert_rate_max"], pol["grid_n"])
    ts, td, _ = search_thresholds(p_ca, y_ca, a_ca, c, np.quantile(p_ca, 1 - rates))
    log(f"calib: Platt fit, two thresholds stepup>={ts:.4f} decline>={td:.4f}")

    def decide(df):
        p = platt(booster.predict(to_pd(df)))
        return pl.DataFrame({"transactionid": df["transactionid"],
                             "decision": expected_cost_decision(p, df["transactionamt"], c),
                             "score": p, "reason": "final: exp-05 params + Platt, expected cost"})

    r = run_eval("final", f"TEST. exp-05 params, train 1-{train_end}, Platt {train_end + 1}-"
                 f"{label_end}, expected-cost decision", decide, test, "test")

    p_te = decide(test)["score"].to_numpy()
    y_te, a_te = test["isfraud"].to_numpy(), test["transactionamt"].to_numpy()
    d = cfg["decision"]
    r["policies"] = {
        "approve_all": cost_summary(y_te, a_te, np.full(len(y_te), "approve"), c),
        "placeholder_bands": cost_summary(y_te, a_te, rank_bands(
            p_te, d["placeholder_decline_rate"], d["placeholder_stepup_rate"]), c),
        "two_thresholds": {**cost_summary(y_te, a_te, threshold_bands(p_te, ts, td), c),
                           "t_stepup": ts, "t_decline": td},
        "expected_cost": r["cost"],
    }

    # users seen in the model's training window vs new: the honest number is the new-user one
    uid = query("select transactionid, uid, isfraud, day from intermediate.int_pseudo_uid "
                "join staging.stg_transactions using (transactionid)")
    seen = (uid.filter(pl.col("day") <= train_end).group_by("uid")
            .agg(train_fraud=pl.col("isfraud").max()))
    g = (test.select("transactionid", "isfraud", "transactionamt")
         .with_columns(score=p_te)
         .join(uid.select("transactionid", "uid"), on="transactionid")
         .join(seen, on="uid", how="left"))
    assert g.height == test.height
    r["by_user_seen"] = {
        name: {"n": part.height, "fraud_rate": float(part["isfraud"].mean()),
               **model_metrics(part["isfraud"], part["score"], part["transactionamt"],
                               cfg["eval"]["fpr_target"])}
        for name, part in [("new", g.filter(pl.col("train_fraud").is_null())),
                           ("seen_no_fraud", g.filter(pl.col("train_fraud") == 0)),
                           ("seen_fraud", g.filter(pl.col("train_fraud") == 1))]}
    r.update(train_end_day=train_end, calib_days=[train_end + 1, label_end], n_trees=n_trees,
             n_train=train.height, n_calib=calib.height)
    (ROOT / "experiments" / "final.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

    m, ci = r["metrics"], r["pr_auc_ci95"]
    log("TEST results")
    print(f"PR-AUC {m['pr_auc']:.4f} (95% {ci['low']:.4f}-{ci['high']:.4f}), "
          f"recall@FPR1% {m['recall_at_fpr']:.4f}, amount recall {m['amount_recall_at_fpr']:.4f}, "
          f"brier {m['brier']:.4f}")
    print(f"\n{'policy':18s} {'cost':>10s} {'saving':>7s} {'stepup':>7s} {'decline':>8s}")
    for name, pc in r["policies"].items():
        print(f"{name:18s} {pc['total_cost']:10,.0f} {pc['cost_saving_vs_approve_all']:7.1%} "
              f"{pc['stepup_rate']:7.2%} {pc['decline_rate']:8.2%}")
    print(f"\n{'user group':14s} {'n':>7s} {'fraud':>6s} {'pr_auc':>7s}")
    for name, u in r["by_user_seen"].items():
        print(f"{name:14s} {u['n']:7d} {u['fraud_rate']:6.3f} {u['pr_auc']:7.4f}")
    print("\nby history: " + ", ".join(f"{b} {v['pr_auc']:.3f}"
                                       for b, v in r["by_history"].items()))
    print("saved experiments/final.json")


if __name__ == "__main__":
    main()
