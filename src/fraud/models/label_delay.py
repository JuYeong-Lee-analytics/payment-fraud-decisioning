"""exp-07 (Step 8): how much performance is lost when labels arrive late?

Chargebacks confirm fraud weeks after the payment, so at training time the most recent weeks
have no labels yet. We keep valid fixed (days 106-145) and end train `gap` days before it:
gap 0 (train 1-105, labels known instantly: unrealistic upper bound), 14 (1-91, the main split),
28 (1-77). Same exp-05 params; class weight recomputed per train window.
Trees fixed to exp-05's best_iteration, no early stopping: the tuned config's valid curve
plateaus around 200-400 trees, and early stopping there depended on row order (first run:
gap 14 stopped at 156 trees, 0.552 instead of 0.598). Fixed trees also keep valid out of training.
Valid is used instead of test so that test stays untouched until the final evaluation.

Run: uv run python -m fraud.models.label_delay
"""

import json
from itertools import pairwise

import lightgbm as lgb
import polars as pl
from sklearn.metrics import average_precision_score

from fraud.config import load_config
from fraud.db import ROOT, query
from fraud.eval.harness import compare, load_features, run_eval
from fraud.models.baseline import log, make_decide, pandas_converter
from fraud.models.tune_lgbm import lgbm_params


def main() -> None:
    cfg = load_config()
    s, ld = cfg["split"], cfg["label_delay"]
    valid_start = s["train_end_day"] + s["gap_days"] + 1
    exp05 = json.loads((ROOT / "experiments" / "exp-05.json").read_text(encoding="utf-8"))
    best, n_trees = exp05["best_params"], exp05["best_iteration"]

    log(f"loading features (all days up to valid start, and valid); {n_trees} trees per model")
    pre = query(f"""select *, uid_n_prior as n_prior from features.fct_features
                    where day < {valid_start} order by transactionid""")
    valid = load_features("valid")
    y_va = valid["isfraud"].to_numpy()
    week = ((valid["day"] - valid_start) // ld["week_days"]).to_numpy()

    summary = {}
    for gap in ld["gap_days"]:
        train_end = valid_start - 1 - gap
        train = pre.filter(pl.col("day") <= train_end)
        y_tr = train["isfraud"].to_numpy()
        exp_id = f"exp-07_gap{gap}"
        log(f"{exp_id}: train days 1-{train_end} ({train.height} rows, "
            f"fraud {y_tr.mean():.4f}), valid days {valid_start}-{s['valid_end_day']}")

        to_pd = pandas_converter(train)
        d_tr = lgb.Dataset(to_pd(train), y_tr, params={"feature_pre_filter": False})
        d_va = lgb.Dataset(to_pd(valid), y_va, reference=d_tr)
        # valid only printed for progress, not used to stop or select
        booster = lgb.train(lgbm_params(best, y_tr), d_tr, num_boost_round=n_trees,
                            valid_sets=[d_va], callbacks=[lgb.log_evaluation(500)])

        def score(df, booster=booster, to_pd=to_pd):
            return booster.predict(to_pd(df))

        r = run_eval(exp_id, f"exp-05 params, label gap {gap} days (train 1-{train_end})",
                     make_decide(score, exp_id), valid, "valid")
        sv = score(valid)
        r["by_week"] = {int(w): float(average_precision_score(y_va[week == w], sv[week == w]))
                        for w in sorted(set(week))}
        r.update(train_end_day=train_end, n_train=train.height, n_trees=n_trees)
        (ROOT / "experiments" / f"{exp_id}.json").write_text(json.dumps(r, indent=2),
                                                             encoding="utf-8")
        summary[gap] = r
        log(f"{exp_id}: PR-AUC {r['metrics']['pr_auc']:.4f}")

    log("summary (valid)")
    print(f"{'gap':>4s} {'train_end':>9s} {'n_train':>8s} {'pr_auc':>7s} {'recall@fpr':>10s} "
          f"{'amt_recall':>10s} {'cost_saving':>11s}  PR-AUC by valid week")
    for gap, r in summary.items():
        m = r["metrics"]
        weeks = " ".join(f"{v:.3f}" for v in r["by_week"].values())
        print(f"{gap:4d} {r['train_end_day']:9d} {r['n_train']:8d} {m['pr_auc']:7.4f} "
              f"{m['recall_at_fpr']:10.4f} {m['amount_recall_at_fpr']:10.4f} "
              f"{r['cost']['cost_saving_vs_approve_all']:11.4f}  {weeks}")
    for a, b in pairwise(summary):
        log(f"paired PR-AUC gap{a} - gap{b}: {compare(f'exp-07_gap{a}', f'exp-07_gap{b}')}")


if __name__ == "__main__":
    main()
