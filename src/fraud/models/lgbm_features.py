"""LightGBM on the dbt feature table, as a 2x2 ablation (same settings as exp-02: default params,
early stop on valid), so each difference is caused by one change only.

                    no new features      + velocity / device sharing (18)
    all 339 V       exp-02 (raw table)   exp-03b
    138 V           exp-03c              exp-03

Run: uv run python -m fraud.models.lgbm_features exp-03b
     uv run python -m fraud.models.lgbm_features exp-03c
"""

import json
import sys

import polars as pl
import yaml
from sklearn.metrics import average_precision_score

from fraud.db import ROOT
from fraud.eval.harness import load_features, run_eval
from fraud.models.baseline import fit_lgbm, log, make_decide

NEW_FEATURE_PREFIXES = ("card1_", "uid_", "device_n_users_before")

VARIANTS = {  # exp_id: (reduce V?, add new features?, description)
    "exp-03": (True, True, "LightGBM, 138 V + velocity/device features"),
    "exp-03b": (False, True, "LightGBM, all 339 V + velocity/device features"),
    "exp-03c": (True, False, "LightGBM, 138 V, no new features"),
}


def select_columns(df: pl.DataFrame, reduce_v: bool, add_new: bool) -> pl.DataFrame:
    v_keep = set(yaml.safe_load((ROOT / "configs" / "v_selected.yaml").read_text())["v_selected"])
    drop = []
    for c in df.columns:
        is_v = c[0] == "v" and c[1:].isdigit()
        if (reduce_v and is_v and c not in v_keep) or (not add_new and c.startswith(NEW_FEATURE_PREFIXES)):
            drop.append(c)
    # n_prior stays: the harness needs it for per-history metrics (baseline.features drops it)
    return df.drop(drop)


if __name__ == "__main__":
    exp_id = sys.argv[1] if len(sys.argv) > 1 else "exp-03b"
    reduce_v, add_new, description = VARIANTS[exp_id]

    log(f"{exp_id}: {description}")
    train = select_columns(load_features("train"), reduce_v, add_new)
    valid = select_columns(load_features("valid"), reduce_v, add_new)
    n_v = sum(c[0] == "v" and c[1:].isdigit() for c in train.columns)
    log(f"train {train.shape}, valid {valid.shape}, V columns={n_v}, new features={add_new}")

    log("training (valid PR-AUC printed every 50 trees)")
    score, model = fit_lgbm(train, valid)

    # over/underfitting check: a large train-valid gap means the model memorized train
    pr_train = average_precision_score(train["isfraud"], score(train))
    pr_valid = average_precision_score(valid["isfraud"], score(valid))
    log(f"PR-AUC train={pr_train:.4f} valid={pr_valid:.4f} gap={pr_train - pr_valid:.4f}")

    r = run_eval(exp_id, description, make_decide(score, exp_id), valid, "valid")
    r["train_pr_auc"] = pr_train
    (ROOT / "experiments" / f"{exp_id}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

    imp = pl.DataFrame({"feature": model.feature_name_,
                        "gain": model.booster_.feature_importance("gain")})
    imp = imp.sort("gain", descending=True).with_row_index("rank", offset=1)
    log("top 15 features by gain")
    print(imp.head(15))
    if add_new:
        log("rank of the new features")
        new_pattern = "^(" + "|".join(NEW_FEATURE_PREFIXES) + ")"
        print(imp.filter(pl.col("feature").str.contains(new_pattern)))

    exp02 = json.loads((ROOT / "experiments" / "exp-02.json").read_text(encoding="utf-8"))
    log(f"exp-02 (raw) vs {exp_id}")
    for k in ("pr_auc", "recall_at_fpr", "amount_recall_at_fpr", "brier"):
        print(f"  {k:22s} {exp02['metrics'][k]:.4f} -> {r['metrics'][k]:.4f}")
    print(f"  {'cost_saving':22s} {exp02['cost']['cost_saving_vs_approve_all']:.4f}"
          f" -> {r['cost']['cost_saving_vs_approve_all']:.4f}")
    print("  by_history PR-AUC:",
          {b: round(m.get("pr_auc", float("nan")), 4) for b, m in r["by_history"].items()})
