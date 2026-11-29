"""exp-04: the tuned model (exp-05 params) WITHOUT pseudo-user-id features.

Question (Step 7): do uid features overstate performance? exp-05's gain over exp-02 came mostly
from users already seen in train (worklog 7-3). If that gain disappears without uid features,
the features are the cause; if it stays, it is model capacity (memorizing users via V/C/D columns).
Dropped: uid_* velocity features and device_n_users_before (counts distinct uids per device).
Card-level velocity (card1_*) stays. Same params and seed as exp-05, early stop on valid.

Run: uv run python -m fraud.models.no_uid
"""

import json

import lightgbm as lgb
from sklearn.metrics import average_precision_score

from fraud.config import load_config
from fraud.db import ROOT
from fraud.eval.harness import compare, load_features, run_eval, user_seen_groups
from fraud.models.baseline import log, make_decide, pandas_converter
from fraud.models.tune_lgbm import lgbm_params

UID_FEATURES = ("uid_", "device_n_users_before")


def main() -> None:
    cfg = load_config()
    exp05 = json.loads((ROOT / "experiments" / "exp-05.json").read_text(encoding="utf-8"))

    log("loading features")
    train, valid = load_features("train"), load_features("valid")
    drop = [c for c in train.columns if c.startswith(UID_FEATURES)]
    # n_prior (copy of uid_n_prior) stays: the harness needs it, baseline.features drops it
    train, valid = train.drop(drop), valid.drop(drop)
    log(f"dropped {len(drop)} uid features: {drop}")

    y_tr, y_va = train["isfraud"].to_numpy(), valid["isfraud"].to_numpy()
    params = lgbm_params(exp05["best_params"], y_tr)
    log(f"params (from exp-05): {params}")

    to_pd = pandas_converter(train)
    d_tr = lgb.Dataset(to_pd(train), y_tr, params={"feature_pre_filter": False})
    d_va = lgb.Dataset(to_pd(valid), y_va, reference=d_tr)
    log("training (valid PR-AUC printed every 200 trees, ~4 min)")
    booster = lgb.train(params, d_tr, num_boost_round=5000, valid_sets=[d_va], callbacks=[
        lgb.early_stopping(cfg["model"]["lgbm_early_stopping_rounds"], verbose=False),
        lgb.log_evaluation(200),
    ])
    log(f"best_iteration={booster.best_iteration}")

    def score(df):
        return booster.predict(to_pd(df), num_iteration=booster.best_iteration)

    pr_train = average_precision_score(y_tr, score(train))
    pr_valid = average_precision_score(y_va, score(valid))
    log(f"PR-AUC train={pr_train:.4f} valid={pr_valid:.4f} gap={pr_train - pr_valid:.4f}")

    r = run_eval("exp-04", "exp-05 params without pseudo-user-id features",
                 make_decide(score, "lgbm_no_uid"), valid, "valid")
    r.update(train_pr_auc=pr_train, best_iteration=booster.best_iteration, dropped=drop)
    (ROOT / "experiments" / "exp-04.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

    log("exp-05 (with uid) vs exp-04 (without)")
    for k in ("pr_auc", "recall_at_fpr", "amount_recall_at_fpr", "brier"):
        print(f"  {k:22s} {exp05['metrics'][k]:.4f} -> {r['metrics'][k]:.4f}")
    print(f"  {'cost_saving':22s} {exp05['cost']['cost_saving_vs_approve_all']:.4f}"
          f" -> {r['cost']['cost_saving_vs_approve_all']:.4f}")
    log(f"paired PR-AUC exp-04 - exp-05: {compare('exp-04', 'exp-05')}")
    log(f"paired PR-AUC exp-04 - exp-02: {compare('exp-04', 'exp-02')}")
    for e in ("exp-02", "exp-05", "exp-04"):
        log(f"{e} valid PR-AUC by user group (seen in train?)")
        print(user_seen_groups(e))


if __name__ == "__main__":
    main()
