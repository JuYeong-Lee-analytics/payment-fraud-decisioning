"""exp-05: short Optuna search for LightGBM (incl. class weight), objective = valid PR-AUC.

Features = exp-03b set (all 339 V + velocity/device). Each trial trains with early stopping on valid.
The best params are retrained once and evaluated with the harness.
Note: tuning, early stopping and (later) thresholds all use valid -> valid scores are optimistic;
test is evaluated once at the very end.

Run: uv run python -m fraud.models.tune_lgbm
Resumable: trials are stored in experiments/scores/optuna.db (local). Ctrl+C and rerun to continue;
delete that file to start the search over.
"""

import json
import math

import lightgbm as lgb
import optuna
import polars as pl
from sklearn.metrics import average_precision_score

from fraud.config import load_config
from fraud.db import ROOT
from fraud.eval.harness import load_features, run_eval
from fraud.models.baseline import log, make_decide, pandas_converter


def lgbm_params(trial_params: dict, y_train) -> dict:
    """Optuna params (class_weight as none/sqrt/balanced) -> LightGBM params.
    The weight is the train legit:fraud ratio (or its sqrt), so it follows the train window."""
    cfg = load_config()
    neg_pos = (y_train == 0).sum() / (y_train == 1).sum()
    p = dict(trial_params)
    p["scale_pos_weight"] = {"none": 1.0, "sqrt": math.sqrt(neg_pos),
                             "balanced": neg_pos}[p.pop("class_weight")]
    return {"objective": "binary", "metric": "average_precision", "verbose": -1,
            "seed": cfg["seed"], "learning_rate": cfg["tuning"]["learning_rate"],
            "bagging_freq": 1, **p}


def main() -> None:
    cfg = load_config()
    log("loading features (exp-03b set: all V + velocity/device)")
    train, valid = load_features("train"), load_features("valid")
    to_pd = pandas_converter(train)
    X_tr, X_va = to_pd(train), to_pd(valid)
    y_tr, y_va = train["isfraud"].to_numpy(), valid["isfraud"].to_numpy()
    # build the binned datasets once and reuse them in every trial
    # feature_pre_filter=False: allows changing min_child_samples between trials
    d_tr = lgb.Dataset(X_tr, y_tr, params={"feature_pre_filter": False}, free_raw_data=False)
    d_va = lgb.Dataset(X_va, y_va, reference=d_tr, free_raw_data=False)

    neg_pos = (y_tr == 0).sum() / (y_tr == 1).sum()  # ~28 legit per fraud in train
    log(f"train {X_tr.shape}, legit:fraud = {neg_pos:.1f}:1")

    def params_of(trial_params: dict) -> dict:
        return lgbm_params(trial_params, y_tr)

    def train_once(params: dict) -> lgb.Booster:
        return lgb.train(
            params, d_tr, num_boost_round=5000, valid_sets=[d_va],
            callbacks=[lgb.early_stopping(cfg["model"]["lgbm_early_stopping_rounds"],
                                          verbose=False)],
        )

    def objective(trial: optuna.Trial) -> float:
        trial_params = {
            "class_weight": trial.suggest_categorical("class_weight",
                                                      ["none", "sqrt", "balanced"]),
            "num_leaves": trial.suggest_int("num_leaves", 16, 256, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 500, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.2, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        }
        booster = train_once(params_of(trial_params))
        trial.set_user_attr("best_iteration", booster.best_iteration)
        return booster.best_score["valid_0"]["average_precision"]

    def log_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        p = trial.params
        log(f"trial {trial.number:2d}: valid PR-AUC={trial.value:.4f} "
            f"(best {study.best_value:.4f}) trees={trial.user_attrs['best_iteration']} "
            f"weight={p['class_weight']} leaves={p['num_leaves']} "
            f"min_child={p['min_child_samples']} feat_frac={p['feature_fraction']:.2f} "
            f"bag_frac={p['bagging_fraction']:.2f} l2={p['lambda_l2']:.3f}")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # trials are saved to SQLite one by one: stop anytime (Ctrl+C) and rerun to continue
    storage = ROOT / "experiments" / "scores" / "optuna.db"
    storage.parent.mkdir(exist_ok=True)
    study = optuna.create_study(
        study_name="exp-05", storage=f"sqlite:///{storage.as_posix()}", load_if_exists=True,
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg["seed"]),
    )
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not study.trials:
        # first trial = LightGBM defaults (no class weight), so the gain over defaults is visible
        study.enqueue_trial({"class_weight": "none", "num_leaves": 31, "min_child_samples": 20,
                             "feature_fraction": 1.0, "bagging_fraction": 1.0, "lambda_l2": 1e-3})
    n_trials = cfg["tuning"]["n_trials"]
    remaining = max(n_trials - len(done), 0)
    log(f"Optuna: {n_trials} trials total, {len(done)} already done, {remaining} to go")
    for t in done:
        log(f"(saved) trial {t.number:2d}: valid PR-AUC={t.value:.4f} params={t.params}")
    study.optimize(objective, n_trials=remaining, callbacks=[log_trial])

    trials = study.trials_dataframe(attrs=("number", "value", "params", "state"))
    trials = trials[trials["state"] == "COMPLETE"]
    log("best valid PR-AUC per class weight")
    print(pl.from_pandas(trials).group_by("params_class_weight")
          .agg(pl.len().alias("n_trials"), pl.col("value").max().alias("best_pr_auc"))
          .sort("best_pr_auc", descending=True))

    log(f"best params: {study.best_params}")
    booster = train_once(params_of(study.best_params))

    def score(df: pl.DataFrame):
        return booster.predict(to_pd(df), num_iteration=booster.best_iteration)

    pr_train = average_precision_score(y_tr, score(train))
    pr_valid = average_precision_score(y_va, score(valid))
    log(f"PR-AUC train={pr_train:.4f} valid={pr_valid:.4f} gap={pr_train - pr_valid:.4f}")

    r = run_eval("exp-05", f"LightGBM tuned (Optuna {n_trials} trials), exp-03b features",
                 make_decide(score, "lgbm_tuned"), valid, "valid")
    r.update(train_pr_auc=pr_train, best_params=study.best_params,
             best_iteration=booster.best_iteration)
    (ROOT / "experiments" / "exp-05.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    booster.save_model(str(ROOT / "experiments" / "scores" / "exp-05.lgbm.txt"))

    log("exp-03b (defaults) vs exp-05 (tuned)")
    base = json.loads((ROOT / "experiments" / "exp-03b.json").read_text(encoding="utf-8"))
    for k in ("pr_auc", "recall_at_fpr", "amount_recall_at_fpr", "brier"):
        print(f"  {k:22s} {base['metrics'][k]:.4f} -> {r['metrics'][k]:.4f}")
    print(f"  {'cost_saving':22s} {base['cost']['cost_saving_vs_approve_all']:.4f}"
          f" -> {r['cost']['cost_saving_vs_approve_all']:.4f}")
    print(f"  PR-AUC 95% interval: {r['pr_auc_ci95']}")


if __name__ == "__main__":
    main()
