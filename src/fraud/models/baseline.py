"""Step 5 baselines on raw columns only: exp-01 logistic regression, exp-02 LightGBM.

Train on `train`, early-stop / evaluate on `valid`.
Run: uv run python -m fraud.models.baseline
"""

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import polars.selectors as cs
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud.config import load_config
from fraud.decision.policy import rank_bands
from fraud.eval.harness import load_eval_frame, run_eval

# not features: keys/label, raw time axis and day index (would only encode the date), harness helper
NON_FEATURES = ["transactionid", "isfraud", "transactiondt", "day", "n_prior"]


def features(df: pl.DataFrame) -> pl.DataFrame:
    return df.drop(NON_FEATURES, strict=False).with_columns(cs.numeric().cast(pl.Float32))


def make_decide(score_fn, reason: str):
    """Wrap a scoring function into the common decide(df) interface."""
    d = load_config()["decision"]

    def decide(df: pl.DataFrame) -> pl.DataFrame:
        score = score_fn(df)
        return pl.DataFrame({
            "transactionid": df["transactionid"],
            "decision": rank_bands(score, d["placeholder_decline_rate"],
                                   d["placeholder_stepup_rate"]),
            "score": score,
            "reason": reason,
        })

    return decide


def fit_logreg(train: pl.DataFrame):
    X = features(train)
    cats = X.select(cs.string()).columns
    nums = [c for c in X.columns if c not in cats]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
        # rare categories (<100 rows) pooled into one "infrequent" column
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100), cats),
    ])
    model = make_pipeline(pre, LogisticRegression(max_iter=1000))

    def to_pd(df):  # nulls in strings become their own category
        return features(df).with_columns(cs.string().fill_null("missing")).to_pandas()

    model.fit(to_pd(train), train["isfraud"].to_numpy())
    return lambda df: model.predict_proba(to_pd(df))[:, 1]


def pandas_converter(train: pl.DataFrame):
    """polars -> pandas features with string columns as categoricals.
    Categories are fixed from train; unseen values in valid/test become NaN."""
    X_train = features(train)
    categories = {c: X_train[c].drop_nulls().unique().sort().to_list()
                  for c in X_train.select(cs.string()).columns}

    def to_pd(df: pl.DataFrame) -> pd.DataFrame:
        p = features(df).to_pandas()
        for c, levels in categories.items():
            p[c] = pd.Categorical(p[c].where(p[c].isin(levels)), categories=levels)
        return p

    return to_pd


def fit_lgbm(train: pl.DataFrame, valid: pl.DataFrame):
    cfg = load_config()
    to_pd = pandas_converter(train)
    model = lgb.LGBMClassifier(
        n_estimators=5000, metric="average_precision", random_state=cfg["seed"], verbose=-1
    )
    model.fit(
        to_pd(train), train["isfraud"].to_numpy(),
        eval_X=to_pd(valid), eval_y=valid["isfraud"].to_numpy(),
        callbacks=[
            lgb.early_stopping(cfg["model"]["lgbm_early_stopping_rounds"], verbose=True),
            lgb.log_evaluation(50),  # print valid PR-AUC every 50 trees
        ],
    )
    print(f"[lgbm] best_iteration={model.best_iteration_}")
    return lambda df: model.predict_proba(to_pd(df))[:, 1], model


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


if __name__ == "__main__":
    log("loading train/valid from Postgres")
    train, valid = load_eval_frame("train"), load_eval_frame("valid")
    log(f"train {train.shape}, valid {valid.shape}, fraud rate "
        f"{train['isfraud'].mean():.4f} / {valid['isfraud'].mean():.4f}")

    log("exp-02 LightGBM: training (valid PR-AUC printed every 50 trees)")
    lgbm_score, lgbm_model = fit_lgbm(train, valid)
    log("exp-02 LightGBM: evaluating")
    r2 = run_eval("exp-02", "LightGBM, raw columns, default params, early stop on valid",
                  make_decide(lgbm_score, "lgbm_raw"), valid, "valid")
    imp = pl.DataFrame({"feature": lgbm_model.feature_name_,
                        "gain": lgbm_model.booster_.feature_importance("gain")})
    log("top 15 features by gain")
    print(imp.sort("gain", descending=True).head(15))

    log("exp-01 logistic regression: training (can take several minutes)")
    r1 = run_eval("exp-01", "logistic regression, raw columns (median impute, scale, one-hot)",
                  make_decide(fit_logreg(train), "logreg_raw"), valid, "valid")

    for r in (r1, r2):
        print(r["exp_id"], json.dumps({"metrics": r["metrics"], "cost": r["cost"]}, indent=1))
        print({b: round(m.get("pr_auc", np.nan), 4) for b, m in r["by_history"].items()})
