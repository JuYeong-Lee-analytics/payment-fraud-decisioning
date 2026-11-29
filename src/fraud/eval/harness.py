"""Run a decide(df) function on one split and save metrics + cost to experiments/<exp_id>.json.

decide(df) must return a DataFrame with columns [transactionid, decision, score, reason].
"""

import json
from datetime import date
from itertools import pairwise

import polars as pl

from fraud.config import load_config
from fraud.data.split import split_case_sql
from fraud.db import ROOT, query
from fraud.decision.cost import cost_summary
from fraud.eda import UID_CTE
from fraud.eval.metrics import bootstrap_pr_auc, model_metrics


def load_eval_frame(split: str, columns: str = "*") -> pl.DataFrame:
    """Rows of one split (transaction + identity) with n_prior (earlier tx of the same pseudo user).
    `using (transactionid)` makes `*` return transactionid once."""
    case = split_case_sql(load_config()["split"], "floor(t.transactiondt / 86400)::int")
    return query(UID_CTE + f"""
        , hist as (
            select transactionid,
                   row_number() over (partition by uid order by transactiondt, transactionid) - 1
                       as n_prior
            from tx
        )
        select {columns}
        from raw.train_transaction t
        join hist h using (transactionid)
        left join raw.train_identity i using (transactionid)
        where {case} = '{split}'
    """)


def load_features(split: str) -> pl.DataFrame:
    """Rows of one split from the dbt table features.fct_features (+ n_prior for the harness)."""
    case = split_case_sql(load_config()["split"], "day")
    return query(f"""
        select *, uid_n_prior as n_prior
        from features.fct_features
        where {case} = '{split}'
        order by transactionid  -- fixed row order: LightGBM bagging depends on it
    """)


def history_bucket(n_prior: pl.Expr, edges: list[int]) -> pl.Expr:
    """[0, 1, 5] -> '0', '1-4', '5+'."""
    expr = pl.lit(f"{edges[-1]}+")
    for lo, hi in reversed(list(pairwise(edges))):
        label = str(lo) if hi - lo == 1 else f"{lo}-{hi - 1}"
        expr = pl.when(n_prior < hi).then(pl.lit(label)).otherwise(expr)
    return expr


def run_eval(exp_id: str, description: str, decide, df: pl.DataFrame, split: str) -> dict:
    cfg = load_config()
    out = decide(df)
    assert set(out.columns) >= {"transactionid", "decision", "score", "reason"}
    assert out.height == df.height, "decide must return one row per transaction"
    d = df.select("transactionid", "isfraud", "transactionamt", "n_prior").join(
        out, on="transactionid"
    )

    fpr = cfg["eval"]["fpr_target"]
    d = d.with_columns(bucket=history_bucket(pl.col("n_prior"), cfg["eval"]["history_buckets"]))
    result = {
        "exp_id": exp_id,
        "date": date.today().isoformat(),
        "description": description,
        "split": split,
        "metrics": model_metrics(d["isfraud"], d["score"], d["transactionamt"], fpr),
        "cost": cost_summary(d["isfraud"], d["transactionamt"], d["decision"], cfg["cost"]),
        "by_history": {
            b: model_metrics(g["isfraud"], g["score"], g["transactionamt"], fpr)
            for (b,), g in d.group_by("bucket", maintain_order=True)
        },
        "pr_auc_ci95": bootstrap_pr_auc(d["isfraud"], d["score"], cfg["eval"]["bootstrap_n"],
                                        cfg["seed"]),
        "config": {"cost": cfg["cost"], "fpr_target": fpr},
    }
    path = ROOT / "experiments" / f"{exp_id}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    # transaction-level scores stay local (gitignored): derived from competition data
    scores = ROOT / "experiments" / "scores" / f"{exp_id}.parquet"
    scores.parent.mkdir(exist_ok=True)
    d.select("transactionid", "isfraud", "transactionamt", "score").write_parquet(scores)
    return result


def compare(exp_a: str, exp_b: str) -> dict:
    """Paired bootstrap of PR-AUC(a) - PR-AUC(b) on the same transactions."""
    cfg = load_config()
    a = pl.read_parquet(ROOT / "experiments" / "scores" / f"{exp_a}.parquet")
    b = pl.read_parquet(ROOT / "experiments" / "scores" / f"{exp_b}.parquet")
    d = a.join(b.select("transactionid", score_b="score"), on="transactionid")
    assert d.height == a.height == b.height, "experiments were scored on different rows"
    diff = (model_metrics(d["isfraud"], d["score"], d["transactionamt"])["pr_auc"]
            - model_metrics(d["isfraud"], d["score_b"], d["transactionamt"])["pr_auc"])
    ci = bootstrap_pr_auc(d["isfraud"], d["score"], cfg["eval"]["bootstrap_n"], cfg["seed"],
                          score_b=d["score_b"])
    return {"diff": diff, **ci, "significant": not (ci["low"] <= 0 <= ci["high"])}


def user_seen_groups(exp_id: str) -> pl.DataFrame:
    """valid PR-AUC of an experiment's scores, by whether the pseudo user appeared in train
    (and had fraud there): how much of the performance is recognizing already-known users."""
    case = split_case_sql(load_config()["split"], "s.day")
    uids = query(f"""
        select u.transactionid, u.uid, s.isfraud, {case} as split
        from intermediate.int_pseudo_uid u join staging.stg_transactions s using (transactionid)
    """)
    train_uid = (uids.filter(pl.col("split") == "train")
                 .group_by("uid").agg(train_fraud=pl.col("isfraud").max()))
    scores = pl.read_parquet(ROOT / "experiments" / "scores" / f"{exp_id}.parquet")
    d = (scores.join(uids.select("transactionid", "uid"), on="transactionid")
         .join(train_uid, on="uid", how="left")
         .with_columns(group=pl.when(pl.col("train_fraud").is_null()).then(pl.lit("1_new"))
                       .when(pl.col("train_fraud") == 0).then(pl.lit("2_seen_no_fraud"))
                       .otherwise(pl.lit("3_seen_fraud"))))
    assert d.height == scores.height
    rows = [{"group": g, "n": part.height, "fraud_rate": part["isfraud"].mean(),
             "pr_auc": model_metrics(part["isfraud"], part["score"],
                                     part["transactionamt"]).get("pr_auc")}
            for (g,), part in sorted(d.group_by("group"))]
    return pl.DataFrame(rows)


if __name__ == "__main__":  # uv run python -m fraud.eval.harness exp-05 exp-02
    import sys

    print(json.dumps(compare(sys.argv[1], sys.argv[2]), indent=2))
