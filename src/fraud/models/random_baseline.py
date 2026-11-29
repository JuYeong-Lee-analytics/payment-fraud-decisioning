"""exp-00: random scores, to check the evaluation harness end to end.

Expected: PR-AUC ~= fraud rate, recall@FPR1% ~= 1%, ROC-AUC ~= 0.5.
Run: uv run python -m fraud.models.random_baseline
"""

import json

import numpy as np
import polars as pl

from fraud.config import load_config
from fraud.decision.policy import rank_bands
from fraud.eval.harness import load_eval_frame, run_eval


def decide_random(df: pl.DataFrame) -> pl.DataFrame:
    cfg = load_config()
    score = np.random.default_rng(cfg["seed"]).random(df.height)
    d = cfg["decision"]
    return pl.DataFrame({
        "transactionid": df["transactionid"],
        "decision": rank_bands(score, d["placeholder_decline_rate"], d["placeholder_stepup_rate"]),
        "score": score,
        "reason": "random",
    })


if __name__ == "__main__":
    df = load_eval_frame("valid", "transactionid, isfraud, transactionamt, n_prior")
    r = run_eval("exp-00", "random scores (harness sanity check)", decide_random, df, "valid")
    print(json.dumps({k: r[k] for k in ("metrics", "cost", "by_history")}, indent=2))
