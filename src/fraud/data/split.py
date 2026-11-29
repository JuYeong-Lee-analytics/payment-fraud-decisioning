"""Time-based split: train / gap / valid / test by day index (TransactionDT // 86400)."""

import polars as pl

from fraud.config import load_config
from fraud.db import query

DAY = "floor(transactiondt / 86400)::int"


def split_case_sql(split_cfg: dict, day_expr: str = DAY) -> str:
    """SQL CASE expression mapping a day index to its split name."""
    train_end = split_cfg["train_end_day"]
    gap_end = train_end + split_cfg["gap_days"]
    valid_end = split_cfg["valid_end_day"]
    assert train_end < gap_end < valid_end, "split days must be increasing"
    return f"""case when {day_expr} <= {train_end} then 'train'
                    when {day_expr} <= {gap_end} then 'gap'
                    when {day_expr} <= {valid_end} then 'valid'
                    else 'test' end"""


def split_summary() -> pl.DataFrame:
    """Rows, share, fraud rate and day range per split."""
    case = split_case_sql(load_config()["split"])
    return query(f"""
        select {case} as split,
               min({DAY}) as first_day, max({DAY}) as last_day,
               count(*) as n_tx,
               (count(*)::float8 / sum(count(*)) over ()) as share,
               avg(isfraud)::float8 as fraud_rate,
               sum(transactionamt * isfraud)::float8 as fraud_amount
        from raw.train_transaction
        group by 1 order by min({DAY})
    """)
