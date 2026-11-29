"""EDA queries on raw tables. Each function returns a small polars DataFrame."""

import polars as pl

from fraud.db import query

DAY = "floor(transactiondt / 86400)::int"


def overview() -> pl.DataFrame:
    """Row count, fraud count/rate, time span in days, identity join rate."""
    return query(f"""
        select count(*)                                        as n_tx,
               sum(t.isfraud)::int8                            as n_fraud,
               avg(t.isfraud)::float8                          as fraud_rate,
               min({DAY})                                      as first_day,
               max({DAY})                                      as last_day,
               avg((i.transactionid is not null)::int)::float8 as identity_rate
        from raw.train_transaction t
        left join raw.train_identity i using (transactionid)
    """)


def fraud_rate_by(period: str = "day") -> pl.DataFrame:
    """Fraud rate per day or week (day index = TransactionDT // 86400)."""
    bucket = {"day": DAY, "week": f"{DAY} / 7"}[period]
    return query(f"""
        select {bucket} as {period}, count(*) as n_tx, avg(isfraud)::float8 as fraud_rate
        from raw.train_transaction
        group by 1 order by 1
    """)


def fraud_rate_by_product() -> pl.DataFrame:
    return query("""
        select productcd, count(*) as n_tx,
               sum(isfraud)::int8 as n_fraud, avg(isfraud)::float8 as fraud_rate
        from raw.train_transaction
        group by 1 order by fraud_rate desc
    """)


def fraud_rate_by_identity() -> pl.DataFrame:
    """Fraud rate for transactions with vs without an identity row."""
    return query("""
        select (i.transactionid is not null) as has_identity,
               count(*) as n_tx, avg(t.isfraud)::float8 as fraud_rate
        from raw.train_transaction t
        left join raw.train_identity i using (transactionid)
        group by 1 order by 1
    """)


def null_rates(table: str = "train_transaction") -> pl.DataFrame:
    """Null rate of every column in raw.<table>, computed in one scan."""
    cols = query(f"""
        select column_name from information_schema.columns
        where table_schema = 'raw' and table_name = '{table}'
        order by ordinal_position
    """)["column_name"].to_list()
    exprs = ", ".join(f'1 - count("{c}")::float8 / count(*) as "{c}"' for c in cols)
    wide = query(f"select {exprs} from raw.{table}")
    return wide.transpose(include_header=True, header_name="col", column_names=["null_rate"])


def null_groups(prefix: str = "v", table: str = "train_transaction") -> pl.DataFrame:
    """Group columns starting with `prefix` by identical null rate (same missingness block)."""
    nr = null_rates(table).filter(pl.col("col").str.contains(f"^{prefix}\\d+$"))
    return (
        nr.with_columns(pl.col("null_rate").round(6))
        .group_by("null_rate")
        .agg(n_cols=pl.len(), cols=pl.col("col"))
        .sort("null_rate")
    )


# shortcut: community pseudo user id (card1 + addr1 + card start day), approximate; the dbt model int_pseudo_uid is the pipeline version
UID_CTE = f"""
    with tx as (
        select transactionid, transactiondt, isfraud,
               card1::text || '_' || coalesce(addr1::text, 'na') || '_'
                   || coalesce(({DAY} - floor(d1))::int::text, 'na') as uid
        from raw.train_transaction
    )
"""


def user_tx_counts() -> pl.DataFrame:
    """Users and transactions by number of transactions per pseudo user."""
    return query(UID_CTE + """
        , per_user as (
            select uid, count(*) as n, max(isfraud) as any_fraud from tx group by uid
        )
        select case when n = 1 then '1' when n < 5 then '2-4'
                    when n < 20 then '5-19' else '20+' end as tx_per_user,
               count(*) as n_users, sum(n)::int8 as n_tx,
               avg(any_fraud)::float8 as users_with_fraud_rate
        from per_user group by 1 order by min(n)
    """)


def user_fraud_concentration() -> pl.DataFrame:
    """Among users with 2+ tx and at least one fraud: how much of their activity is fraud."""
    return query(UID_CTE + """
        , per_user as (
            select uid, count(*) as n, avg(isfraud) as fr from tx group by uid
        )
        select count(*) as n_users,
               avg(fr)::float8 as mean_fraud_share,
               avg((fr = 1)::int)::float8 as all_fraud_rate
        from per_user where n >= 2 and fr > 0
    """)


def prior_history() -> pl.DataFrame:
    """Per transaction: how many earlier tx the same pseudo user has (sequence-model history)."""
    return query(UID_CTE + """
        , h as (
            select isfraud,
                   row_number() over (partition by uid order by transactiondt, transactionid) - 1
                       as n_prior
            from tx
        )
        select case when n_prior = 0 then '0' when n_prior < 5 then '1-4'
                    when n_prior < 20 then '5-19' else '20+' end as prior_tx,
               count(*) as n_tx, avg(isfraud)::float8 as fraud_rate
        from h group by 1 order by min(n_prior)
    """)


def amount_summary() -> pl.DataFrame:
    """TransactionAmt quantiles, fraud vs legit."""
    return query("""
        select isfraud,
               count(*) as n,
               percentile_cont(array[0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
                   within group (order by transactionamt) as quantiles,
               avg(transactionamt)::float8 as mean
        from raw.train_transaction
        group by 1 order by 1
    """)
