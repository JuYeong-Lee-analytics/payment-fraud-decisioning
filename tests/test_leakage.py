"""Leakage test: features of a transaction must not change when LATER data is removed.

Builds fct_features twice: on all data (normal schemas) and with every row after CUTOFF_DAY dropped
(schemas *_leaktest). For transactions up to CUTOFF_DAY the two must be identical.
Takes ~2 minutes (two dbt runs).
"""

import psycopg
import pytest
from dbt.cli.main import dbtRunner

from fraud.db import ROOT, pg_uri

CUTOFF_DAY = 120
SUFFIX = "_leaktest"
SCHEMAS = ["staging", "intermediate", "features"]


def dbt_run(vars_: str | None = None) -> None:
    args = ["run", "--select", "+fct_features", "--project-dir", str(ROOT / "fraud_features"),
            "--quiet"]  # profile from ~/.dbt/profiles.yml
    res = dbtRunner().invoke(args + (["--vars", vars_] if vars_ else []))
    assert res.success, res.exception


@pytest.fixture(scope="module")
def conn():
    dbt_run()
    dbt_run(f"{{cutoff_day: {CUTOFF_DAY}, schema_suffix: '{SUFFIX}'}}")
    with psycopg.connect(pg_uri()) as c:
        yield c
        for s in SCHEMAS:
            c.execute(f"drop schema if exists {s}{SUFFIX} cascade")
        c.commit()


def test_truncated_build_has_only_rows_up_to_cutoff(conn):
    n_trunc, max_day = conn.execute(
        f"select count(*), max(day) from features{SUFFIX}.fct_features").fetchone()
    n_full = conn.execute(
        f"select count(*) from features.fct_features where day <= {CUTOFF_DAY}").fetchone()[0]
    assert max_day == CUTOFF_DAY
    assert n_trunc == n_full


def test_past_features_unchanged_when_future_removed(conn):
    # rows (all columns) that differ between the truncated and the full build
    n_diff = conn.execute(f"""
        select count(*) from (
            select * from features{SUFFIX}.fct_features
            except
            select * from features.fct_features where day <= {CUTOFF_DAY}
        ) d
    """).fetchone()[0]
    assert n_diff == 0, f"{n_diff} transactions got different features when future rows were removed"
