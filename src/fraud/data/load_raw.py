"""Load raw IEEE-CIS train CSVs into Postgres schema `raw` (column names lowercased).

Run from the project root:  uv run python -m fraud.data.load_raw
"""

import polars as pl
import psycopg

from fraud.db import ROOT, pg_uri

RAW_DIR = ROOT / "data" / "raw"
TABLES = ["train_transaction", "train_identity"]


def main() -> None:
    uri = pg_uri()
    with psycopg.connect(uri, autocommit=True) as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS raw")

    for name in TABLES:
        # full-file schema inference: sparse columns would otherwise be mistyped
        df = pl.read_csv(RAW_DIR / f"{name}.csv", infer_schema_length=None)
        df = df.rename({c: c.lower() for c in df.columns})
        df.write_database(
            f"raw.{name}", uri, engine="adbc", if_table_exists="replace"
        )

        with psycopg.connect(uri) as conn:
            n_db = conn.execute(f"SELECT count(*) FROM raw.{name}").fetchone()[0]
        assert n_db == df.height, f"{name}: csv={df.height} db={n_db}"
        print(f"raw.{name}: {n_db:,} rows, {df.width} columns")


if __name__ == "__main__":
    main()
