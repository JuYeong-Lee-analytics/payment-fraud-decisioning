"""Postgres connection helpers. Connection info comes from .env at the project root."""

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]


def pg_uri() -> str:
    # .env holds KEY=VALUE lines; parsed here to avoid adding python-dotenv
    env = dict(
        line.split("=", 1)
        for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.startswith("#")
    )
    return (
        f"postgresql://{env['POSTGRES_USER']}:{env['POSTGRES_PASSWORD']}"
        f"@localhost:{env['POSTGRES_PORT']}/{env['POSTGRES_DB']}"
    )


def query(sql: str) -> pl.DataFrame:
    return pl.read_database_uri(sql, pg_uri(), engine="adbc")
