import pytest

from fraud.data.split import split_case_sql
from fraud.db import query

CFG = {"train_end_day": 10, "gap_days": 3, "valid_end_day": 20}


@pytest.mark.parametrize(
    "day, expected",
    [(1, "train"), (10, "train"), (11, "gap"), (13, "gap"), (14, "valid"), (20, "valid"),
     (21, "test")],
)
def test_split_boundaries(day, expected):
    # boundary days are inclusive on the left split
    assert query(f"select {split_case_sql(CFG, str(day))} as s")["s"][0] == expected


def test_split_rejects_non_increasing_days():
    with pytest.raises(AssertionError):
        split_case_sql({"train_end_day": 10, "gap_days": 15, "valid_end_day": 20})
