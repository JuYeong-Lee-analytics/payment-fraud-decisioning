import polars as pl

from fraud.data.select_v import select_v


def test_drops_near_duplicate_keeps_independent():
    df = pl.DataFrame({
        "v1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "v2": [2.0, 4.0, 6.0, 8.0, 10.1],   # ~ v1 * 2 -> dropped
        "v3": [5.0, 1.0, 4.0, 2.0, 3.0],    # unrelated -> kept
        "v4": [1.0, 1.0, 1.0, 1.0, 1.0],    # constant (NaN corr) -> kept, alone in its group
    })
    keep = select_v(df, [["v1", "v2", "v3"], ["v4"]], threshold=0.75)
    assert len({"v1", "v2"} & set(keep)) == 1
    assert "v3" in keep and "v4" in keep
