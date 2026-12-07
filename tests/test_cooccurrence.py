"""共现统计测试（§6.4）。"""

import math

import numpy as np
import pandas as pd

from src.statistics import cooccurrence as C


def make_df(draws: list[tuple]) -> pd.DataFrame:
    rows = []
    for i, (reds, blue) in enumerate(draws, 1):
        r = {"issue": f"2026{i:03d}", "draw_date": None, "blue": blue}
        for j, v in enumerate(reds, 1):
            r[f"red_{j}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


def test_matrix_shape_and_diagonal():
    df = make_df([((1, 2, 3, 4, 5, 6), 1), ((1, 2, 3, 4, 5, 7), 1)])
    m = C.cooccurrence_matrix(df)
    assert m.shape == (33, 33)
    # 号 1 两期都出现 -> 对角=2
    assert m.loc[1, 1] == 2
    # 1-2 两期共现 -> 2
    assert m.loc[1, 2] == 2
    assert m.loc[2, 1] == 2
    # 6-7 从未同期 -> 0
    assert m.loc[6, 7] == 0


def test_diagonal_sum_equals_draws_times_red_count():
    df = make_df([((1, 2, 3, 4, 5, 6), 1), ((7, 8, 9, 10, 11, 12), 1)])
    m = C.cooccurrence_matrix(df)
    assert int(np.trace(m.to_numpy())) == 2 * 6


def test_theoretical_matrix_uses_expectation():
    df = make_df([((1, 2, 3, 4, 5, 6), 1)] * 4)
    th = C.cooccurrence_matrix(df, observed=False)
    # 对角期望 = N*6/33
    assert math.isclose(th.loc[1, 1], 4 * 6 / 33, rel_tol=1e-9)
    # 非对角期望 = N*(6/33)*(5/32)
    assert math.isclose(th.loc[1, 2], 4 * (6 / 33) * (5 / 32), rel_tol=1e-9)


def test_table_has_528_pairs():
    df = make_df([((1, 2, 3, 4, 5, 6), 1)])
    tab = C.cooccurrence_table(df)
    assert len(tab) == math.comb(33, 2)  # 528
    assert {"a", "b", "obs_count", "expected_count", "deviation", "p_adjusted"}.issubset(tab.columns)


def test_table_observed_counts_correct():
    df = make_df([((1, 2, 3, 4, 5, 6), 1), ((1, 2, 3, 4, 5, 7), 1)])
    tab = C.cooccurrence_table(df)
    row = tab[(tab.a == 1) & (tab.b == 2)].iloc[0]
    assert int(row["obs_count"]) == 2
    row67 = tab[(tab.a == 6) & (tab.b == 7)].iloc[0]
    assert int(row67["obs_count"]) == 0


def test_conditional_prob():
    # 号 1 出现 4 期，其中 2 期同时出现 2 => P(2|1)=0.5
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((1, 2, 7, 8, 9, 10), 1),
        ((1, 11, 12, 13, 14, 15), 1),
        ((1, 16, 17, 18, 19, 20), 1),
    ])
    assert math.isclose(C.pair_conditional_prob(df, 1, 2), 0.5)


def test_conditional_prob_missing_number():
    df = make_df([((2, 3, 4, 5, 6, 7), 1)])
    assert math.isnan(C.pair_conditional_prob(df, 1, 2))


def test_empty_data():
    df = make_df([])
    tab = C.cooccurrence_table(df)
    assert len(tab) == 528
    assert (tab["obs_count"] == 0).all()
