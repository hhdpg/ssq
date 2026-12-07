"""遗漏统计测试（§6.2）。"""

import numpy as np
import pandas as pd

from src.statistics import omission as O


def make_df(draws: list[tuple]) -> pd.DataFrame:
    rows = []
    for i, (reds, blue) in enumerate(draws, 1):
        r = {"issue": str(2000000 + i), "draw_date": None, "blue": blue}
        for j, v in enumerate(reds, 1):
            r[f"red_{j}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


def test_current_omission_zero_when_last_draw_contains():
    df = make_df([((1, 2, 3, 4, 5, 6), 1)])
    om = O.current_omission(df)
    assert int(om.loc[om.number == 1, "current_omission"].iloc[0]) == 0


def test_current_omission_counts_trailing_absences():
    # 号 1 在期1出现，之后 3 期缺席 -> 当前遗漏 3
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((7, 8, 9, 10, 11, 12), 1),
        ((13, 14, 15, 16, 17, 18), 1),
        ((19, 20, 21, 22, 23, 24), 1),
    ])
    om = O.current_omission(df)
    assert int(om.loc[om.number == 1, "current_omission"].iloc[0]) == 3
    assert int(om.loc[om.number == 7, "current_omission"].iloc[0]) == 2


def test_omission_history_gaps():
    # 号 1 出现于第 1、3、6 期 -> 间隔 = (3-1-1, 6-3-1) = (1, 2)
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((7, 8, 9, 10, 11, 12), 1),
        ((1, 13, 14, 15, 16, 17), 1),
        ((18, 19, 20, 21, 22, 23), 1),
        ((24, 25, 26, 27, 28, 29), 1),
        ((1, 30, 31, 32, 33, 12), 1),
    ])
    gaps = O.omission_history(df, 1)
    assert list(gaps) == [1, 2]


def test_omission_history_empty_when_seen_once():
    df = make_df([((1, 2, 3, 4, 5, 6), 1), ((7, 8, 9, 10, 11, 12), 1)])
    gaps = O.omission_history(df, 1)
    assert len(gaps) == 0


def test_gap_quantile_between_0_and_1():
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((7, 8, 9, 10, 11, 12), 1),
        ((1, 13, 14, 15, 16, 17), 1),
    ])
    om = O.current_omission(df)
    q = om.loc[om.number == 1, "gap_quantile"].iloc[0]
    assert 0.0 <= q <= 1.0


def test_conditional_prob_columns_and_grouping():
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((7, 8, 9, 10, 11, 12), 1),
        ((1, 13, 14, 15, 16, 17), 1),
        ((7, 18, 19, 20, 21, 22), 1),
    ])
    cp = O.omission_conditional_prob(df, gaps=[0, 1])
    assert set(["gap_bucket", "n_samples", "appear_rate", "ci_low", "ci_high"]).issubset(cp.columns)
    # 每一层的出现率应在 [0,1]
    assert ((cp["appear_rate"] >= 0) & (cp["appear_rate"] <= 1)).all()


def test_conditional_prob_insufficient_data():
    df = make_df([((1, 2, 3, 4, 5, 6), 1)])
    cp = O.omission_conditional_prob(df, gaps=[0])
    assert cp.empty


def test_gap_observations_are_off_by_one_correct():
    """flags=[T,F,F,T]：截至各期遗漏=0,1,2，下一期(期2F,期3F,期4T)。

    旧实现误产出 [0,0,1]，会整体错位。此测试锁定正确语义。
    """
    flags = np.array([True, False, False, True])
    assert O._gap_observations(flags) == [(0, 0), (1, 0), (2, 1)]


def test_gap_observations_consecutive_presence():
    # 连续出现：每期遗漏均为 0，下一期都出现
    flags = np.array([True, True, True])
    assert O._gap_observations(flags) == [(0, 1), (0, 1)]


def test_gap_observations_counts_matches_manifest():
    # 当期遗漏与 current_omission 的语义一致：末尾连续未出现数
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((7, 8, 9, 10, 11, 12), 1),
        ((13, 14, 15, 16, 17, 18), 1),
        ((19, 20, 21, 22, 23, 24), 1),
    ])
    flags = O._appearance_flags(df, 1, "red")
    assert list(flags) == [True, False, False, False]
    # 号 1 在 4 期内：期1出现后连续 3 期未出现
    assert int(O.current_omission(df).loc[lambda d: d.number == 1, "current_omission"].iloc[0]) == 3


def test_blue_omission():
    df = make_df([((1, 2, 3, 4, 5, 6), 1), ((1, 2, 3, 4, 5, 6), 2)])
    om = O.current_omission(df, number_type="blue")
    assert int(om.loc[om.number == 2, "current_omission"].iloc[0]) == 0
    assert int(om.loc[om.number == 1, "current_omission"].iloc[0]) == 1
