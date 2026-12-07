"""频率统计测试（§6.1）。"""

import math

import numpy as np
import pandas as pd
import pytest

from src.statistics import frequency as F


def make_df(draws: list[tuple]) -> pd.DataFrame:
    """draws: [(reds_tuple6, blue), ...] -> 标准化表。"""
    rows = []
    for i, (reds, blue) in enumerate(draws, 1):
        r = {"issue": str(2000000 + i), "draw_date": None, "blue": blue}
        for j, v in enumerate(reds, 1):
            r[f"red_{j}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


def test_wilson_ci_bounds_and_containment():
    lo, hi = F.wilson_confidence_interval(6, 33)
    assert 0 <= lo < hi <= 1
    # 点估计应落在区间内
    assert lo <= 6 / 33 <= hi


def test_wilson_ci_zero_samples():
    assert F.wilson_confidence_interval(0, 0) == (0.0, 1.0)


def test_standardized_deviation_zero_at_expected():
    # 用能整除的数避免取整误差：n=1100, p=6/33 -> 期望=200.0
    n = 1100
    p = 6 / 33
    expected_count = n * p
    assert math.isclose(expected_count, round(expected_count), abs_tol=1e-9)
    assert math.isclose(F.standardized_deviation(int(round(expected_count)), n, p), 0.0, abs_tol=1e-9)


def test_multiple_test_bh_monotone_and_bounded():
    p = [0.001, 0.01, 0.04, 0.5]
    adj = F.multiple_test_correction(p, "bh")
    assert np.all(adj >= np.asarray(p) - 1e-12)
    assert np.all(adj <= 1.0 + 1e-12)


def test_multiple_test_holm():
    p = [0.01, 0.02, 0.5]
    adj = F.multiple_test_correction(p, "holm")
    # Holm 至少与 BK 相当保守，且首个 = p*m
    assert math.isclose(adj[0], 0.03)
    assert np.all(adj <= 1.0)


def test_multiple_test_unknown_method():
    with pytest.raises(ValueError):
        F.multiple_test_correction([0.1], "bad")


def test_bh_matches_reference_values():
    # R p.adjust 经典例 p=c(0.01,0.04,0.03,0.005) -> BH=[0.02,0.04,0.04,0.02]
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(F.multiple_test_correction(p, "bh"), [0.02, 0.04, 0.04, 0.02])


def test_holm_matches_reference_values():
    # 同例 Holm=[0.03,0.06,0.06,0.02]
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(F.multiple_test_correction(p, "holm"), [0.03, 0.06, 0.06, 0.02])


def test_wilson_reference_value():
    # Wilson(6/33, 95%) 公开计算器: [0.0861, 0.3439]
    lo, hi = F.wilson_confidence_interval(6, 33)
    assert math.isclose(lo, 0.0861, abs_tol=1e-3)
    assert math.isclose(hi, 0.3439, abs_tol=1e-3)


def test_window_frequency_counts_and_available():
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((1, 2, 3, 4, 5, 7), 2),
        ((1, 2, 3, 8, 9, 10), 3),
    ])
    wf = F.window_frequency(df, 2)  # 最近两期
    assert int(wf.loc[wf.number == 1, "count"].iloc[0]) == 2
    assert int(wf.loc[wf.number == 8, "count"].iloc[0]) == 1
    assert int(wf["available_draws"].iloc[0]) == 2


def test_window_insufficient_uses_available():
    df = make_df([((1, 2, 3, 4, 5, 6), 1)])
    wf = F.window_frequency(df, 500)
    assert int(wf["available_draws"].iloc[0]) == 1


def test_number_frequency_sums_to_expected():
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((1, 2, 3, 4, 5, 7), 1),
    ])
    fr = F.number_frequency(df, windows=(1,))
    assert math.isclose(fr["rate_all"].sum(), 6.0)        # 每期 6 个红球
    assert fr["count_all"].sum() == 12
    assert "available_1" in fr.columns


def test_blue_frequency_single_per_draw():
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((1, 2, 3, 4, 5, 7), 1),
        ((1, 2, 3, 4, 5, 8), 2),
    ])
    fr = F.number_frequency(df, number_type="blue", windows=(2,))
    assert math.isclose(fr["rate_all"].sum(), 1.0)
    assert int(fr.loc[fr.number == 1, "count_all"].iloc[0]) == 2


def test_invalid_number_type():
    df = make_df([((1, 2, 3, 4, 5, 6), 1)])
    with pytest.raises(ValueError):
        F.number_frequency(df, number_type="green")


def test_empty_data():
    df = make_df([])
    fr = F.number_frequency(df)
    assert len(fr) == 33  # 号码池仍在
    assert (fr["count_all"] == 0).all()
