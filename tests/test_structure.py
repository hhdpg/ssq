"""结构统计测试（§6.3）。"""

import math

import pandas as pd

from src.statistics import structure as S


def make_df(draws: list[tuple]) -> pd.DataFrame:
    rows = []
    for i, (reds, blue) in enumerate(draws, 1):
        r = {"issue": f"2026{i:03d}", "draw_date": None, "blue": blue}
        for j, v in enumerate(reds, 1):
            r[f"red_{j}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


def test_basic_metrics():
    df = make_df([((1, 2, 3, 4, 5, 6), 1)])
    ds = S.draw_structure(df).iloc[0]
    assert ds["sum"] == 21
    assert ds["span"] == 5
    assert ds["odd_count"] == 3
    assert ds["even_count"] == 3
    # split=16: 1..6 全小
    assert ds["big_count"] == 0
    assert ds["small_count"] == 6
    # 三区 1-11: 1..6 全在区1
    assert ds["zone1"] == 6 and ds["zone2"] == 0 and ds["zone3"] == 0
    assert ds["consecutive_pairs"] == 5  # 1-2,2-3,3-4,4-5,5-6


def test_consecutive_and_same_tail():
    df = make_df([((1, 2, 12, 22, 32, 33), 1)])
    ds = S.draw_structure(df).iloc[0]
    # 连号: 1-2, 32-33 => 2
    assert ds["consecutive_pairs"] == 2
    # 同尾 2: 2,12,22,32 四个 -> C(4,2)=6
    assert ds["same_tail_pairs"] == 6


def test_overlap_prev():
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((4, 5, 6, 7, 8, 9), 1),   # 与上期重合 4,5,6 => 3
        ((10, 11, 12, 13, 14, 15), 1),  # 重合 0
    ])
    ds = S.draw_structure(df)
    assert math.isnan(ds.loc[0, "overlap_prev"])
    assert ds.loc[1, "overlap_prev"] == 3
    assert ds.loc[2, "overlap_prev"] == 0


def test_sort_by_issue():
    df = make_df([
        ((1, 2, 3, 4, 5, 6), 1),
        ((4, 5, 6, 7, 8, 9), 1),
    ])
    df = df.iloc[::-1].reset_index(drop=True)  # 打乱顺序
    ds = S.draw_structure(df)
    # 排序后第二期应是与第一期重合 3
    assert ds.loc[1, "overlap_prev"] == 3


def test_custom_zone_config():
    cfg = {"size_split": 10, "three_zone": [[1, 11], [12, 22], [23, 33]]}
    df = make_df([((1, 2, 3, 12, 22, 33), 1)])
    ds = S.draw_structure(df, config=cfg).iloc[0]
    assert ds["big_count"] == 3   # 12,22,33 > 10
    assert ds["zone1"] == 3 and ds["zone2"] == 2 and ds["zone3"] == 1


def test_zone_definition_reports_rule():
    zd = S.zone_definition()
    assert "size_split" in zd and "size_rule" in zd and "three_zone" in zd


def test_summary_columns():
    df = make_df([((1, 2, 3, 4, 5, 6), 1), ((10, 11, 12, 13, 14, 15), 1)])
    sm = S.structure_summary(df)
    assert {"metric", "mean", "std", "min", "max"}.issubset(sm.columns)
    assert "sum" in set(sm["metric"])


def test_empty_data():
    ds = S.draw_structure(make_df([]))
    assert ds.empty
    assert S.structure_summary(make_df([])).empty
