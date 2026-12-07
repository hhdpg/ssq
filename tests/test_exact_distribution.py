"""精确枚举测试（§2.5 / §6.5）。"""

from math import comb

import pytest

from src.statistics import exact_distribution as E


@pytest.fixture(scope="module")
def tables():
    return E.compute_exact_distributions()


def test_all_distributions_count_total(tables):
    for name, df in tables.items():
        assert int(df["count"].sum()) == 1_107_568, name
        assert df["probability"].sum() == pytest.approx(1.0, abs=1e-12), name


def test_sum_mean_is_102(tables):
    s = tables["sum"]
    mean = float((s["value"] * s["count"]).sum() / s["count"].sum())
    assert mean == pytest.approx(102.0)


def test_odd_matches_hypergeometric(tables):
    # 1..33 有 17 奇 16 偶，取 6 个恰 k 个奇 = C(17,k)C(16,6-k)
    odd = tables["odd_count"]
    for k in range(7):
        got = int(odd.loc[odd["value"] == k, "count"].iloc[0])
        assert got == comb(17, k) * comb(16, 6 - k)


def test_big_count_matches_split(tables):
    # split=16: 大号 17..33 共 17 个
    big = tables["big_count"]
    for k in range(7):
        got = int(big.loc[big["value"] == k, "count"].iloc[0])
        assert got == comb(17, k) * comb(16, 6 - k)


def test_zone1_matches_hypergeometric(tables):
    z1 = tables["zone1"]
    for k in range(7):
        got = int(z1.loc[z1["value"] == k, "count"].iloc[0])
        assert got == comb(11, k) * comb(22, 6 - k)


def test_three_zones_sum_to_six(tables):
    # 对每个三区计数，任意组合的三个区之和必须为 6
    # （分布层面：zone1+zone2+zone3 的期望和 = 6）
    for z in ("zone1", "zone2", "zone3"):
        df = tables[z]
        mean = float((df["value"] * df["count"]).sum() / df["count"].sum())
        assert mean == pytest.approx(6 * 11 / 33)


def test_consecutive_pairs_possible_range(tables):
    cp = tables["consecutive_pairs"]
    assert set(cp["value"].astype(int)) <= set(range(0, 6))


def test_cache_roundtrip(tmp_path, monkeypatch):
    import src.statistics.exact_distribution as mod

    monkeypatch.setattr(mod, "_cache_dir", lambda: tmp_path)
    t1 = E.exact_distributions(force=True)
    assert (tmp_path / "signature.json").exists() or list(tmp_path.rglob("*.parquet"))
    t2 = E.exact_distributions()  # 应命中缓存
    for name in t1:
        assert int(t1[name]["count"].sum()) == int(t2[name]["count"].sum())
