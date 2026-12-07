"""蒙特卡洛测试（§6.6）。"""

import numpy as np
import pytest

from src.statistics import monte_carlo as M
from src.statistics import probability as P


def test_draws_are_without_replacement():
    # 每期恰好 6 个互不相同的红球：用内部抽样逻辑复现
    rng = np.random.default_rng(1)
    keys = rng.random((5000, 33))
    idx = np.argpartition(keys, 5, axis=1)[:, :6]
    assert idx.shape == (5000, 6)
    sorted_idx = np.sort(idx, axis=1)
    assert (np.diff(sorted_idx, axis=1) > 0).all()


def test_marginal_rate_matches_theory():
    res = M.simulate(sims=200_000, seed=42)
    # 每期恰好 6 个，故红球边际均值数学上恒为 6/33
    assert res.red_rate().mean() == pytest.approx(6 / 33, abs=1e-12)
    # 蓝球边际均值 → 1/16（抽样波动内）
    assert res.blue_rate().mean() == pytest.approx(1 / 16, abs=2e-3)


def test_fixed_bet_hit_distribution_matches_hypergeometric():
    hits, blue_rate = M.fixed_bet_hit_distribution(sims=200_000, seed=7)
    theory = P.red_hit_distribution().pmf
    assert np.abs(hits - theory).max() < 5e-3
    mean_hits = float((hits * np.arange(len(hits))).sum())
    assert mean_hits == pytest.approx(36 / 33, abs=3e-3)
    assert blue_rate == pytest.approx(1 / 16, abs=3e-3)


def test_reproducible_with_same_seed():
    a = M.simulate(sims=10_000, seed=123)
    b = M.simulate(sims=10_000, seed=123)
    assert np.array_equal(a.red_freq, b.red_freq)
    assert np.array_equal(a.blue_freq, b.blue_freq)


def test_different_seed_differs():
    a = M.simulate(sims=10_000, seed=123)
    c = M.simulate(sims=10_000, seed=124)
    assert not np.array_equal(a.red_freq, c.red_freq)


def test_default_seed_from_settings():
    res = M.simulate(sims=1000)
    from src.config import get_settings
    assert res.seed == int(get_settings().block("app")["random_seed"])


def test_marginal_frequency_table():
    res = M.simulate(sims=5000, seed=1)
    tbl = M.marginal_frequency_table(res)
    assert len(tbl) == 33
    assert {"red_number", "red_count", "red_rate", "red_theory"}.issubset(tbl.columns)
    assert (tbl["red_theory"] == 6 / 33).all()


def test_nonpositive_sims_rejected():
    with pytest.raises(ValueError):
        M.simulate(sims=0)
    with pytest.raises(ValueError):
        M.simulate(sims=-5)
