"""规则与理论概率测试（文档 12.1）。"""

from math import comb

from src.rules import DEFAULT_RULES


def test_combination_totals():
    r = DEFAULT_RULES
    assert r.red_total_combinations == 1_107_568
    assert r.total_combinations == 17_721_088


def test_marginal_probabilities():
    r = DEFAULT_RULES
    assert abs(r.red_marginal_probability() - 6 / 33) < 1e-12
    assert abs(r.blue_marginal_probability() - 1 / 16) < 1e-12


def test_ranges():
    r = DEFAULT_RULES
    assert list(r.red_range)[0] == 1 and list(r.red_range)[-1] == 33
    assert list(r.blue_range)[0] == 1 and list(r.blue_range)[-1] == 16


def test_hypergeometric_distribution_sums_to_one():
    # 固定一注 6 红球，与开奖红球重合数 k=0..6 服从超几何分布
    total = comb(33, 6)
    probs = [comb(6, k) * comb(27, 6 - k) / total for k in range(7)]
    assert abs(sum(probs) - 1.0) < 1e-9


def test_mean_red_hits():
    # 平均红球命中数 = 6*6/33 = 36/33
    total = comb(33, 6)
    mean = sum(k * comb(6, k) * comb(27, 6 - k) for k in range(7)) / total
    assert abs(mean - 36 / 33) < 1e-12
