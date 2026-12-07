"""理论概率测试（文档 §12.1 + §2.4 基准值对齐）。"""

import math

import pytest


from src.statistics import probability as P


def test_combination_counts():
    assert P.count_red_combinations() == 1_107_568
    assert P.count_total_combinations() == 17_721_088


def test_single_bet_jackpot_probability():
    assert math.isclose(
        P.single_bet_jackpot_probability(), 1 / 17_721_088, rel_tol=0, abs_tol=1e-20
    )


def test_marginal_probabilities():
    assert math.isclose(P.red_marginal_probability(), 6 / 33)
    assert math.isclose(P.blue_marginal_probability(), 1 / 16)
    assert math.isclose(P.blue_hit_probability(1), 0.0625)
    assert math.isclose(P.blue_hit_probability(0), 1 - 0.0625)


def test_red_hit_pmf_sums_to_one():
    dist = P.red_hit_distribution()
    assert math.isclose(float(dist.pmf.sum()), 1.0, abs_tol=1e-12)
    assert math.isclose(float(dist.cdf[-1]), 1.0, abs_tol=1e-12)


def test_red_mean_hits():
    assert math.isclose(P.red_mean_hits(), 36 / 33, abs_tol=1e-12)
    assert math.isclose(P.red_hit_distribution().mean, 36 / 33, abs_tol=1e-12)


def _exact_p_at_least(k: int) -> float:
    """P(X >= k) 的超几何精确值，用组合数直接计算（不依赖 scipy）。"""
    total = math.comb(33, 6)
    return sum(math.comb(6, j) * math.comb(27, 6 - j) for j in range(k, 7)) / total


@pytest.mark.parametrize("k", range(1, 7))
def test_red_hit_at_least_matches_exact_formula(k):
    # 以组合数精确公式为准，比对齐文档四舍五入值更严格
    assert math.isclose(P.red_hit_distribution().p_at_least(k), _exact_p_at_least(k), abs_tol=1e-12)


@pytest.mark.parametrize(
    "k, doc_value",
    [
        (2, 0.295402),
        (3, 0.057719),
        (4, 0.004901),
        # 注意：文档 §2.4 对 P(X>=5) 标注 0.01463%，实测该值实为 P(X=5)，
        # 正确的 P(X>=5)=P(X=5)+P(X=6)=0.00014717。此处以精确值校验并记录文档偏差。
        (5, 0.00014717),
        (6, 0.000000903),
    ],
)
def test_red_hit_at_least_matches_doc(k, doc_value):
    assert math.isclose(P.red_hit_distribution().p_at_least(k), doc_value, rel_tol=5e-3)


def test_doc_k5_appears_to_exclude_exact_six():
    # 记录文档疑似笔误：文档 k=5 值 == P(X=5)，不等于 P(X>=5)
    assert math.isclose(P.red_hit_pmf(5), 0.0001463, rel_tol=5e-3)
    assert not math.isclose(P.red_hit_distribution().p_at_least(5), 0.0001463, rel_tol=5e-3)


def test_exact_hit_full_six():
    # 6 个红球全中概率 = 1/C(33,6)
    assert math.isclose(P.red_hit_pmf(6), 1 / 1_107_568, abs_tol=1e-12)


def test_pmf_cdf_consistency():
    for k in range(7):
        assert math.isclose(P.red_hit_cdf(k), sum(P.red_hit_pmf(j) for j in range(k + 1)))


def test_out_of_range():
    assert P.red_hit_pmf(-1) == 0.0
    assert P.red_hit_pmf(7) == 0.0
    assert P.red_hit_cdf(-1) == 0.0
    assert P.red_hit_cdf(9) == 1.0
    assert P.red_hit_distribution().p_at_least(0) == 1.0
    assert P.red_hit_distribution().p_at_least(7) == 0.0


def test_two_red_cooccurrence():
    assert math.isclose(
        P.two_red_cooccurrence_probability(), (6 / 33) * (5 / 32), rel_tol=1e-12
    )


def test_custom_rules_injection():
    from src.rules import LotteryRules

    r = LotteryRules(red_max=30, blue_max=10)
    assert P.count_red_combinations(r) == math.comb(30, 6)
    assert math.isclose(P.red_marginal_probability(r), 6 / 30)
    assert math.isclose(P.blue_marginal_probability(r), 1 / 10)
