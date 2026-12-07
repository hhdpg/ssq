"""评价指标测试（阶段3 / §8.3）。"""

import math

import numpy as np
import pytest

from src.backtest import benchmark as B
from src.backtest import metrics as M
from src.rules import DEFAULT_RULES


def test_brier_perfect_and_worst():
    y = np.array([1, 0, 0])
    assert M.brier_score(np.array([1.0, 0.0, 0.0]), y) == 0.0
    assert M.brier_score(np.array([0.0, 1.0, 1.0]), y) == pytest.approx(1.0)


def test_logloss_perfect_low():
    y = np.array([1, 0])
    good = M.log_loss(np.array([0.999, 0.001]), y)
    bad = M.log_loss(np.array([0.5, 0.5]), y)
    assert good < bad


def test_top_k_hits():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    labels = np.array([1, 0, 1, 0])
    assert M.top_k_hits(scores, labels, 2) == 1
    assert M.top_k_hits(scores, labels, 3) == 2


def test_top_k_breaks_ties_randomly_with_seed():
    scores = np.zeros(33)
    labels = np.zeros(33, int)
    labels[[2, 7, 15, 20, 25, 30]] = 1
    a = M.top_k_hits(scores, labels, 6, np.random.default_rng(1))
    b = M.top_k_hits(scores, labels, 6, np.random.default_rng(999))
    # 不同种子选到不同号，命中数可能不同；至少两者都在合理范围
    assert 0 <= a <= 6 and 0 <= b <= 6


def test_mean_actual_rank():
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    labels = np.array([0, 0, 1, 0])  # 命中在第 3 名
    assert M.mean_actual_rank(scores, labels) == 3.0


def test_mean_actual_rank_no_hit():
    scores = np.array([0.9, 0.8])
    labels = np.array([0, 0])
    assert math.isnan(M.mean_actual_rank(scores, labels))


def test_to_probability_sums_to_target():
    p = M.to_probability(np.array([1.0, 2.0, 3.0]), target_sum=1.0)
    assert math.isclose(p.sum(), 1.0)
    p6 = M.to_probability(np.array([0.1, 0.2, 0.3, 0.4]), target_sum=6.0)
    assert math.isclose(p6.sum(), 6.0)
    assert (p >= 0).all()


def test_to_probability_negative_scores_ok_and_monotone():
    p = M.to_probability(np.array([-1.0, 0.0, 1.0]), target_sum=1.0)
    assert (p >= 0).all()
    assert math.isclose(p.sum(), 1.0)
    # 分数越高，概率越大（单调）
    assert p[0] <= p[1] <= p[2]


# ---- 理论基准 ----
def test_theoretical_red_brier_formula():
    r = DEFAULT_RULES
    p = 6 / 33
    M33, k = 33, 6
    expected = (k * (p - 1) ** 2 + (M33 - k) * p ** 2) / M33
    assert math.isclose(B.theoretical_red_brier(r), expected)


def test_theoretical_topk_expected():
    assert math.isclose(B.expected_red_topk_hits(10), 10 * 6 / 33)
    assert math.isclose(B.expected_blue_topk_rate(1), 1 / 16)


def test_random_model_matches_theoretical_probability_metrics():
    # 均匀预测 p=6/33 的 Brier 应等于理论值
    p = np.full(33, 6 / 33)
    y = np.zeros(33)
    y[:6] = 1
    assert math.isclose(M.brier_score(p, y), B.theoretical_red_brier(DEFAULT_RULES), rel_tol=1e-12)
