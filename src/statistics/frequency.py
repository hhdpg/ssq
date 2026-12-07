"""频率统计（文档 §6.1）。

输入：阶段1 标准化开奖表（issue, red_1..6, blue, draw_date），只读。
输出：观测计数/频率 + 理论概率 + 偏差 + 标准化分数 + Wilson 置信区间。

约定：
- 不对 33 个号码做"相互独立"假设的正态近似（同期红球负相关）；CI 仅作单号的
  边缘二项近似，显著性/多重检验在需要时显式调用 multiple_test_correction。
- 高频不代表未来更易出现，本模块只做描述性统计。
"""

from __future__ import annotations

from collections.abc import Sequence
from math import sqrt

import numpy as np
import pandas as pd

from src.rules import LotteryRules, DEFAULT_RULES
from src.statistics.probability import (
    red_marginal_probability,
    blue_marginal_probability,
)

RED_COLS = [f"red_{i}" for i in range(1, 7)]
DEFAULT_WINDOWS = (30, 50, 100, 200, 500)


def _check_type(number_type: str) -> None:
    if number_type not in ("red", "blue"):
        raise ValueError(f"number_type must be 'red' or 'blue', got {number_type!r}")


def _draws_matrix(df: pd.DataFrame, number_type: str) -> np.ndarray:
    """每期开出的号码集合，形状 (n_draws, k)。空表/缺列时返回空矩阵。"""
    cols = RED_COLS if number_type == "red" else ["blue"]
    if df is None or df.empty or not set(cols).issubset(df.columns):
        return np.empty((0, len(cols)), dtype=int)
    return df[cols].to_numpy()


def _number_pool(number_type: str, rules: LotteryRules) -> np.ndarray:
    return (
        np.arange(rules.red_min, rules.red_max + 1)
        if number_type == "red"
        else np.arange(rules.blue_min, rules.blue_max + 1)
    )


def _theory_p(number_type: str, rules: LotteryRules) -> float:
    return (
        red_marginal_probability(rules)
        if number_type == "red"
        else blue_marginal_probability(rules)
    )


def standardized_deviation(count: int, n_draws: int, p_theory: float) -> float:
    """观测计数相对理论期望的标准化偏差 z = (obs - np) / sqrt(np(1-p))。

    n_draws<=0 时返回 nan。注意：这是单号边缘近似，红球号码间不正交。
    """
    if n_draws <= 0:
        return float("nan")
    expected = n_draws * p_theory
    var = n_draws * p_theory * (1 - p_theory)
    if var <= 0:
        return float("nan")
    return (count - expected) / sqrt(var)


def wilson_confidence_interval(
    count: int, n_draws: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Wilson 二项比例置信区间。n_draws<=0 返回 (0,1)。"""
    if n_draws <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054 if alpha == 0.05 else _z_from_alpha(alpha)
    p = count / n_draws
    denom = 1 + z * z / n_draws
    center = (p + z * z / (2 * n_draws)) / denom
    half = (z / denom) * sqrt(p * (1 - p) / n_draws + z * z / (4 * n_draws * n_draws))
    return (max(0.0, center - half), min(1.0, center + half))


def _z_from_alpha(alpha: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(1 - alpha / 2))


def multiple_test_correction(
    pvalues: Sequence[float], method: str = "bh"
) -> np.ndarray:
    """多重比较校正：method='bh'(Benjamini-Hochberg) 或 'holm'。"""
    p = np.asarray(list(pvalues), dtype=float)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]

    if method == "bh":
        adj_ranked = ranked * m / np.arange(1, m + 1)
        adj_ranked = np.minimum.accumulate(adj_ranked[::-1])[::-1]
        adj_ranked = np.clip(adj_ranked, 0.0, 1.0)
    elif method == "holm":
        adj_ranked = ranked * (m - np.arange(m))
        adj_ranked = np.maximum.accumulate(adj_ranked)
        adj_ranked = np.clip(adj_ranked, 0.0, 1.0)
    else:
        raise ValueError(f"unknown correction method: {method!r}")

    out = np.empty(m)
    out[order] = adj_ranked
    return out


def window_frequency(
    df: pd.DataFrame,
    window: int,
    *,
    number_type: str = "red",
    rules: LotteryRules = DEFAULT_RULES,
) -> pd.DataFrame:
    """最近 window 期的单号频率。数据不足时按真实可用期数计算。"""
    _check_type(number_type)
    mat = _draws_matrix(df, number_type)
    available = min(window, len(mat))
    recent = mat[-available:] if available > 0 else mat[:0]

    pool = _number_pool(number_type, rules)
    counts = np.zeros(len(pool), dtype=int)
    for row in recent:
        for num in row:
            counts[int(num) - pool[0]] += 1

    theory = _theory_p(number_type, rules)
    return pd.DataFrame(
        {
            "number": pool,
            "count": counts,
            "rate": counts / available if available > 0 else 0.0,
            "available_draws": available,
            "theory_prob": theory,
        }
    )


def number_frequency(
    df: pd.DataFrame,
    *,
    number_type: str = "red",
    windows: Sequence[int] = DEFAULT_WINDOWS,
    rules: LotteryRules = DEFAULT_RULES,
) -> pd.DataFrame:
    """全历史 + 多窗口频率合并表。每窗口附 available_<w> 以标注真实可用期数。"""
    _check_type(number_type)
    mat = _draws_matrix(df, number_type)
    pool = _number_pool(number_type, rules)
    n = len(mat)
    theory = _theory_p(number_type, rules)

    # 全历史
    all_counts = np.zeros(len(pool), dtype=int)
    for row in mat:
        for num in row:
            all_counts[int(num) - pool[0]] += 1

    out = pd.DataFrame(
        {
            "number": pool,
            "count_all": all_counts,
            "rate_all": all_counts / n if n > 0 else 0.0,
            "theory_prob": theory,
        }
    )
    out["deviation"] = out["rate_all"] - theory
    out["z_score"] = [
        standardized_deviation(int(c), n, theory) for c in out["count_all"]
    ]
    ci = [wilson_confidence_interval(int(c), n) for c in out["count_all"]]
    out["ci_low"] = [lo for lo, _ in ci]
    out["ci_high"] = [hi for _, hi in ci]

    # 多窗口
    for w in windows:
        wf = window_frequency(df, w, number_type=number_type, rules=rules)
        out[f"available_{w}"] = int(wf["available_draws"].iloc[0]) if len(wf) else 0
        out[f"count_{w}"] = wf["count"].to_numpy()
        out[f"rate_{w}"] = wf["rate"].to_numpy()

    return out
