"""理论概率模块：双色球公平独立假设下的精确概率（基准真值来源）。

设计约定：
- 全部为纯函数、无 I/O、不读配置/文件。
- 规则由 `LotteryRules` 注入，默认 DEFAULT_RULES。
- 不使用四舍五入后的展示值作为计算依据；返回值均为精确 float。
- 红球命中为超几何分布 Hypergeom(M=红球池, n=开出数, N=一注球数)。
- 票价、奖级等不属于理论边际概率范畴，不在此模块实现（奖级阶段4处理）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import hypergeom

from src.rules import LotteryRules, DEFAULT_RULES


# ---------------------------------------------------------------------------
# 组合数 / 单注概率
# ---------------------------------------------------------------------------
def count_red_combinations(rules: LotteryRules = DEFAULT_RULES) -> int:
    """红球合法组合数 C(33,6) = 1,107,568。"""
    return rules.red_total_combinations


def count_total_combinations(rules: LotteryRules = DEFAULT_RULES) -> int:
    """完整单式组合数 C(33,6) * 16 = 17,721,088。"""
    return rules.total_combinations


def single_bet_jackpot_probability(rules: LotteryRules = DEFAULT_RULES) -> float:
    """任意指定单式组合中一等奖（6红+1蓝全中）的概率 = 1 / 17,721,088。"""
    return 1.0 / rules.total_combinations


# ---------------------------------------------------------------------------
# 单号边际概率
# ---------------------------------------------------------------------------
def red_marginal_probability(rules: LotteryRules = DEFAULT_RULES) -> float:
    """任意指定红球号码单期入选概率 = 6/33 ≈ 0.181818。"""
    return rules.red_marginal_probability()


def blue_marginal_probability(rules: LotteryRules = DEFAULT_RULES) -> float:
    """任意指定蓝球号码单期命中概率 = 1/16 = 0.0625。"""
    return rules.blue_marginal_probability()


# ---------------------------------------------------------------------------
# 红球命中数分布（超几何）
# ---------------------------------------------------------------------------
def _hypergeom(rules: LotteryRules) -> hypergeom:
    M = rules.red_max - rules.red_min + 1     # 总体：33
    n = rules.red_count                       # 成功：开出的 6 个
    N = rules.red_count                       # 抽取：一注 6 个
    return hypergeom(M, n, N)


@dataclass(frozen=True)
class RedHitDistribution:
    """红球命中数 X=k 的理论分布。"""

    pmf: np.ndarray        # 长度 red_count+1，pmf[k]=P(X=k)
    cdf: np.ndarray        # cdf[k]=P(X<=k)
    survival: np.ndarray   # 1-cdf，survival[k]=P(X>=k)
    mean: float

    def p_at_least(self, k: int) -> float:
        """P(X >= k)，k 超出范围时返回 0。"""
        if k <= 0:
            return 1.0
        if k > len(self.pmf) - 1:
            return 0.0
        return float(self.survival[k])

    def p_exact(self, k: int) -> float:
        if 0 <= k < len(self.pmf):
            return float(self.pmf[k])
        return 0.0


def red_hit_distribution(rules: LotteryRules = DEFAULT_RULES) -> RedHitDistribution:
    """红球命中数分布。理论基准见文档 §2.4。"""
    hg = _hypergeom(rules)
    ks = np.arange(0, rules.red_count + 1)
    pmf = hg.pmf(ks)
    cdf = np.cumsum(pmf)
    # survival[k] = P(X >= k) = 1 - P(X <= k-1)
    survival = np.array(
        [1.0 if k == 0 else 1.0 - float(np.sum(pmf[:k])) for k in ks]
    )
    mean = float(hg.mean())
    return RedHitDistribution(
        pmf=pmf, cdf=cdf, survival=survival, mean=mean
    )


def red_hit_pmf(k: int, rules: LotteryRules = DEFAULT_RULES) -> float:
    """P(红球命中数 = k)。"""
    if k < 0 or k > rules.red_count:
        return 0.0
    return float(_hypergeom(rules).pmf(k))


def red_hit_cdf(k: int, rules: LotteryRules = DEFAULT_RULES) -> float:
    """P(红球命中数 <= k)。"""
    if k < 0:
        return 0.0
    if k >= rules.red_count:
        return 1.0
    return float(_hypergeom(rules).cdf(k))


def red_mean_hits(rules: LotteryRules = DEFAULT_RULES) -> float:
    """平均红球命中数 = 36/33 = 1.090909...。"""
    return float(_hypergeom(rules).mean())


# ---------------------------------------------------------------------------
# 蓝球
# ---------------------------------------------------------------------------
def blue_hit_probability(k: int = 1, rules: LotteryRules = DEFAULT_RULES) -> float:
    """固定选 1 蓝球命中概率。k=1 时为 1/16=0.0625，k=0 时为 15/16。"""
    p = rules.blue_marginal_probability()
    if k == 1:
        return p
    if k == 0:
        return 1.0 - p
    return 0.0


# ---------------------------------------------------------------------------
# 两两共现理论概率（文档 §6.4）
# ---------------------------------------------------------------------------
def two_red_cooccurrence_probability(rules: LotteryRules = DEFAULT_RULES) -> float:
    """任意指定两个不同红球同期开出的概率 = (6/33)*(5/32) ≈ 2.8409%。"""
    M = rules.red_max - rules.red_min + 1
    return (rules.red_count / M) * ((rules.red_count - 1) / (M - 1))
