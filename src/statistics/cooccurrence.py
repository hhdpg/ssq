"""红球两两共现（文档 §6.4）。

双口径：
- 观测：实际同期共现次数（observed=True）。
- 理论期望：每对 = 总期数 × (6/33)*(5/32)（observed=False）。

显著性：对每对做二项检验（观测次数 ~ Binomial(N, p_theory)），
并用 BH 多重校正控制 528 对的同时检验。结论仅作探索，不预设预测能力。

注意：同一期的 15 对各号对之间并不独立，检验仅按单对边缘二项近似，
多重校正后仍应视为描述性探索（文档 §6.1 明确整体不可视为独立样本）。
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.rules import LotteryRules, DEFAULT_RULES
from src.statistics.frequency import RED_COLS, multiple_test_correction
from src.statistics.probability import two_red_cooccurrence_probability
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _matrix(df: pd.DataFrame) -> np.ndarray:
    if df is None or df.empty or not set(RED_COLS).issubset(df.columns):
        return np.empty((0, 6), dtype=int)
    return df[RED_COLS].to_numpy()


def _number_pool(rules: LotteryRules) -> list[int]:
    return list(range(rules.red_min, rules.red_max + 1))


def _cooccurrence_counts(df: pd.DataFrame, rules: LotteryRules) -> dict[tuple[int, int], int]:
    mat = _matrix(df)
    counts: dict[tuple[int, int], int] = {}
    for row in mat:
        for a, b in combinations(sorted(int(x) for x in row), 2):
            counts[(a, b)] = counts.get((a, b), 0) + 1
    return counts


def cooccurrence_matrix(
    df: pd.DataFrame,
    *,
    observed: bool = True,
    rules: LotteryRules = DEFAULT_RULES,
) -> pd.DataFrame:
    """33×33 共现矩阵。

    observed=True：对角线=单号出现次数，非对角=同期共现次数。
    observed=False：非对角=理论期望共现次数 N*p，对角线=理论期望 N*6/33。
    行/列索引为号码 1..33。
    """
    pool = _number_pool(rules)
    n = len(df) if df is not None else 0
    mat = np.zeros((len(pool), len(pool)), dtype=float)

    if not observed:
        p_pair = two_red_cooccurrence_probability(rules)
        expect_diag = n * (rules.red_count / (rules.red_max - rules.red_min + 1))
        expect_pair = n * p_pair
        for i in range(len(pool)):
            for j in range(len(pool)):
                mat[i, j] = expect_diag if i == j else expect_pair
        return pd.DataFrame(mat, index=pool, columns=pool)

    draw_mat = _matrix(df)
    for row in draw_mat:
        nums = sorted(int(x) for x in row)
        for v in nums:
            mat[v - pool[0], v - pool[0]] += 1
        for a, b in combinations(nums, 2):
            mat[a - pool[0], b - pool[0]] += 1
            mat[b - pool[0], a - pool[0]] += 1
    return pd.DataFrame(mat.astype(int), index=pool, columns=pool)


def cooccurrence_table(
    df: pd.DataFrame,
    *,
    correction: str = "bh",
    rules: LotteryRules = DEFAULT_RULES,
) -> pd.DataFrame:
    """528 对长表：观测、期望、偏差、比值、二项检验 p 值及校正。"""
    pool = _number_pool(rules)
    n = len(df) if df is not None else 0
    p_pair = two_red_cooccurrence_probability(rules)
    expected = n * p_pair
    counts = _cooccurrence_counts(df, rules) if n else {}

    rows = []
    for a, b in combinations(pool, 2):
        obs = int(counts.get((a, b), 0))
        if n > 0:
            pval = binomtest(obs, n, p_pair).pvalue
        else:
            pval = np.nan
        rows.append(
            {
                "a": a,
                "b": b,
                "obs_count": obs,
                "expected_count": expected,
                "deviation": obs - expected,
                "ratio": obs / expected if expected > 0 else np.nan,
                "p_value": pval,
            }
        )

    out = pd.DataFrame(rows)
    if n > 0 and not out.empty:
        out["p_adjusted"] = multiple_test_correction(out["p_value"].to_numpy(), correction)
        out["significant"] = out["p_adjusted"] < 0.05
    else:
        out["p_adjusted"] = np.nan
        out["significant"] = False
    return out


def pair_conditional_prob(
    df: pd.DataFrame, a: int, b: int, *, rules: LotteryRules = DEFAULT_RULES
) -> float:
    """P(b 出现 | a 出现)，历史观测条件频率。样本不足返回 nan。"""
    mat = _matrix(df)
    if mat.size == 0:
        return float("nan")
    a_hits = (mat == a).any(axis=1)
    b_hits = (mat == b).any(axis=1)
    n_a = int(a_hits.sum())
    if n_a == 0:
        return float("nan")
    return int((a_hits & b_hits).sum()) / n_a
