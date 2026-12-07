"""遗漏统计（文档 §6.2）。

定义（与 §5.2 一致）：
- current_omission：截至最近一期，连续未出现的期数。最近一期出现则为 0，
  其后连续 3 期未出现则为 3。
- 历史间隔 gap：该号码相邻两次出现之间相隔的期数（不含两端出现期本身，
  即出现期差 - 1；最小为 0 表示相邻两期都出现）。
- gap_quantile：当前遗漏在该号码历史 gap 经验分布中的分位位置（0~1）。

重要：遗漏越久并不代表下一期更易出现。本模块只做描述与分层估计，
条件概率须与理论概率 6/33（红）/1/16（蓝）对照解读。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.rules import LotteryRules, DEFAULT_RULES
from src.statistics.frequency import (
    _check_type,
    _draws_matrix,
    _number_pool,
    _theory_p,
    wilson_confidence_interval,
)


def _appearance_flags(df: pd.DataFrame, number: int, number_type: str) -> np.ndarray:
    """逐期是否出现该号，布尔数组（按期号在原表中的顺序）。"""
    mat = _draws_matrix(df, number_type)
    if mat.size == 0:
        return np.zeros(0, dtype=bool)
    return (mat == number).any(axis=1)


def omission_history(
    df: pd.DataFrame,
    number: int,
    *,
    number_type: str = "red",
    rules: LotteryRules = DEFAULT_RULES,
) -> pd.Series:
    """该号历史出现间隔序列（出现期差 - 1）。样本不足 2 次出现时为空。"""
    _check_type(number_type)
    flags = _appearance_flags(df, number, number_type)
    idx = np.flatnonzero(flags)
    if idx.size < 2:
        return pd.Series(dtype="int64")
    pos = np.arange(len(df))[idx]
    gaps = np.diff(pos) - 1
    return pd.Series(gaps, dtype="int64")


def _current_omission(flags: np.ndarray) -> int:
    """从末尾往回数连续 False 的个数。"""
    n = flags.size
    cnt = 0
    for i in range(n - 1, -1, -1):
        if flags[i]:
            break
        cnt += 1
    return cnt


def current_omission(
    df: pd.DataFrame,
    *,
    number_type: str = "red",
    rules: LotteryRules = DEFAULT_RULES,
) -> pd.DataFrame:
    """每个号码的当前遗漏与历史间隔分布特征。"""
    _check_type(number_type)
    pool = _number_pool(number_type, rules)
    theory = _theory_p(number_type, rules)
    rows = []
    for num in pool:
        flags = _appearance_flags(df, int(num), number_type)
        cur = _current_omission(flags)
        gaps = omission_history(df, int(num), number_type=number_type, rules=rules)
        if len(gaps) > 0:
            max_gap = int(gaps.max())
            mean_gap = float(gaps.mean())
            median_gap = float(gaps.median())
            # 当前遗漏在该号历史 gap 分布中的经验分位
            gap_q = float((gaps <= cur).mean())
        else:
            max_gap = np.nan
            mean_gap = np.nan
            median_gap = np.nan
            gap_q = np.nan
        rows.append(
            {
                "number": int(num),
                "current_omission": cur,
                "max_gap": max_gap,
                "mean_gap": mean_gap,
                "median_gap": median_gap,
                "gap_quantile": gap_q,
                "gap_samples": int(len(gaps)),
                "theory_prob": theory,
            }
        )
    return pd.DataFrame(rows)


def _bucket_label(gap: int, bucket_edges: list[int] | None) -> str:
    if bucket_edges is None:
        return "all"
    edges = [0] + list(bucket_edges)
    for lo, hi in zip(edges, edges[1:]):
        if lo <= gap < hi:
            return f"{lo}-{hi - 1}"
    return f">={edges[-1]}"


def _gap_observations(flags: np.ndarray) -> list[tuple[int, int]]:
    """对单个号码，返回 [(截至 t 的当前遗漏, t+1 是否出现), ...]。

    定义：t 期出现 -> 遗漏 0；连续 k 期未出现 -> 遗漏 k。
    """
    out: list[tuple[int, int]] = []
    run = 0
    for t in range(len(flags) - 1):
        if flags[t]:
            run = 0
        else:
            run += 1
        out.append((run, 1 if flags[t + 1] else 0))
    return out


def omission_conditional_prob(
    df: pd.DataFrame,
    *,
    number_type: str = "red",
    gaps: list[int] | None = None,
    bucket_edges: list[int] | None = None,
    rules: LotteryRules = DEFAULT_RULES,
) -> pd.DataFrame:
    """按"当前遗漏值"分层，估计下一期出现的条件概率。

    对历史每一期 t（除最后一期外）计算截至 t 的当前遗漏 g，
    以 t+1 是否出现作为结果，聚合同 g 的样本。gaps 可指定关心的遗漏值；
    否则用 bucket_edges 分桶（默认 0,1,2,3,5,10）。

    返回列：gap_bucket / gap_value, n_samples, appear_count, appear_rate,
            ci_low, ci_high, theory_prob。
    """
    _check_type(number_type)
    theory = _theory_p(number_type, rules)
    if bucket_edges is None and gaps is None:
        bucket_edges = [1, 2, 3, 5, 10]

    records: list[tuple[int, int]] = []
    pool = _number_pool(number_type, rules)
    n = len(df)
    if n < 2:
        return pd.DataFrame(
            columns=[
                "gap_bucket", "n_samples", "appear_count", "appear_rate",
                "ci_low", "ci_high", "theory_prob",
            ]
        )

    for num in pool:
        flags = _appearance_flags(df, int(num), number_type)
        records.extend(_gap_observations(flags))

    rec = pd.DataFrame(records, columns=["gap", "appeared"])
    if gaps is not None:
        rec = rec[rec["gap"].isin(gaps)].copy()
        rec["gap_bucket"] = rec["gap"].map(lambda g: str(int(g)))
    else:
        rec["gap_bucket"] = rec["gap"].map(lambda g: _bucket_label(int(g), bucket_edges))

    rows = []
    for key, grp in rec.groupby("gap_bucket", sort=False):
        ns = len(grp)
        hits = int(grp["appeared"].sum())
        lo, hi = wilson_confidence_interval(hits, ns)
        rows.append(
            {
                "gap_bucket": key,
                "n_samples": ns,
                "appear_count": hits,
                "appear_rate": hits / ns if ns else 0.0,
                "ci_low": lo,
                "ci_high": hi,
                "theory_prob": theory,
                "_sort_key": int(grp["gap"].min()),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("_sort_key").drop(columns="_sort_key").reset_index(drop=True)
    return out
