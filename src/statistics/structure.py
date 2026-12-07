"""期级结构统计（文档 §6.3）。

每期计算：和值、跨度、奇偶、大小、三区、连号对、同尾对、与上一期红球重合数。
区间/大小/三区口径来自 feature_config.yaml，结果同时返回口径，避免报告不一致。

注意：这些是描述性结构指标。公平独立假设下，任何结构筛选都不会改变单注理论概率。
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from src.config import get_feature_config
from src.rules import LotteryRules, DEFAULT_RULES
from src.utils.logging import get_logger

logger = get_logger(__name__)

RED_COLS = [f"red_{i}" for i in range(1, 7)]
DEFAULT_SIZE_SPLIT = 16
DEFAULT_THREE_ZONE = [[1, 11], [12, 22], [23, 33]]


def _cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    """config 为 structure 配置块；None 时从 feature_config.yaml 读取 structure 段。"""
    if config is not None:
        return config
    return get_feature_config().get("structure", {})


def zone_definition(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """返回当前结构口径（供页面/报告展示）。"""
    st = _cfg(config)
    return {
        "size_split": st.get("size_split", DEFAULT_SIZE_SPLIT),
        "size_rule": f"小号 1..{st.get('size_split', DEFAULT_SIZE_SPLIT)}，"
        f"大号 {st.get('size_split', DEFAULT_SIZE_SPLIT) + 1}..33",
        "three_zone": st.get("three_zone", DEFAULT_THREE_ZONE),
    }


def _consecutive_pairs(nums: list[int]) -> int:
    s = sorted(nums)
    return sum(1 for a, b in zip(s, s[1:]) if b - a == 1)


def _same_tail_pairs(nums: list[int]) -> int:
    tails = [n % 10 for n in nums]
    return sum(1 for a, b in combinations(tails, 2) if a == b)


def draw_structure(
    df: pd.DataFrame,
    rules: LotteryRules = DEFAULT_RULES,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """逐期结构表。按 issue 升序计算 overlap_prev（首期为 NaN）。

    分区口径取自 config（structure 块）；未提供时使用默认值。
    rules 用于断言号码存在越界（数据本应已通过阶段1校验，此处兜底告警）。
    """
    if df is None or df.empty or not set(RED_COLS).issubset(df.columns):
        return pd.DataFrame(
            columns=[
                "issue", "sum", "span", "odd_count", "even_count",
                "big_count", "small_count", "zone1", "zone2", "zone3",
                "consecutive_pairs", "same_tail_pairs", "overlap_prev",
            ]
        )

    st = _cfg(config)
    split = st.get("size_split", DEFAULT_SIZE_SPLIT)
    zones = st.get("three_zone", DEFAULT_THREE_ZONE)

    d = df.copy()
    if "issue" in d.columns:
        d = d.sort_values("issue").reset_index(drop=True)

    reds = d[RED_COLS].to_numpy()
    if reds.size and (
        reds.min() < rules.red_min or reds.max() > rules.red_max
    ):
        logger.warning(
            "red numbers out of range [%d,%d] in structure input",
            rules.red_min, rules.red_max,
        )
    rows = []
    prev_set: set[int] | None = None
    for idx in range(len(d)):
        nums = [int(x) for x in reds[idx]]
        s = sorted(nums)
        total = sum(nums)
        odd = sum(1 for n in nums if n % 2 == 1)
        big = sum(1 for n in nums if n > split)
        zc = [
            sum(1 for n in nums if lo <= n <= hi) for lo, hi in zones
        ]
        overlap = (
            len(prev_set.intersection(nums)) if prev_set is not None else np.nan
        )
        rows.append(
            {
                "issue": d["issue"].iloc[idx] if "issue" in d.columns else idx,
                "sum": total,
                "span": max(nums) - min(nums),
                "odd_count": odd,
                "even_count": len(nums) - odd,
                "big_count": big,
                "small_count": len(nums) - big,
                "zone1": zc[0] if len(zc) > 0 else 0,
                "zone2": zc[1] if len(zc) > 1 else 0,
                "zone3": zc[2] if len(zc) > 2 else 0,
                "consecutive_pairs": _consecutive_pairs(nums),
                "same_tail_pairs": _same_tail_pairs(nums),
                "overlap_prev": overlap,
            }
        )
        prev_set = set(nums)
    return pd.DataFrame(rows)


_STRUCT_COLS = [
    "sum", "span", "odd_count", "even_count", "big_count", "small_count",
    "zone1", "zone2", "zone3", "consecutive_pairs", "same_tail_pairs",
    "overlap_prev",
]


def structure_summary(
    df: pd.DataFrame,
    *,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """各结构指标的均值/标准差/分位数汇总（描述性）。"""
    ds = draw_structure(df, config=config)
    if ds.empty:
        return pd.DataFrame(columns=["metric", "mean", "std", "min", "q25", "q50", "q75", "max"])
    rows = []
    for col in _STRUCT_COLS:
        series = ds[col].dropna()
        if series.empty:
            continue
        rows.append(
            {
                "metric": col,
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "q25": float(series.quantile(0.25)),
                "q50": float(series.median()),
                "q75": float(series.quantile(0.75)),
                "max": float(series.max()),
            }
        )
    return pd.DataFrame(rows)
