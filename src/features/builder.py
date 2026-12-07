"""逐期逐号特征工程（文档 §5）。

样本布局：
- 红球：每期 33 行（每号一行），label = 该号是否出现在该期红球。
- 蓝球：每期 16 行，label = 该号是否为该期蓝球。

防泄漏铁律（§5.1）：
- 对目标期 t 的特征，**只用 issue < t** 的数据计算。
- 特征构建采用"滚动到 t 之前"的累计视图，绝不读取 t 及之后的开奖号。
- label 可以读 t 期真实结果（训练需要），但特征绝不能。
- 本模块提供 `build_features_for_issue`（单期）+ `build_panel`（多期），
  以及 `assert_no_leakage` 自检。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.timeline import sort_by_issue
from src.rules import LotteryRules, DEFAULT_RULES

RED_COLS = [f"red_{i}" for i in range(1, 7)]
DEFAULT_WINDOWS = (30, 50, 100, 200, 500)


# ---------------------------------------------------------------------------
# 单期单号特征
# ---------------------------------------------------------------------------
def _appearance_series(history: pd.DataFrame, number_type: str, number: int,
                       rules: LotteryRules) -> np.ndarray:
    if number_type == "red":
        mat = history[RED_COLS].to_numpy()
    else:
        mat = history[["blue"]].to_numpy()
    return (mat == number).any(axis=1).astype(int)


def _number_features(
    history: pd.DataFrame,
    number: int,
    number_type: str,
    windows: tuple[int, ...],
    rules: LotteryRules,
) -> dict[str, float]:
    """仅依赖 history（issue < t）的单号特征。"""
    app = _appearance_series(history, number_type, number, rules)
    n = len(app)
    feats: dict[str, float] = {}

    for w in windows:
        avail = min(w, n)
        cnt = int(app[-avail:].sum()) if avail > 0 else 0
        feats[f"freq_{w}"] = cnt
        feats[f"rate_{w}"] = cnt / avail if avail > 0 else np.nan
        feats[f"avail_{w}"] = avail

    # 当前遗漏：末尾连续 0 的个数
    cur = 0
    for v in app[::-1]:
        if v == 1:
            break
        cur += 1
    feats["current_omission"] = cur

    # 历史间隔
    idx = np.flatnonzero(app == 1)
    if idx.size >= 2:
        gaps = np.diff(idx) - 1
        feats["mean_gap"] = float(gaps.mean())
        feats["median_gap"] = float(np.median(gaps))
        feats["max_gap"] = int(gaps.max())
        feats["gap_quantile"] = float((gaps <= cur).mean())
        feats["gap_samples"] = int(gaps.size)
    else:
        feats["mean_gap"] = np.nan
        feats["median_gap"] = np.nan
        feats["max_gap"] = np.nan
        feats["gap_quantile"] = np.nan
        feats["gap_samples"] = int(max(idx.size - 1, 0))

    # 趋势
    def rate(w: int) -> float:
        avail = min(w, n)
        return int(app[-avail:].sum()) / avail if avail > 0 else np.nan

    feats["trend_30_vs_100"] = rate(30) - rate(100)
    feats["trend_50_vs_200"] = rate(50) - rate(200)
    return feats


def _draw_level_features(history: pd.DataFrame, number: int) -> dict[str, float]:
    """期级结构特征（§5.3），只用 history。描述"该号相对上期的关系"与近期结构。"""
    n = len(history)
    if n == 0:
        return {
            "prev_draw_overlap_if_in": np.nan,
            "recent_sum_mean": np.nan,
            "recent_odd_mean": np.nan,
            "recent_span_mean": np.nan,
        }
    reds = history[RED_COLS].to_numpy()
    last = set(int(x) for x in reds[-1])
    prev_overlap = len(last & set(int(x) for x in reds[-2])) if n >= 2 else np.nan
    recent = reds[-min(30, n):]
    sums = recent.sum(axis=1)
    odds = (recent % 2 == 1).sum(axis=1)
    spans = recent.max(axis=1) - recent.min(axis=1)
    return {
        # 若该号在上一期出现，则与上一期重合数已知；否则不适用
        "prev_draw_overlap_if_in": prev_overlap if number in last else 0.0,
        "recent_sum_mean": float(sums.mean()),
        "recent_odd_mean": float(odds.mean()),
        "recent_span_mean": float(spans.mean()),
        "in_last_draw": 1.0 if number in last else 0.0,
    }


def build_features_for_issue(
    history: pd.DataFrame,
    number_type: str = "red",
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    rules: LotteryRules = DEFAULT_RULES,
    with_labels: bool = True,
    target_row: pd.Series | None = None,
) -> pd.DataFrame:
    """对单个目标期构建面板特征。

    history: 严格早于目标期的历史（调用方保证）。
    target_row: 目标期真实开奖行（仅用于生成 label；不参与任何特征）。
    """
    history = sort_by_issue(history)
    nums = (
        list(rules.red_range) if number_type == "red" else list(rules.blue_range)
    )
    rows = []
    for num in nums:
        feats = _number_features(history, num, number_type, windows, rules)
        if number_type == "red":
            feats.update(_draw_level_features(history, num))
        feats["number"] = num
        if with_labels and target_row is not None:
            if number_type == "red":
                label = int(num in target_row[RED_COLS].to_numpy())
            else:
                label = int(num == target_row["blue"])
            feats["label"] = label
        rows.append(feats)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 多期面板（训练/评估用）
# ---------------------------------------------------------------------------
def build_panel(
    draws: pd.DataFrame,
    number_type: str = "red",
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    rules: LotteryRules = DEFAULT_RULES,
    min_history: int = 1,
    start_issue: str | None = None,
    end_issue: str | None = None,
) -> pd.DataFrame:
    """为多期构建"期×号"长表，每行含 issue、number、特征、label。

    每期特征只用到该期之前的历史，期与期之间独立计算，绝无跨期未来信息。
    """
    df = sort_by_issue(draws)
    issues = df["issue"].tolist()
    frames = []
    for i, t in enumerate(issues):
        if start_issue is not None and t < start_issue:
            continue
        if end_issue is not None and t > end_issue:
            continue
        hist = df.iloc[:i]
        if len(hist) < min_history:
            continue
        panel = build_features_for_issue(
            hist, number_type, windows, rules,
            with_labels=True, target_row=df.iloc[i],
        )
        panel.insert(0, "issue", t)
        frames.append(panel)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """排除 issue/number/label 的特征列。"""
    return [c for c in df.columns if c not in ("issue", "number", "label")]
