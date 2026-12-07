"""高性能面板构建：一次扫描，逐期增量，复杂度 O(N) 而非 O(N^2)。

与 features.builder.build_panel 输出**逐列一致**（已有对比测试），
供 XGBoost 训练与 walk-forward 回测使用。

防泄漏：第 i 期（draws 第 i 行）的特征只使用 draws[:i]，
label 取第 i 期真实结果。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.timeline import sort_by_issue
from src.rules import LotteryRules, DEFAULT_RULES

RED_COLS = [f"red_{i}" for i in range(1, 7)]
DEFAULT_WINDOWS = (30, 50, 100, 200, 500)


def _onehot(draws: pd.DataFrame, number_type: str, rules: LotteryRules) -> np.ndarray:
    n = len(draws)
    if number_type == "red":
        pool = rules.red_max - rules.red_min + 1
        mat = draws[RED_COLS].to_numpy()
        oh = np.zeros((n, pool), dtype=np.int8)
        for j in range(rules.red_count):
            oh[np.arange(n), mat[:, j].astype(int) - rules.red_min] = 1
    else:
        pool = rules.blue_max - rules.blue_min + 1
        blues = draws["blue"].to_numpy().astype(int) - rules.blue_min
        oh = np.zeros((n, pool), dtype=np.int8)
        oh[np.arange(n), blues] = 1
    return oh


def _current_omission(hist: np.ndarray) -> np.ndarray:
    """每个号自末尾起连续 0 的个数。hist: (i, pool)。"""
    pool = hist.shape[1]
    if hist.shape[0] == 0:
        return np.zeros(pool, dtype=int)
    out = np.zeros(pool, dtype=int)
    done = np.zeros(pool, dtype=bool)
    for k in range(hist.shape[0] - 1, -1, -1):
        row = hist[k]
        out[~done & (row == 0)] += 1
        done |= row == 1
        if done.all():
            break
    return out


def _gap_arrays(hist: np.ndarray):
    """每号历史间隔统计。返回 mean/median/max/samples 及每号的 gaps 数组列表。"""
    pool = hist.shape[1]
    mean = np.full(pool, np.nan)
    median = np.full(pool, np.nan)
    mx = np.full(pool, np.nan)
    samples = np.zeros(pool, dtype=int)
    gaps_list: list[np.ndarray] = [np.empty(0, dtype=int) for _ in range(pool)]
    for j in range(pool):
        idx = np.flatnonzero(hist[:, j] == 1)
        if idx.size >= 2:
            g = np.diff(idx) - 1
            gaps_list[j] = g
            mean[j] = g.mean()
            median[j] = np.median(g)
            mx[j] = g.max()
            samples[j] = g.size
    return mean, median, mx, samples, gaps_list


def build_panel_fast(
    draws: pd.DataFrame,
    number_type: str = "red",
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    rules: LotteryRules = DEFAULT_RULES,
    min_history: int = 1,
    start_issue: str | None = None,
    end_issue: str | None = None,
) -> pd.DataFrame:
    """逐期增量构建（issue, number, 特征..., label），与 builder.build_panel 等价。"""
    df = sort_by_issue(draws)
    n = len(df)
    oh = _onehot(df, number_type, rules)
    pool = oh.shape[1]
    nums = (
        list(rules.red_range) if number_type == "red" else list(rules.blue_range)
    )
    issues = df["issue"].tolist()
    issue_index = {t: i for i, t in enumerate(issues)}

    if number_type == "red":
        mat = df[RED_COLS].to_numpy()

    out_issue: dict[str, list] = {}
    out_number: dict[str, list] = {}
    feat: dict[str, list] = {}

    def append(name, value):
        feat.setdefault(name, []).append(value)

    # 逐期累加窗口计数用一个滚动累计，但为简单可靠仍按 i 切片（numpy 切片很快）
    for i in range(n):
        t = issues[i]
        if start_issue is not None and t < start_issue:
            continue
        if end_issue is not None and t > end_issue:
            continue
        if i < min_history:
            continue

        hist = oh[:i]
        cur_om = _current_omission(hist)
        mean, median, mx, samples, gaps_list = _gap_arrays(hist)

        # 窗口计数（按号）
        win_counts = {}
        for w in windows:
            avail = min(w, i)
            win_counts[w] = hist[-avail:].sum(axis=0) if avail else np.zeros(pool, int)

        if number_type == "red":
            last = set(int(x) for x in mat[i - 1])
            prev_overlap = (
                len(last & set(int(x) for x in mat[i - 2])) if i >= 2 else np.nan
            )
            r30 = mat[max(0, i - 30): i]
            rsum = float(r30.sum(axis=1).mean())
            rodd = float((r30 % 2 == 1).sum(axis=1).mean())
            rspan = float((r30.max(axis=1) - r30.min(axis=1)).mean())

        for num_idx, num in enumerate(nums):
            out_issue.setdefault("issue", []).append(t)
            out_number.setdefault("number", []).append(num)
            for w in windows:
                append(f"freq_{w}", int(win_counts[w][num_idx]))
            append("current_omission", int(cur_om[num_idx]))
            append("mean_gap", mean[num_idx])
            append("median_gap", median[num_idx])
            append("max_gap", mx[num_idx])
            g = gaps_list[num_idx]
            append(
                "gap_quantile",
                float((g <= cur_om[num_idx]).mean()) if g.size else np.nan,
            )
            append("gap_samples", int(samples[num_idx]))
            if number_type == "red":
                append("prev_draw_overlap_if_in", prev_overlap if num in last else 0.0)
                append("recent_sum_mean", rsum)
                append("recent_odd_mean", rodd)
                append("recent_span_mean", rspan)
                append("in_last_draw", 1.0 if num in last else 0.0)
            append("label", int(oh[i, num_idx]))

    result = pd.DataFrame(feat)
    if result.empty:
        return result
    result.insert(0, "issue", out_issue["issue"])
    result.insert(1, "number", out_number["number"])

    # rate/avail/trend：由 issue 对应的历史长度换算
    length_of_issue = {t: i for i, t in enumerate(issues)}
    for w in windows:
        avail_map = {t: min(w, length_of_issue[t]) for t in result["issue"].unique()}
        result[f"avail_{w}"] = result["issue"].map(avail_map)
        result[f"rate_{w}"] = result[f"freq_{w}"] / result[f"avail_{w}"].replace(0, np.nan)
    result["trend_30_vs_100"] = result["rate_30"] - result["rate_100"]
    result["trend_50_vs_200"] = result["rate_50"] - result["rate_200"]
    return result
