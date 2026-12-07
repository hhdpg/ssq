"""统计显著性检验（文档 §8.5）。

- 模型 vs 基准：按期配对差值。
- 置信区间：区块 Bootstrap（考虑时间自相关，§8.5），非简单的 iid 重采样。
- 配对检验：Bootstrap 差值分布的置信区间是否跨 0。
- 多重检验：跨 (模型 × 指标) 用 BH 校正。

不追求给某个模型"背书"；只如实给出效应量与区间。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.statistics.frequency import multiple_test_correction

LOWER_IS_BETTER = {"red_brier", "red_logloss", "blue_brier", "blue_logloss"}


def paired_diff(
    model_results: pd.DataFrame, base_results: pd.DataFrame, metric: str
) -> np.ndarray:
    """按期对齐后，返回 model - base 的逐期差值（仅有限值）。

    方向：正差表示模型数值更大。是否更好取决于指标方向。
    """
    m = model_results.set_index("issue")[metric]
    b = base_results.set_index("issue")[metric]
    common = m.index.intersection(b.index)
    diff = (m.loc[common] - b.loc[common]).to_numpy(float)
    return diff[np.isfinite(diff)]


def block_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 2000,
    block_size: int | None = None,
    alpha: float = 0.05,
    seed: int = 20261207,
) -> tuple[float, float, float]:
    """对均值差做区块 Bootstrap，返回 (mean, ci_low, ci_high)。

    block_size 缺省用 n^(1/3) 近似，兼顾自相关与稳定性。
    """
    mean, lo, hi, _ = block_bootstrap_stats(diff, n_boot, block_size, alpha, seed)
    return mean, lo, hi


def block_bootstrap_stats(
    diff: np.ndarray,
    n_boot: int = 2000,
    block_size: int | None = None,
    alpha: float = 0.05,
    seed: int = 20261207,
) -> tuple[float, float, float, float]:
    """返回 (mean, ci_low, ci_high, boot_se)。

    boot_se 为 Bootstrap 均值分布的标准差，已隐含时间自相关，
    用于 p 值时与 CI 判据保持一致（不使用低估方差的 iid SE）。
    """
    n = len(diff)
    if n == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    if block_size is None:
        block_size = max(1, int(round(n ** (1 / 3))))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        sample = np.concatenate([diff[s : s + block_size] for s in starts])[:n]
        means[b] = sample.mean()
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return (float(diff.mean()), lo, hi, float(means.std(ddof=1)))


def evaluate_vs_baseline(
    results: dict[str, pd.DataFrame],
    baseline_name: str,
    metrics: list[str],
    n_boot: int = 2000,
    seed: int = 20261207,
) -> pd.DataFrame:
    """对每个模型×指标做配对差 + Bootstrap CI，并返回长表。"""
    base = results[baseline_name]
    rows = []
    for name, res in results.items():
        if name == baseline_name:
            continue
        for metric in metrics:
            diff = paired_diff(res, base, metric)
            if diff.size == 0:
                rows.append({
                    "model": name, "metric": metric, "n_periods": 0,
                    "mean_diff": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                    "significant": False, "direction": "n/a",
                })
                continue
            mean, lo, hi, boot_se = block_bootstrap_stats(diff, n_boot=n_boot, seed=seed)
            lower_better = metric in LOWER_IS_BETTER
            # 未校正判据：单个比较的区块 Bootstrap 95% CI 是否排除 0
            ci_excludes_zero = (lo > 0) or (hi < 0)
            if not ci_excludes_zero:
                direction = "无差异"
            elif (mean < 0 and lower_better) or (mean > 0 and not lower_better):
                direction = "模型更优"
            else:
                direction = "基准更优"
            rows.append({
                "model": name, "metric": metric, "n_periods": int(diff.size),
                "mean_diff": mean, "ci_low": lo, "ci_high": hi, "diff_se": boot_se,
                "ci_excludes_zero": bool(ci_excludes_zero), "direction": direction,
                "lower_is_better": lower_better,
            })
    return pd.DataFrame(rows)


def apply_multiple_correction(
    table: pd.DataFrame, alpha: float = 0.05, method: str = "bh"
) -> pd.DataFrame:
    """对表中全部 (模型×指标) 的 p 值做 BH 校正（跳过无效行）。

    p 值由均值差 / 区块 Bootstrap SE 得到（SE 已含时间自相关，
    与 CI 判据同源）。校正后 p_adjusted<alpha 才视为"校正后显著"。
    """
    if table.empty:
        return table
    out = table.copy()
    out["p_value"] = np.nan
    out["p_adjusted"] = np.nan
    if "diff_se" not in out.columns:
        return out

    from scipy.stats import norm

    mean = out["mean_diff"].to_numpy(float)
    se = out["diff_se"].to_numpy(float)
    valid = np.isfinite(mean) & np.isfinite(se) & (se > 0)
    if not valid.any():
        return out
    p = np.full(len(out), np.nan)
    p[valid] = 2 * (1 - norm.cdf(np.abs(mean[valid]) / se[valid]))
    out.loc[valid, "p_value"] = p[valid]
    out.loc[valid, "p_adjusted"] = multiple_test_correction(p[valid], method)
    out["significant_adjusted"] = out["p_adjusted"] < alpha
    return out
