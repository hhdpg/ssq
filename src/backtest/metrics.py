"""概率与排序评价指标（文档 §8.3）。

指标分工：
- Brier / Log Loss / 校准：需要**概率**。若模型只给 score（如 frequency、
  multi_window），必须先显式转换成概率（`to_probability`），转换方式与假设
  必须记录，不得把原始 score 直接当概率。
- Top-K 命中数、平均预测排名：只用**排序**，score 或 probability 均可。

所有指标按期计算，返回逐期明细，便于后续配对检验（§8.5）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12


def brier_score(prob: np.ndarray, labels: np.ndarray) -> float:
    """逐期 Brier = mean((p - y)^2)，在全部候选号码上计算（§8.3）。"""
    prob = np.asarray(prob, float)
    labels = np.asarray(labels, float)
    return float(np.mean((prob - labels) ** 2))


def log_loss(prob: np.ndarray, labels: np.ndarray) -> float:
    """逐期 Log Loss = -mean(y*ln p + (1-y)*ln(1-p))，全候选计算。"""
    p = np.clip(np.asarray(prob, float), EPS, 1 - EPS)
    y = np.asarray(labels, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def top_k_hits(
    scores: np.ndarray, labels: np.ndarray, k: int, rng: np.random.Generator | None = None
) -> int:
    """按分数降序取前 k 个，统计其中实际命中（标签=1）个数。

    分数并列时随机打破（rng 给定则用其种子），避免恒定分数退化为固定选号。
    若需"纯随机基准"，请用 benchmark 模块的理论期望，而非本函数。
    """
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    k = min(k, len(scores))
    if rng is not None:
        # 加极小随机扰动打破并列，不影响真实分数排序
        scores = scores + rng.random(len(scores)) * 1e-9
    idx = np.argsort(-scores, kind="stable")[:k]
    return int(labels[idx].sum())


def mean_actual_rank(scores: np.ndarray, labels: np.ndarray) -> float:
    """实际命中号码的平均预测排名（1=最靠前）。无命中返回 nan。"""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    hits = np.flatnonzero(labels == 1)
    if hits.size == 0:
        return float("nan")
    # 排名：分数越大排名越靠前，相同分数取稳定顺序
    order = np.argsort(-scores, kind="stable")
    rank_of = np.empty(len(scores), int)
    rank_of[order] = np.arange(1, len(scores) + 1)
    return float(rank_of[hits].mean())


def calibration_curve(prob: np.ndarray, labels: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """概率校准曲线：分箱后每箱的平均预测概率 vs 实际频率。"""
    prob = np.asarray(prob, float)
    labels = np.asarray(labels, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin": b,
                "bin_low": edges[b],
                "bin_high": edges[b + 1],
                "n": int(mask.sum()),
                "mean_pred": float(prob[mask].mean()),
                "mean_actual": float(labels[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def to_probability(
    scores: np.ndarray, target_sum: float, temperature: float | None = None
) -> np.ndarray:
    """把原始分数转换为和为 target_sum 的伪概率（带温度 softmax）。

    仅用于让只给 score 的模型也能**参考性地**算 Brier/LogLoss；
    转换后不是真实概率，报告中必须标注。用 softmax 而非线性占比，避免把
    最低分号压成 ~0 概率而遭受不合理的 logloss 惩罚（这不是评测意图）。
    temperature=None 时用分数标准差的量级做自适应回温。
    """
    s = np.asarray(scores, float)
    if not np.all(np.isfinite(s)):
        s = np.where(np.isfinite(s), s, np.nanmedian(s) if np.any(np.isfinite(s)) else 0.0)
    if temperature is None:
        sd = float(np.std(s))
        temperature = sd if sd > 1e-12 else 1.0
    z = (s - s.max()) / temperature
    e = np.exp(z)
    return e / e.sum() * target_sum
