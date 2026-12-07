"""时间顺序一期一评的基线对比（文档 §7、§8）。

流程（对每个目标期 t）：
1. 只用 issue < t 的历史 fit 模型（防止未来信息）。
2. 生成号码分数/概率。
3. 用 t 期真实结果计算指标。
4. 与随机基准在同一测试期上配对比较（§12.4：模型与基准测试期必须完全一致）。

本模块只做**基线阶段**的评估；正式 walk-forward 回测在阶段4细化
（expanding-window 重训、置信区间、多重检验）。
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtest import metrics as M
from src.data.timeline import sort_by_issue
from src.models.base import BaseModel
from src.rules import LotteryRules, DEFAULT_RULES
from src.utils.logging import get_logger

logger = get_logger(__name__)

RED_COLS = [f"red_{i}" for i in range(1, 7)]


@dataclass
class PeriodMetrics:
    issue: str
    model: str
    red_brier: float
    red_logloss: float
    blue_brier: float
    blue_logloss: float
    red_top6_hits: int
    red_top10_hits: int
    red_mean_rank: float
    blue_top1_hit: int
    blue_top3_hits: int


def _labels_red(row: pd.Series, rules: LotteryRules) -> np.ndarray:
    y = np.zeros(rules.red_max - rules.red_min + 1, dtype=int)
    for c in RED_COLS:
        y[int(row[c]) - rules.red_min] = 1
    return y


def _labels_blue(row: pd.Series, rules: LotteryRules) -> np.ndarray:
    y = np.zeros(rules.blue_max - rules.blue_min + 1, dtype=int)
    y[int(row["blue"]) - rules.blue_min] = 1
    return y


def _model_prob(pred: pd.DataFrame, target_sum: float) -> np.ndarray | None:
    """取模型概率；若模型只给 score（probability 全 NA），返回 None。

    不对 score 强行转换——score 排序分不是概率，硬转成概率再算 Brier/LogLoss
    会得出无意义且误导的结论（违背 §11.1 score≠probability）。需要对比时，
    只对提供可信概率的模型（random/bayesian）计算概率类指标。
    """
    prob = pred["probability"].to_numpy(dtype=float)
    if np.all(np.isnan(prob)):
        return None
    return prob


def evaluate_model(
    model: BaseModel,
    all_draws: pd.DataFrame,
    start_issue: str | None = None,
    end_issue: str | None = None,
    min_train_draws: int = 500,
    rules: LotteryRules = DEFAULT_RULES,
    seed: int = 20261207,
) -> pd.DataFrame:
    """对模型逐期评估，返回逐期指标明细。

    每期：用 issue < t 的历史 fit，再预测 t。历史不足 min_train_draws 跳过。
    Top-K 在分数并列时用固定种子随机打破，保证「恒定分数模型」不会退化为
    固定选号。
    """
    df = sort_by_issue(all_draws)
    issues = df["issue"].tolist()
    if start_issue is not None:
        issues = [i for i in issues if i >= start_issue]
    if end_issue is not None:
        issues = [i for i in issues if i <= end_issue]

    rows: list[PeriodMetrics] = []
    for t in issues:
        hist = df[df["issue"] < t]
        if len(hist) < min_train_draws:
            continue
        model.fit(hist)
        pred_r = model.predict_red(t)
        pred_b = model.predict_blue(t)
        row = df[df["issue"] == t].iloc[0]
        y_r = _labels_red(row, rules)
        y_b = _labels_blue(row, rules)

        p_r = _model_prob(pred_r, rules.red_count)
        p_b = _model_prob(pred_b, rules.blue_count)
        s_r = pred_r["score"].to_numpy(float)
        s_b = pred_b["score"].to_numpy(float)
        rng = np.random.default_rng(seed + (zlib.crc32(t.encode()) & 0xFFFF))

        def _maybe(fn, prob, labels):
            return fn(prob, labels) if prob is not None else float("nan")

        rows.append(
            PeriodMetrics(
                issue=t,
                model=model.name,
                red_brier=_maybe(M.brier_score, p_r, y_r),
                red_logloss=_maybe(M.log_loss, p_r, y_r),
                blue_brier=_maybe(M.brier_score, p_b, y_b),
                blue_logloss=_maybe(M.log_loss, p_b, y_b),
                red_top6_hits=M.top_k_hits(s_r, y_r, 6, rng),
                red_top10_hits=M.top_k_hits(s_r, y_r, 10, rng),
                red_mean_rank=M.mean_actual_rank(s_r, y_r),
                blue_top1_hit=M.top_k_hits(s_b, y_b, 1, rng),
                blue_top3_hits=M.top_k_hits(s_b, y_b, 3, rng),
            )
        )

    out = pd.DataFrame([r.__dict__ for r in rows])
    logger.info("evaluated %s on %d periods", model.name, len(out))
    return out


def compare_to_random(
    model_results: pd.DataFrame,
    random_results: pd.DataFrame,
    metric: str = "red_brier",
) -> dict:
    """配对比较：模型与随机基准在**相同测试期**上的逐期差值。

    返回均值差、模型胜率、配对 t 近似（仅作参考，正式区间见阶段4）。
    """
    merged = model_results.merge(
        random_results, on="issue", suffixes=("_model", "_random")
    )
    m = merged[f"{metric}_model"].to_numpy(float)
    r = merged[f"{metric}_random"].to_numpy(float)
    valid = np.isfinite(m) & np.isfinite(r)
    m, r = m[valid], r[valid]
    if len(m) == 0:
        return {
            "metric": metric,
            "n_periods": 0,
            "model_mean": None,
            "random_mean": None,
            "mean_diff": None,
            "model_win_rate": None,
            "lower_is_better": metric.endswith(("brier", "logloss")),
            "note": "该模型不提供概率，此概率类指标不适用",
        }
    diff = m - r
    n = len(diff)

    # Brier/LogLoss 越小越好：diff<0 表示模型更优
    lower_is_better = metric.endswith(("brier", "logloss"))
    wins = int((diff < 0).sum()) if lower_is_better else int((diff > 0).sum())

    result = {
        "metric": metric,
        "n_periods": n,
        "model_mean": float(np.nanmean(m)),
        "random_mean": float(np.nanmean(r)),
        "mean_diff": float(np.nanmean(diff)),
        "model_win_rate": wins / n if n else float("nan"),
        "lower_is_better": lower_is_better,
    }
    if n > 1:
        sd = np.nanstd(diff, ddof=1)
        result["diff_std"] = float(sd)
        result["diff_se"] = float(sd / np.sqrt(n))
    return result
