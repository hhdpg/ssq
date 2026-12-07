"""严格 walk-forward 回测（文档 §8）。

原则：
1. 对每个目标期 t 只读 issue < t 的数据拟合。
2. 用当时可用数据生成特征，预测 t。
3. 所有模型在**同一测试期集合**上评估（§12.4）。
4. 逐期配对差值，区块 Bootstrap 估计置信区间，多重检验校正。

为控制成本支持 retrain_interval：每 N 期重训一次，中间期沿用上一次模型
（特征仍逐期按历史生成，见 §8.2）。但预测必须"先持久化再评分"，
本实现返回逐期明细，持久化由调用方负责。

指标口径：
- 概率类（Brier/LogLoss）：只对提供概率的模型计算。
- 排序类（Top-K 命中、平均排名）：所有模型都可算。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtest import metrics as M
from src.backtest.evaluator import _labels_blue, _labels_red, _model_prob
from src.data.timeline import sort_by_issue
from src.models.base import BaseModel
from src.rules import LotteryRules, DEFAULT_RULES
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class WalkForwardConfig:
    start_issue: str | None = None
    end_issue: str | None = None
    min_train_draws: int = 500
    retrain_interval: int = 1
    seed: int = 20261207


def run_walk_forward(
    model: BaseModel,
    all_draws: pd.DataFrame,
    config: WalkForwardConfig,
    rules: LotteryRules = DEFAULT_RULES,
) -> pd.DataFrame:
    """返回逐期指标明细（列同 PeriodMetrics + issue/model）。"""
    df = sort_by_issue(all_draws)
    issues = df["issue"].tolist()
    idx_of = {t: i for i, t in enumerate(issues)}

    target_issues = [t for t in issues if _in_range(t, config.start_issue, config.end_issue)]

    records = []
    last_train_at = None
    for t in target_issues:
        i = idx_of[t]
        hist = df.iloc[:i]
        if len(hist) < config.min_train_draws:
            continue

        # 到重训点才 fit（首个可评估期必训）；非重训期也把历史视图更新到最新，
        # 保证特征逐期按截至 t 的历史生成（§8.2），只是模型权重不重训。
        need = last_train_at is None or (i - last_train_at) >= config.retrain_interval
        if need:
            model.fit(hist)
            last_train_at = i
        else:
            model.set_history_view(hist)

        pred_r = model.predict_red(t)
        pred_b = model.predict_blue(t)
        row = df.iloc[i]
        y_r = _labels_red(row, rules)
        y_b = _labels_blue(row, rules)

        p_r = _model_prob(pred_r, rules.red_count)
        p_b = _model_prob(pred_b, rules.blue_count)
        s_r = pred_r["score"].to_numpy(float)
        s_b = pred_b["score"].to_numpy(float)
        rng = np.random.default_rng(config.seed + i)

        rec = {
            "issue": t,
            "model": model.name,
            "red_brier": M.brier_score(p_r, y_r) if p_r is not None else np.nan,
            "red_logloss": M.log_loss(p_r, y_r) if p_r is not None else np.nan,
            "blue_brier": M.brier_score(p_b, y_b) if p_b is not None else np.nan,
            "blue_logloss": M.log_loss(p_b, y_b) if p_b is not None else np.nan,
            "red_top6_hits": M.top_k_hits(s_r, y_r, 6, rng),
            "red_top10_hits": M.top_k_hits(s_r, y_r, 10, rng),
            "red_mean_rank": M.mean_actual_rank(s_r, y_r),
            "blue_top1_hit": M.top_k_hits(s_b, y_b, 1, rng),
            "blue_top3_hits": M.top_k_hits(s_b, y_b, 3, rng),
        }
        records.append(rec)

    out = pd.DataFrame(records)
    logger.info("walk-forward %s: %d periods", model.name, len(out))
    return out


def _in_range(t: str, start: str | None, end: str | None) -> bool:
    if start is not None and t < start:
        return False
    if end is not None and t > end:
        return False
    return True
