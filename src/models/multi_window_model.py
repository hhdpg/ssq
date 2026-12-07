"""M2：多窗口模型（文档 §7.3）。

初始窗口：30/50/100/200/500/全历史。
分数 = 各窗口频率标准化后的加权和。

关键约束（§7.3）：权重不得凭经验固定为"最佳"。默认等权作为基线；
若传入权重，必须由调用方在训练数据内部的时间验证集上选定（本类不代劳，
也不提供"最优权重"常量）。标准化用窗口内频率相对理论值的偏差，
使不同长度窗口可比。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import (
    BaseModel,
    counts_from_blue_vector,
    counts_from_red_matrix,
    make_prediction,
)
from src.rules import LotteryRules, DEFAULT_RULES

DEFAULT_WINDOWS = (30, 50, 100, 200, 500)


def _window_rate(
    history: pd.DataFrame,
    window: int | None,
    number_type: str,
    rules: LotteryRules,
) -> np.ndarray:
    h = history if window is None else history.iloc[-window:] if len(history) > window else history
    n = len(h)
    if n == 0:
        return np.zeros(
            rules.red_max - rules.red_min + 1
            if number_type == "red"
            else rules.blue_max - rules.blue_min + 1
        )
    if number_type == "red":
        pool = rules.red_max - rules.red_min + 1
        counts = counts_from_red_matrix(
            h[[f"red_{i}" for i in range(1, 7)]].to_numpy(), pool,
            offset=rules.red_min,
        )
    else:
        pool = rules.blue_max - rules.blue_min + 1
        counts = counts_from_blue_vector(
            h["blue"].to_numpy(), pool, offset=rules.blue_min
        )
    return counts / n


class MultiWindowModel(BaseModel):
    name = "multi_window"

    def __init__(
        self,
        rules: LotteryRules = DEFAULT_RULES,
        windows: tuple[int, ...] = DEFAULT_WINDOWS,
        weights: dict[int | None, float] | None = None,
    ):
        super().__init__(rules)
        # 始终包含全历史窗口（None）
        self.windows: tuple[int | None, ...] = (*windows, None)
        self.weights = weights  # None => 等权

    def _score(self, history: pd.DataFrame, number_type: str) -> np.ndarray:
        theory = (
            self.rules.red_marginal_probability()
            if number_type == "red"
            else self.rules.blue_marginal_probability()
        )
        parts, ws = [], []
        for w in self.windows:
            rate = _window_rate(history, w, number_type, self.rules)
            # 标准化：相对理论值的偏差，可视化/加权更稳定
            norm = (rate - theory) / theory
            parts.append(norm)
            ws.append(1.0 if self.weights is None else float(self.weights.get(w, 0.0)))
        ws = np.asarray(ws)
        if ws.sum() == 0:
            ws = np.ones_like(ws) / len(ws)
        else:
            ws = ws / ws.sum()
        stacked = np.vstack(parts)
        return (stacked * ws[:, None]).sum(axis=0)

    def predict_red(self, as_of_issue: str) -> pd.DataFrame:
        hist = self._require_fit()
        return make_prediction(
            self.red_numbers(), score=self._score(hist, "red"), probability=None
        )

    def predict_blue(self, as_of_issue: str) -> pd.DataFrame:
        hist = self._require_fit()
        return make_prediction(
            self.blue_numbers(), score=self._score(hist, "blue"), probability=None
        )
