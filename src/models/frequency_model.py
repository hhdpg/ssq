"""M1：历史频率模型（文档 §7.2）。

- 全历史频率 / 最近窗口频率 / 平滑频率。
- 输出 score = 频率（越大越靠前）。

严格而言频率不是概率，故此模型 probability 一律 None（由 BaseModel 默认）。
- 该模型是描述性基线，不默认"高频号未来更易出现"。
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


class FrequencyModel(BaseModel):
    name = "frequency"

    def __init__(
        self,
        rules: LotteryRules = DEFAULT_RULES,
        window: int | None = None,
        smoothing: float = 0.0,
    ):
        super().__init__(rules)
        self.window = window          # None=全历史
        self.smoothing = smoothing    # 拉普拉斯平滑的伪计数

    def _slice(self, history: pd.DataFrame) -> pd.DataFrame:
        if self.window is None or len(history) <= self.window:
            return history
        return history.iloc[-self.window :]

    def _rate(self, history: pd.DataFrame, number_type: str) -> np.ndarray:
        h = self._slice(history)
        n = len(h)
        if number_type == "red":
            pool = self.rules.red_max - self.rules.red_min + 1
            counts = counts_from_red_matrix(
                self._red_matrix(h), pool, offset=self.rules.red_min
            )
            denom = n if n > 0 else 1
        else:
            pool = self.rules.blue_max - self.rules.blue_min + 1
            counts = counts_from_blue_vector(
                self._blue_vector(h), pool, offset=self.rules.blue_min
            )
            denom = n if n > 0 else 1
        if self.smoothing > 0:
            return (counts + self.smoothing) / (denom + 2 * self.smoothing)
        return counts / denom

    def predict_red(self, as_of_issue: str) -> pd.DataFrame:
        hist = self._require_fit()
        rate = self._rate(hist, "red")
        return make_prediction(self.red_numbers(), score=rate, probability=None)

    def predict_blue(self, as_of_issue: str) -> pd.DataFrame:
        hist = self._require_fit()
        rate = self._rate(hist, "blue")
        return make_prediction(self.blue_numbers(), score=rate, probability=None)
