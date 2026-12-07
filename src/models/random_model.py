"""M0：理论随机基线（文档 §7.1）。

- 红/蓝每个号码的边际概率 = 理论值 6/33、1/16，这是唯一可信的"概率"。
- score 设为常数 0（排名无意义），绝不能把常数分当预测优势。
- 作为所有模型对比的基准。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import BaseModel, make_prediction
from src.rules import LotteryRules, DEFAULT_RULES


class RandomModel(BaseModel):
    name = "random"

    def __init__(self, rules: LotteryRules = DEFAULT_RULES, seed: int | None = None):
        super().__init__(rules)
        self.seed = seed

    def predict_red(self, as_of_issue: str) -> pd.DataFrame:
        self._require_fit()
        nums = self.red_numbers()
        p = self.rules.red_marginal_probability()
        return make_prediction(nums, score=np.zeros(len(nums)), probability=p)

    def predict_blue(self, as_of_issue: str) -> pd.DataFrame:
        self._require_fit()
        nums = self.blue_numbers()
        p = self.rules.blue_marginal_probability()
        return make_prediction(nums, score=np.zeros(len(nums)), probability=p)
