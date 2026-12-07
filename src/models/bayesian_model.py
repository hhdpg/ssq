"""M3：Beta-Binomial 平滑模型（文档 §7.4）。

红球先验 Beta(6,27)，蓝球先验 Beta(1,15)；先验均值等于理论概率。
观察 N 期、某号出现 k 次，后验均值：
    红: E(p|D) = (6 + k) / (33 + N)
    蓝: E(p|D) = (1 + k) / (16 + N)

这是逐号码的边际估计（有先验依据），可作为"平滑后的边际概率"，
因此 probability = 后验均值；但它不是完整联合分布，不能当组合概率。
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


class BayesianModel(BaseModel):
    name = "bayesian"

    def _counts(self, history: pd.DataFrame, number_type: str) -> tuple[np.ndarray, int]:
        n = len(history)
        if number_type == "red":
            pool = self.rules.red_max - self.rules.red_min + 1
            counts = counts_from_red_matrix(
                self._red_matrix(history), pool, offset=self.rules.red_min
            )
        else:
            pool = self.rules.blue_max - self.rules.blue_min + 1
            counts = counts_from_blue_vector(
                self._blue_vector(history), pool, offset=self.rules.blue_min
            )
        return counts, n

    def _posterior(self, history: pd.DataFrame, number_type: str) -> np.ndarray:
        counts, n = self._counts(history, number_type)
        if number_type == "red":
            a, b = self.rules.red_count, (
                (self.rules.red_max - self.rules.red_min + 1) - self.rules.red_count
            )  # Beta(6,27)
        else:
            a, b = self.rules.blue_count, (
                (self.rules.blue_max - self.rules.blue_min + 1) - self.rules.blue_count
            )  # Beta(1,15)
        return (a + counts) / (a + b + n)

    def predict_red(self, as_of_issue: str) -> pd.DataFrame:
        hist = self._require_fit()
        post = self._posterior(hist, "red")
        return make_prediction(self.red_numbers(), score=post, probability=post)

    def predict_blue(self, as_of_issue: str) -> pd.DataFrame:
        hist = self._require_fit()
        post = self._posterior(hist, "blue")
        return make_prediction(self.blue_numbers(), score=post, probability=post)
