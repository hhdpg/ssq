"""模型统一接口（文档 §11.1）。

核心约定：
- `fit(history)` 只接收严格早于目标期的历史。
- `predict_red/predict_blue` 返回 DataFrame[number, score, probability]。
- **score 与 probability 严格区分**：未经校准验证的模型分数必须 probability=None，
  不得命名为概率（§11.1）。基线模型中：
    - random：score=常数（排名无意义），probability=理论概率（6/33、1/16），可信。
    - frequency/multi_window：score 为频率统计量，probability=None。
    - bayesian：score=后验均值；该值可作为平滑后的边际概率估计 → probability=同值
      （Beta-Binomial 先验均值=理论概率，属有依据的边际概率，但仍非联合概率）。
- 任何模型都不得声称"提高中奖概率"；输出仅是排序/评分或边际概率。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from src.rules import LotteryRules, DEFAULT_RULES


@runtime_checkable
class NumberPredictionModel(Protocol):
    name: str

    def fit(self, history: pd.DataFrame) -> None:
        ...

    def predict_red(self, as_of_issue: str) -> pd.DataFrame:
        # columns: number, score, probability
        ...

    def predict_blue(self, as_of_issue: str) -> pd.DataFrame:
        ...


def make_prediction(
    numbers: list[int],
    score: np.ndarray | float | None,
    probability: np.ndarray | float | None = None,
) -> pd.DataFrame:
    """构造统一预测表 [number, score, probability]。

    probability=None 表示该模型不提供可信概率（可能是分数），统一填 NA，
    以区别于"有概率但值为 0"。score 同理。
    """
    n = len(numbers)
    df = pd.DataFrame({"number": list(numbers)})
    if probability is None:
        df["probability"] = np.nan
    else:
        df["probability"] = np.broadcast_to(
            np.asarray(probability, dtype=float), (n,)
        )
    if score is None:
        df["score"] = np.nan
    else:
        df["score"] = np.broadcast_to(np.asarray(score, dtype=float), (n,))
    return df[["number", "score", "probability"]]


class BaseModel:
    """基线模型的公共骨架：保存历史、规则与号码池。"""

    name = "base"

    def __init__(self, rules: LotteryRules = DEFAULT_RULES):
        self.rules = rules
        self.history: pd.DataFrame | None = None

    # ---- 号码池 ----
    def red_numbers(self) -> list[int]:
        return list(self.rules.red_range)

    def blue_numbers(self) -> list[int]:
        return list(self.rules.blue_range)

    # ---- fit ----
    def fit(self, history: pd.DataFrame) -> None:
        self.history = history.sort_values("issue").reset_index(drop=True)

    def set_history_view(self, history: pd.DataFrame) -> None:
        """仅更新历史视图，不重训模型权重。

        用于 retrain_interval>1 的 walk-forward：非重训期仍需用最新历史
        生成特征（§8.2），但模型参数保持上次训练结果。
        """
        self.history = history.sort_values("issue").reset_index(drop=True)

    def _require_fit(self) -> pd.DataFrame:
        if self.history is None:
            raise RuntimeError(f"{self.name} must call fit() before predict")
        return self.history

    # ---- 子类实现 ----
    def predict_red(self, as_of_issue: str) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    def predict_blue(self, as_of_issue: str) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    # ---- 通用工具 ----
    @staticmethod
    def _red_matrix(history: pd.DataFrame) -> np.ndarray:
        return history[[f"red_{i}" for i in range(1, 7)]].to_numpy()

    @staticmethod
    def _blue_vector(history: pd.DataFrame) -> np.ndarray:
        return history["blue"].to_numpy()


def counts_from_red_matrix(mat: np.ndarray, pool_size: int, offset: int = 0) -> np.ndarray:
    """统计每个号码在矩阵中的出现次数，返回长度 pool_size 的数组。"""
    flat = mat.ravel().astype(int) - offset
    return np.bincount(flat, minlength=pool_size)


def counts_from_blue_vector(vec: np.ndarray, pool_size: int, offset: int = 0) -> np.ndarray:
    flat = vec.astype(int) - offset
    return np.bincount(flat, minlength=pool_size)
