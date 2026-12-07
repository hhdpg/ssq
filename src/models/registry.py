"""模型注册表：名称 -> 构造函数，供预测/回测按名实例化。"""

from __future__ import annotations

from src.models.base import BaseModel
from src.models.bayesian_model import BayesianModel
from src.models.frequency_model import FrequencyModel
from src.models.multi_window_model import MultiWindowModel
from src.models.random_model import RandomModel
from src.models.xgboost_model import XGBoostModel

REGISTRY: dict[str, type[BaseModel]] = {
    "random": RandomModel,
    "frequency": FrequencyModel,
    "multi_window": MultiWindowModel,
    "bayesian": BayesianModel,
    "xgboost": XGBoostModel,
}


def build_model(name: str, **kwargs) -> BaseModel:
    if name not in REGISTRY:
        raise ValueError(f"unknown model: {name!r}; available={list(REGISTRY)}")
    return REGISTRY[name](**kwargs)
