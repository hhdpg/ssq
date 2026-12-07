"""预测服务（文档 §11.2）。

generate_prediction：
1. 校验 data_cutoff_issue < target_issue。
2. 只加载截止期之前的开奖数据。
3. 拟合模型、生成候选。
4. **先持久化**预测批次与候选，成功后才返回 run_id。

快照不可覆盖：同一目标期再次生成会新建 run（§4 约束）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from src.config import get_settings
from src.data.timeline import history_before
from src.models import registry
from src.models.base import BaseModel
from src.persistence import parquet_store, sqlite
from src.prediction.combination_generator import GenerationResult, generate_candidates
from src.rules import LotteryRules, DEFAULT_RULES
from src.utils.logging import get_logger

logger = get_logger(__name__)

CODE_VERSION = "ssq-lab-1.0"


@dataclass
class PredictionRun:
    run_id: int
    target_issue: str
    data_cutoff_issue: str
    model_name: str
    candidates: GenerationResult
    red_scores: pd.DataFrame
    blue_scores: pd.DataFrame


def _current_data_version() -> str | None:
    try:
        with sqlite.connect() as conn:
            row = conn.execute(
                "SELECT max_issue, valid_count FROM data_versions ORDER BY version_id DESC LIMIT 1"
            ).fetchone()
        return f"{row[0]}:{row[1]}" if row else None
    except Exception:  # noqa: BLE001
        return None


def generate_prediction(
    target_issue: str,
    data_cutoff_issue: str,
    model_name: str,
    candidate_count: int = 5,
    seed: int = 20261207,
    *,
    uniform: bool = False,
    rules: LotteryRules = DEFAULT_RULES,
    draws: pd.DataFrame | None = None,
) -> PredictionRun:
    """生成并持久化一个预测批次。"""
    if data_cutoff_issue >= target_issue:
        raise ValueError(
            f"data_cutoff_issue ({data_cutoff_issue}) 必须早于 target_issue ({target_issue})"
        )
    if not 1 <= candidate_count <= 10:
        raise ValueError("candidate_count 须在 1..10")

    if draws is None:
        draws = parquet_store.load_draws(get_settings().path("draws_parquet"))
    hist = history_before(draws, target_issue)
    # 再按截止期裁剪，确保只用截止期之前数据
    hist = hist[hist["issue"] <= data_cutoff_issue]
    if hist.empty:
        raise ValueError("截止期内无可用历史数据")

    model: BaseModel = (
        registry.build_model(model_name, min_train_draws=500)
        if model_name == "xgboost"
        else registry.build_model(model_name)
    )
    model.fit(hist)
    pred_r = model.predict_red(target_issue)
    pred_b = model.predict_blue(target_issue)

    gen = generate_candidates(
        pred_r, pred_b, candidate_count=candidate_count, seed=seed,
        uniform=uniform, rules=rules,
    )
    if not gen.candidates:
        raise RuntimeError("未能生成任何候选组合")

    config = {
        "candidate_count": candidate_count,
        "uniform": uniform,
        "strategy": gen.strategy,
        "max_overlap": gen.max_overlap,
        "windows": getattr(model, "windows", None),
        "params": getattr(model, "params", None),
        "code_version": CODE_VERSION,
    }

    # 先持久化
    run_id = sqlite.create_prediction_run(
        target_issue=target_issue,
        data_cutoff_issue=data_cutoff_issue,
        model_name=model_name,
        model_version=f"{model_name}-{CODE_VERSION}",
        data_version=_current_data_version(),
        config_json=json.dumps(config, ensure_ascii=False, default=str),
        seed=seed,
    )
    sqlite.add_prediction_candidates(
        run_id,
        [
            {
                "candidate_no": i,
                "red_numbers": list(c.reds),
                "blue_number": c.blue,
                "score": None if pd.isna(c.score) else float(c.score),
                "strategy": gen.strategy,
            }
            for i, c in enumerate(gen.candidates, 1)
        ],
    )
    sqlite.record_task("generate_prediction", "OK", f"run={run_id} issue={target_issue}")

    return PredictionRun(
        run_id=run_id,
        target_issue=target_issue,
        data_cutoff_issue=data_cutoff_issue,
        model_name=model_name,
        candidates=gen,
        red_scores=pred_r,
        blue_scores=pred_b,
    )
