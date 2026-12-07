"""候选组合生成器（文档 §7.7）。

流程：
1. 取得红球 33 号评分、蓝球 16 号评分。
2. 依据评分生成无放回候选（概率加权或均匀）。
3. 生成合法 6 红 + 1 蓝组合。
4. 排序、去重。
5. 可选控制候选间重合度，提升展示多样性。
6. 记录种子、候选池、分数、约束。

关键原则：
- 默认**不做**奇偶/和值硬过滤。
- 若模型未通过样本外验证，必须回退到均匀随机并明确标记（is_uniform_fallback）。
- 组合评分只是模型分数，不代表中奖概率。
- 固定种子可复现。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.rules import LotteryRules, DEFAULT_RULES
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Candidate:
    reds: tuple[int, ...]
    blue: int
    score: float                # 组合评分（模型分数之和/均值，仅用于排序）


@dataclass
class GenerationResult:
    candidates: list[Candidate]
    seed: int
    red_scores: dict[int, float]
    blue_scores: dict[int, float]
    is_uniform_fallback: bool
    strategy: str
    max_overlap: int | None
    rules: LotteryRules = DEFAULT_RULES


def _weighted_sample_without_replacement(
    numbers: list[int], weights: np.ndarray, k: int, rng: np.random.Generator
) -> list[int]:
    """按权重无放回不放回抽取 k 个号码（Efraimidis-Spirakis）。"""
    w = np.clip(np.asarray(weights, float), 1e-12, None)
    keys = rng.random(len(w)) ** (1.0 / w)
    idx = np.argsort(-keys)[:k]
    return [numbers[i] for i in idx]


def _uniform_sample(numbers: list[int], k: int, rng: np.random.Generator) -> list[int]:
    idx = rng.choice(len(numbers), size=k, replace=False)
    return [numbers[i] for i in idx]


def generate_candidates(
    red_scores: pd.DataFrame,
    blue_scores: pd.DataFrame,
    candidate_count: int = 5,
    seed: int | None = None,
    rules: LotteryRules = DEFAULT_RULES,
    *,
    uniform: bool = False,
    max_overlap: int | None = None,
    max_attempts: int = 500,
) -> GenerationResult:
    """从模型评分生成候选组合。

    red_scores/blue_scores：含 number, score（可为空则视为均匀）。
    uniform=True 或评分为空时使用均匀随机（回退），并标记 fallback。
    max_overlap：候选红球之间允许的最大重合数；None 不限制。
    """
    if seed is None:
        seed = 20261207
    rng = np.random.default_rng(seed)

    red_nums = list(rules.red_range)
    blue_nums = list(rules.blue_range)

    red_map = {int(n): float(s) for n, s in zip(red_scores["number"], red_scores["score"])}
    blue_map = {int(n): float(s) for n, s in zip(blue_scores["number"], blue_scores["score"])}

    has_scores = (
        not red_scores.empty
        and not np.all(np.isnan(red_scores["score"].to_numpy(dtype=float)))
    )
    fallback = uniform or not has_scores
    if fallback:
        red_w = np.ones(len(red_nums))
        blue_w = np.ones(len(blue_nums))
        strategy = "uniform"
    else:
        # 负分平移后再作为权重（仅用于抽样，不代表概率）
        rv = np.array([red_map.get(n, 0.0) for n in red_nums], float)
        bv = np.array([blue_map.get(n, 0.0) for n in blue_nums], float)
        rv = rv - rv.min()
        bv = bv - bv.min()
        red_w = rv if rv.sum() > 0 else np.ones(len(rv))
        blue_w = bv if bv.sum() > 0 else np.ones(len(bv))
        strategy = "score_weighted"

    candidates: list[Candidate] = []
    seen: set[tuple[tuple[int, ...], int]] = set()
    attempts = 0
    while len(candidates) < candidate_count and attempts < max_attempts:
        attempts += 1
        if fallback:
            reds = _uniform_sample(red_nums, rules.red_count, rng)
            blue = _uniform_sample(blue_nums, 1, rng)[0]
        else:
            reds = _weighted_sample_without_replacement(red_nums, red_w, rules.red_count, rng)
            blue = _weighted_sample_without_replacement(blue_nums, blue_w, 1, rng)[0]
        reds_t = tuple(sorted(reds))
        key = (reds_t, blue)
        if key in seen:
            continue
        if max_overlap is not None and candidates:
            if any(len(set(reds_t) & set(c.reds)) > max_overlap for c in candidates):
                continue
        seen.add(key)
        # 组合评分：红球分数均值 + 蓝球分数（仅模型分数，非概率）
        if fallback:
            comp_score = float("nan")
        else:
            comp_score = float(np.mean([red_map.get(n, 0.0) for n in reds_t]) + blue_map.get(blue, 0.0))
        candidates.append(Candidate(reds=reds_t, blue=int(blue), score=comp_score))

    if not fallback and candidates:
        candidates.sort(key=lambda c: c.score, reverse=True)

    if len(candidates) < candidate_count:
        logger.warning(
            "only %d/%d candidates generated after %d attempts "
            "(constraint too tight or pool exhausted)",
            len(candidates), candidate_count, attempts,
        )

    return GenerationResult(
        candidates=candidates,
        seed=seed,
        red_scores=red_map,
        blue_scores=blue_map,
        is_uniform_fallback=fallback,
        strategy=strategy,
        max_overlap=max_overlap,
        rules=rules,
    )
