"""蒙特卡洛模拟（文档 §6.6）。

用途：交叉校验精确枚举、展示抽样波动、支持大规模扩展实验。
- 每次严格执行红球无放回抽样（6 个）+ 蓝球独立抽样（1 个）。
- 固定随机种子可复现。
- 不用于证明"某号码更可能出现"。

向量化实现：单次生成 (sims, 6) 个随机键做 argpartition 取最小 6 个，
等价于无放回抽样（随机排列取前 6），性能远优于逐次 choice。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import get_settings
from src.rules import LotteryRules, DEFAULT_RULES
from src.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_SIMS = 1_000_000


@dataclass
class SimulationResult:
    red_freq: np.ndarray          # 每个红球的出现次数（长度=红球池）
    blue_freq: np.ndarray         # 每个蓝球的命中次数（长度=蓝球池）
    sims: int
    seed: int
    rules: LotteryRules

    def red_rate(self) -> np.ndarray:
        return self.red_freq / self.sims

    def blue_rate(self) -> np.ndarray:
        return self.blue_freq / self.sims


def simulate(
    sims: int = DEFAULT_SIMS,
    seed: int | None = None,
    rules: LotteryRules = DEFAULT_RULES,
    *,
    batch_size: int = 250_000,
) -> SimulationResult:
    """执行蒙特卡洛，返回每个号码的边际出现/命中频次。

    sims: 模拟期数（默认 100 万）。
    seed: 随机种子；None 时取 settings.random_seed，保证可复现。
    """
    if sims <= 0:
        raise ValueError(f"sims must be positive, got {sims}")
    if seed is None:
        seed = int(get_settings().block("app").get("random_seed", 20261207))
    rng = np.random.default_rng(seed)

    red_pool = rules.red_max - rules.red_min + 1
    blue_pool = rules.blue_max - rules.blue_min + 1
    red_freq = np.zeros(red_pool, dtype=np.int64)
    blue_freq = np.zeros(blue_pool, dtype=np.int64)

    remaining = sims
    while remaining > 0:
        m = min(batch_size, remaining)
        # 红球：每期对 33 个候选生成随机键，取最小的 6 个（等价无放回抽样）
        keys = rng.random((m, red_pool))
        idx = np.argpartition(keys, rules.red_count - 1, axis=1)[:, : rules.red_count]
        flat = idx.ravel()
        red_freq += np.bincount(flat, minlength=red_pool)
        # 蓝球：独立均匀抽样
        blues = rng.integers(0, blue_pool, size=m)
        blue_freq += np.bincount(blues, minlength=blue_pool)
        remaining -= m

    logger.info("simulate done: sims=%d seed=%d", sims, seed)
    return SimulationResult(
        red_freq=red_freq, blue_freq=blue_freq, sims=sims, seed=seed, rules=rules
    )


def fixed_bet_hit_distribution(
    sims: int = 200_000,
    seed: int | None = None,
    bet_reds: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    bet_blue: int = 1,
    rules: LotteryRules = DEFAULT_RULES,
    batch_size: int = 100_000,
) -> tuple[np.ndarray, float]:
    """对固定一注，模拟其红球命中数分布与蓝球命中率（用于校验超几何基准）。"""
    if seed is None:
        seed = int(get_settings().block("app").get("random_seed", 20261207))
    if sims <= 0:
        raise ValueError(f"sims must be positive, got {sims}")
    rng = np.random.default_rng(seed)
    red_pool = rules.red_max - rules.red_min + 1
    blue_pool = rules.blue_max - rules.blue_min + 1
    bet = np.array([r - rules.red_min for r in bet_reds])

    hits = np.zeros(rules.red_count + 1, dtype=np.int64)
    blue_hits = 0
    remaining = sims
    while remaining > 0:
        m = min(batch_size, remaining)
        keys = rng.random((m, red_pool))
        idx = np.argpartition(keys, rules.red_count - 1, axis=1)[:, : rules.red_count]
        # 每期命中 = 与固定注的交集大小
        match = np.isin(idx, bet).sum(axis=1)
        hits += np.bincount(match, minlength=rules.red_count + 1)
        blues = rng.integers(0, blue_pool, size=m)
        blue_hits += int((blues == (bet_blue - rules.blue_min)).sum())
        remaining -= m
    return hits / sims, blue_hits / sims


def marginal_frequency_table(result: SimulationResult) -> pd.DataFrame:
    """把模拟结果整理为号码边际频率表（红+蓝两张合并需分别使用）。"""
    return pd.DataFrame(
        {
            "red_number": np.arange(result.rules.red_min, result.rules.red_max + 1),
            "red_count": result.red_freq,
            "red_rate": result.red_rate(),
            "red_theory": result.rules.red_marginal_probability(),
        }
    )
