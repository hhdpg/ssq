"""规则常量与理论概率（与配置解耦，供测试与统计模块共享）。"""

from __future__ import annotations

from math import comb
from dataclasses import dataclass


@dataclass(frozen=True)
class LotteryRules:
    red_min: int = 1
    red_max: int = 33
    red_count: int = 6
    blue_min: int = 1
    blue_max: int = 16
    blue_count: int = 1
    single_bet_price: int = 2

    @property
    def red_range(self) -> range:
        return range(self.red_min, self.red_max + 1)

    @property
    def blue_range(self) -> range:
        return range(self.blue_min, self.blue_max + 1)

    @property
    def red_total_combinations(self) -> int:
        return comb(self.red_max - self.red_min + 1, self.red_count)

    @property
    def total_combinations(self) -> int:
        return self.red_total_combinations * (self.blue_max - self.blue_min + 1)

    def red_marginal_probability(self) -> float:
        pool = self.red_max - self.red_min + 1
        return self.red_count / pool

    def blue_marginal_probability(self) -> float:
        pool = self.blue_max - self.blue_min + 1
        return self.blue_count / pool


DEFAULT_RULES = LotteryRules()
