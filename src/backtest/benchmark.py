"""理论随机基准（文档 §8.3、§8.4）。

用于和模型做**同一测试期**的对比。分两类：
- 概率类（Brier/LogLoss）：均匀预测 p=6/33（红）、1/16（蓝），即理论正确预测。
- 排序类（Top-K）：任意选 k 个号的期望命中 = k * 6/33（红）；蓝球 Top-1 = 1/16。

注意：不能用"分数恒为常数的模型"来代表 Top-K 随机基准——那样稳定排序会
退化为总是选 1..k，产生虚假的确定性基准。Top-K 必须是**期望值**比较。
"""

from __future__ import annotations

import numpy as np

from src.rules import LotteryRules, DEFAULT_RULES


def theoretical_red_brier(rules: LotteryRules = DEFAULT_RULES) -> float:
    """均匀预测 p=6/33 在全部 33 个号上的 Brier 期望。

    = p*(1-p)^2 + (1-p)*p^2 ... 对每个号：命中时 (p-1)^2，未中时 p^2。
    每期 6 个命中、27 个未中：
    """
    M = rules.red_max - rules.red_min + 1
    p = rules.red_count / M
    k = rules.red_count
    return (k * (p - 1) ** 2 + (M - k) * p ** 2) / M


def theoretical_red_logloss(rules: LotteryRules = DEFAULT_RULES) -> float:
    M = rules.red_max - rules.red_min + 1
    p = rules.red_count / M
    k = rules.red_count
    return -(k * np.log(p) + (M - k) * np.log(1 - p)) / M


def expected_red_topk_hits(k: int, rules: LotteryRules = DEFAULT_RULES) -> float:
    """任意选 k 个红球的期望命中数 = k * 6/33。"""
    return k * rules.red_marginal_probability()


def theoretical_blue_brier(rules: LotteryRules = DEFAULT_RULES) -> float:
    M = rules.blue_max - rules.blue_min + 1
    p = rules.blue_count / M
    k = rules.blue_count
    return (k * (p - 1) ** 2 + (M - k) * p ** 2) / M


def theoretical_blue_logloss(rules: LotteryRules = DEFAULT_RULES) -> float:
    M = rules.blue_max - rules.blue_min + 1
    p = rules.blue_count / M
    k = rules.blue_count
    return -(k * np.log(p) + (M - k) * np.log(1 - p)) / M


def expected_blue_topk_rate(k: int, rules: LotteryRules = DEFAULT_RULES) -> float:
    """任意选 k 个蓝球，命中真实蓝球的期望概率 = k*1/16。"""
    return k * rules.blue_marginal_probability()
