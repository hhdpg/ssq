"""全组合精确分布（文档 §2.5 / §6.5）。

枚举全部 C(33,6)=1,107,568 种红球组合，精确统计结构特征的完整分布，
并缓存为 parquet。规则或分区配置变化时缓存失效重算。

与蒙特卡洛的区别：这里是**精确**计数，不是抽样近似；蒙特卡洛只用于交叉校验。

向量化实现：用 numpy 一次性生成组合数组，避免 110 万次 Python 循环。
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import get_feature_config, get_settings, ensure_parent
from src.rules import LotteryRules, DEFAULT_RULES
from src.statistics.structure import DEFAULT_SIZE_SPLIT, DEFAULT_THREE_ZONE
from src.utils.logging import get_logger

logger = get_logger(__name__)

_CACHE_VERSION = 1


def _structure_cfg(config: dict[str, Any] | None) -> dict[str, Any]:
    if config is not None:
        return config
    return get_feature_config().get("structure", {})


def _all_red_combinations(rules: LotteryRules) -> np.ndarray:
    """生成全部红球组合，形状 (C(n,6), 6)，升序。"""
    pool = range(rules.red_min, rules.red_max + 1)
    n = rules.red_total_combinations
    out = np.empty((n, rules.red_count), dtype=np.int16)
    for i, combo in enumerate(combinations(pool, rules.red_count)):
        out[i] = combo
    return out


def _structure_vectors(combos: np.ndarray, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """对组合矩阵一次性向量化计算各结构特征。"""
    split = cfg.get("size_split", DEFAULT_SIZE_SPLIT)
    zones = cfg.get("three_zone", DEFAULT_THREE_ZONE)

    total = combos.sum(axis=1)
    span = combos.max(axis=1) - combos.min(axis=1)
    odd = (combos % 2 == 1).sum(axis=1)
    big = (combos > split).sum(axis=1)

    zone_counts = []
    for lo, hi in zones:
        zone_counts.append(((combos >= lo) & (combos <= hi)).sum(axis=1))

    # 连号对：相邻两球差为 1 的个数
    diffs = np.diff(combos, axis=1)
    consecutive = (diffs == 1).sum(axis=1)

    # 同尾对：%10 相同的一对数 = sum C(k_tail,2)
    tails = combos % 10
    same_tail = np.zeros(combos.shape[0], dtype=np.int16)
    for t in range(10):
        k = (tails == t).sum(axis=1)
        same_tail += (k * (k - 1) // 2).astype(np.int16)

    return {
        "sum": total,
        "span": span,
        "odd_count": odd,
        "big_count": big,
        "zone1": zone_counts[0],
        "zone2": zone_counts[1] if len(zone_counts) > 1 else np.zeros(len(combos), dtype=np.int16),
        "zone3": zone_counts[2] if len(zone_counts) > 2 else np.zeros(len(combos), dtype=np.int16),
        "consecutive_pairs": consecutive,
        "same_tail_pairs": same_tail,
    }


def _value_distribution(values: np.ndarray, name: str) -> pd.DataFrame:
    """对某特征的取值做计数并算概率。"""
    uniq, counts = np.unique(values, return_counts=True)
    total = values.size
    return pd.DataFrame(
        {
            "metric": name,
            "value": uniq,
            "count": counts,
            "probability": counts / total,
        }
    )


def compute_exact_distributions(
    rules: LotteryRules = DEFAULT_RULES,
    config: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """返回 {metric_name: DataFrame[metric,value,count,probability]}。"""
    cfg = _structure_cfg(config)
    combos = _all_red_combinations(rules)
    vecs = _structure_vectors(combos, cfg)
    return {name: _value_distribution(vals, name) for name, vals in vecs.items()}


def _cache_signature(rules: LotteryRules, cfg: dict[str, Any]) -> str:
    import json

    payload = {
        "v": _CACHE_VERSION,
        "rules": rules.__dict__,
        "size_split": cfg.get("size_split", DEFAULT_SIZE_SPLIT),
        "three_zone": cfg.get("three_zone", DEFAULT_THREE_ZONE),
    }
    return json.dumps(payload, sort_keys=True, default=str)


def _cache_dir() -> Path:
    return get_settings().path("processed_dir") / "exact_distributions"


def exact_distributions(
    rules: LotteryRules = DEFAULT_RULES,
    config: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """带缓存的精确分布。缓存签名不匹配则重算。

    缓存位置: data/processed/exact_distributions/<sig>/<metric>.parquet
    """
    cfg = _structure_cfg(config)
    sig = _cache_signature(rules, cfg)
    import hashlib

    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
    base = _cache_dir() / digest

    if not force and base.exists():
        tables = {}
        ok = True
        for f in sorted(base.glob("*.parquet")):
            try:
                tables[f.stem] = pd.read_parquet(f)
            except Exception:  # noqa: BLE001
                ok = False
                break
        if ok and tables:
            logger.info("loaded exact distributions from cache: %s", base)
            return tables

    logger.info("computing exact distributions over %d combos...", rules.red_total_combinations)
    tables = compute_exact_distributions(rules, cfg)

    base.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(base / f"{name}.parquet", index=False)
    (ensure_parent(base / "signature.json")).write_text(sig, encoding="utf-8")
    logger.info("cached exact distributions to %s", base)
    return tables
