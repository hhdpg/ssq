"""阶段3 基线回测入口：四个基线 vs 理论随机基准，逐期配对对比。

用法：
    python -m scripts.run_baseline_compare
    python -m scripts.run_baseline_compare --start 2023001 --min-train 500
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from src.backtest import benchmark as B
from src.backtest.evaluator import compare_to_random, evaluate_model
from src.config import get_settings, ensure_parent
from src.models import registry
from src.utils.logging import get_logger

logger = get_logger(__name__)

MODELS = ["random", "frequency", "multi_window", "bayesian"]
METRICS = [
    ("red_brier", "lower"),
    ("red_logloss", "lower"),
    ("blue_brier", "lower"),
    ("blue_logloss", "lower"),
    ("red_top6_hits", "higher"),
    ("red_top10_hits", "higher"),
    ("blue_top1_hit", "higher"),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段3 基线模型对比")
    parser.add_argument("--start", default=None, help="评估起始期号")
    parser.add_argument("--min-train", type=int, default=500)
    parser.add_argument("--out", default="artifacts/reports/baseline_compare.json")
    args = parser.parse_args(argv)

    df = pd.read_parquet(get_settings().path("draws_parquet"))
    results = {}
    for name in MODELS:
        results[name] = evaluate_model(
            registry.build_model(name), df, start_issue=args.start,
            min_train_draws=args.min_train,
        )

    rnd = results["random"]
    summary = {
        "periods": {k: len(v) for k, v in results.items()},
        "test_window": {
            "start": rnd["issue"].min() if len(rnd) else None,
            "end": rnd["issue"].max() if len(rnd) else None,
        },
        "theoretical_baseline": {
            "red_brier": B.theoretical_red_brier(),
            "red_logloss": B.theoretical_red_logloss(),
            "blue_brier": B.theoretical_blue_brier(),
            "blue_logloss": B.theoretical_blue_logloss(),
            "red_top6_expect": B.expected_red_topk_hits(6),
            "red_top10_expect": B.expected_red_topk_hits(10),
            "blue_top1_expect": B.expected_blue_topk_rate(1),
        },
        "comparisons": {},
    }

    for name in MODELS:
        if name == "random":
            continue
        summary["comparisons"][name] = {}
        for metric, _ in METRICS:
            summary["comparisons"][name][metric] = compare_to_random(
                results[name], rnd, metric
            )

    out = ensure_parent(get_settings().root / args.out)
    with out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    logger.info("baseline comparison written to %s", out)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
