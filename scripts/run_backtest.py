"""阶段4 严格 walk-forward 回测入口 + 配对/多重检验。

用法：
    python -m scripts.run_backtest --start 2023001 --min-train 500 --retrain 20
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from src.backtest import benchmark as B
from src.backtest.significance import apply_multiple_correction, evaluate_vs_baseline
from src.backtest.walk_forward import WalkForwardConfig, run_walk_forward
from src.config import get_settings, ensure_parent
from src.models import registry
from src.utils.logging import get_logger

logger = get_logger(__name__)

MODELS = ["random", "frequency", "multi_window", "bayesian", "xgboost"]
METRICS = [
    "red_brier", "red_logloss", "blue_brier", "blue_logloss",
    "red_top6_hits", "red_top10_hits", "blue_top1_hit",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段4 walk-forward 回测")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--min-train", type=int, default=500)
    parser.add_argument("--retrain", type=int, default=20,
                        help="XGB 每 N 期重训；其余模型每期很轻，也用此参数")
    parser.add_argument("--out", default="artifacts/reports/walk_forward.json")
    args = parser.parse_args(argv)

    df = pd.read_parquet(get_settings().path("draws_parquet"))
    cfg = WalkForwardConfig(
        start_issue=args.start, end_issue=args.end,
        min_train_draws=args.min_train, retrain_interval=args.retrain,
    )

    results: dict[str, pd.DataFrame] = {}
    for name in MODELS:
        model = registry.build_model(name, min_train_draws=args.min_train) \
            if name == "xgboost" else registry.build_model(name)
        results[name] = run_walk_forward(model, df, cfg)
        logger.info("%s done: %d periods", name, len(results[name]))

    table = evaluate_vs_baseline(results, "random", METRICS, n_boot=2000)
    table = apply_multiple_correction(table)

    payload = {
        "config": cfg.__dict__,
        "periods": {k: len(v) for k, v in results.items()},
        "theoretical_baseline": {
            "red_brier": B.theoretical_red_brier(),
            "red_logloss": B.theoretical_red_logloss(),
            "blue_brier": B.theoretical_blue_brier(),
            "blue_logloss": B.theoretical_blue_logloss(),
            "red_top6_expect": B.expected_red_topk_hits(6),
            "red_top10_expect": B.expected_red_topk_hits(10),
            "blue_top1_expect": B.expected_blue_topk_rate(1),
        },
        "comparisons": table.to_dict("records"),
    }
    out = ensure_parent(get_settings().root / args.out)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=float)
    logger.info("walk-forward report -> %s", out)

    _print_table(table)
    return 0


def _print_table(table: pd.DataFrame) -> None:
    print("\n=== vs 随机基准（区块 Bootstrap 95% CI + BH 校正）===")
    print("判据：ci_excludes_zero=单个比较 CI 排除 0；significant_adjusted=BH 校正后仍显著\n")
    cols = ["model", "metric", "n_periods", "mean_diff", "ci_low", "ci_high",
            "ci_excludes_zero", "direction", "p_adjusted", "significant_adjusted"]
    cols = [c for c in cols if c in table.columns]
    with pd.option_context("display.max_rows", 200, "display.width", 220):
        print(table[cols].to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    sys.exit(main())
