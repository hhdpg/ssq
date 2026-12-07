"""生成下一期候选并持久化（文档 §11.2 / §14.7）。

用法：
    python -m scripts.generate_prediction --model bayesian --count 5
    python -m scripts.generate_prediction --target 2026141 --cutoff 2026140
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from src.config import get_settings
from src.prediction.service import generate_prediction
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _next_issue(latest: str) -> str:
    if latest.isdigit() and len(latest) == 7:
        return f"{latest[:4]}{int(latest[4:]) + 1:03d}"
    return latest + "-next"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成并保存下一期候选")
    parser.add_argument("--model", default="bayesian", choices=["random", "frequency",
                        "multi_window", "bayesian", "xgboost"])
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--target", default=None, help="目标期号，默认自动下一期")
    parser.add_argument("--cutoff", default=None, help="数据截止期号，默认最新期")
    parser.add_argument("--uniform", action="store_true", help="强制均匀随机（无优势时）")
    args = parser.parse_args(argv)

    df = pd.read_parquet(get_settings().path("draws_parquet"))
    if df.empty:
        logger.error("无开奖数据，请先初始化")
        return 1
    latest = str(df["issue"].max())
    cutoff = args.cutoff or latest
    target = args.target or _next_issue(latest)
    seed = args.seed if args.seed is not None else int(
        get_settings().block("app").get("random_seed", 20261207)
    )

    run = generate_prediction(
        target_issue=target, data_cutoff_issue=cutoff, model_name=args.model,
        candidate_count=args.count, seed=seed, uniform=args.uniform, draws=df,
    )
    print(f"预测批次已保存 run_id={run.run_id} 目标期={target} 截止={cutoff}")
    for i, c in enumerate(run.candidates.candidates, 1):
        print(f"  {i}. 红 {' '.join(f'{n:02d}' for n in c.reds)} | 蓝 {c.blue:02d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
