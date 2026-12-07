"""初始化历史数据：全量拉取 → 校验 → 入库 → 质量报告。

用法：
    python -m scripts.init_data                 # 官方 + 备用补早年（hybrid）
    python -m scripts.init_data --source official_cwl
    python -m scripts.init_data --source backup
    python -m scripts.init_data --dry-run       # 只拉取校验，不入库
    python -m scripts.init_data --year-from 2003 --year-to 2026
"""

from __future__ import annotations

import argparse
import sys

from src.data.collector import collect
from src.data.sources.github_yearly_source import GithubYearlySource
from src.data.sources.hybrid_source import HybridSource
from src.data.sources.lotterycn_source import OfficialCwlSource
from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_source(name: str):
    if name == "official_cwl":
        return OfficialCwlSource()
    if name == "backup":
        return GithubYearlySource()
    if name == "hybrid":
        return HybridSource(OfficialCwlSource(), GithubYearlySource())
    raise ValueError(f"unknown source: {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="初始化双色球历史数据")
    parser.add_argument(
        "--source", default="hybrid", choices=["hybrid", "official_cwl", "backup"]
    )
    parser.add_argument("--dry-run", action="store_true", help="只拉取与校验，不入库")
    parser.add_argument("--year-from", type=int, default=None)
    parser.add_argument("--year-to", type=int, default=None)
    args = parser.parse_args(argv)

    source = build_source(args.source)
    start_date = f"{args.year_from}-01-01" if args.year_from else None
    end_date = f"{args.year_to}-12-31" if args.year_to else None

    report = collect(source, dry_run=args.dry_run, start_date=start_date, end_date=end_date)
    print(report.to_dict())

    if report.status == "ERROR":
        logger.error("collect failed, no data written")
        return 1
    if report.status == "EMPTY":
        logger.warning("source returned empty; existing data preserved")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
