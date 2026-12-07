"""增量更新：拉取最新数据 → 与本地合并（幂等）→ 质量报告。

用法：
    python -m scripts.update_data            # hybrid：官方为主 + 跨源核对
    python -m scripts.update_data --fast     # 仅官方源，跳过跨源核对（更快）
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="增量更新双色球开奖数据")
    parser.add_argument(
        "--fast", action="store_true", help="仅用官方源，不做跨源核对"
    )
    args = parser.parse_args(argv)

    if args.fast:
        source = OfficialCwlSource()
    else:
        source = HybridSource(OfficialCwlSource(), GithubYearlySource())

    report = collect(source)

    if report.status == "ERROR":
        logger.error("update failed; existing data preserved")
        return 1
    if report.status == "EMPTY":
        logger.warning("source empty; treated as NO NEW DATA, old data preserved")
        return 2

    print(report.to_dict())
    logger.info("update complete: total=%d added=%d", report.total_after, report.added)
    return 0


if __name__ == "__main__":
    sys.exit(main())
