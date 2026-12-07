"""每日/每开奖日自动化编排（文档 §13 阶段6）。

流程：增量更新 → 开奖核对 → 备份 → 生成报告。
数据源失败不损坏旧数据；任一环节失败不影响后续环节（各自独立 try）。

用法：
    python -m scripts.run_daily
    python -m scripts.run_daily --skip-update   # 只核对+备份+报告
    python -m scripts.run_daily --no-backup
"""

from __future__ import annotations

import argparse
import sys


from src.config import get_settings
from src.data.collector import collect
from src.data.sources.github_yearly_source import GithubYearlySource
from src.data.sources.hybrid_source import HybridSource
from src.data.sources.lotterycn_source import OfficialCwlSource
from src.maintenance import backup, rotate_logs
from src.persistence import parquet_store, sqlite
from src.prediction.reconcile import settle_all
from src.reporting import write_report
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _do_update() -> dict:
    try:
        source = HybridSource(OfficialCwlSource(), GithubYearlySource())
        rep = collect(source)
        return {"status": rep.status, "added": rep.added, "total": rep.total_after}
    except Exception as exc:  # noqa: BLE001
        logger.error("update failed (old data kept): %s", exc)
        sqlite.record_task("run_daily.update", "ERROR", str(exc))
        return {"status": "ERROR", "error": str(exc)}


def _do_settle() -> list[dict]:
    try:
        df = parquet_store.load_draws(get_settings().path("draws_parquet"))
        if df.empty:
            return []
        return settle_all(df)
    except Exception as exc:  # noqa: BLE001
        logger.error("settle failed: %s", exc)
        sqlite.record_task("run_daily.settle", "ERROR", str(exc))
        return [{"error": str(exc)}]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="自动化编排：更新→核对→备份→报告")
    parser.add_argument("--skip-update", action="store_true")
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args(argv)

    logger.info("=== run_daily start ===")
    summary: dict = {}

    if not args.skip_update:
        summary["update"] = _do_update()
    summary["settle"] = _do_settle()

    if not args.no_backup:
        try:
            dest = backup()
            summary["backup"] = str(dest)
        except Exception as exc:  # noqa: BLE001
            logger.error("backup failed: %s", exc)
            summary["backup"] = {"error": str(exc)}

    try:
        report_path = write_report()
        summary["report"] = str(report_path)
    except Exception as exc:  # noqa: BLE001
        logger.error("report failed: %s", exc)
        summary["report"] = {"error": str(exc)}

    rotate_logs()
    sqlite.record_task("run_daily", "OK", str(summary))
    logger.info("=== run_daily done: %s ===", summary)
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
