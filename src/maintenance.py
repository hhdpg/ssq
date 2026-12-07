"""备份与日志轮转（文档 §13 阶段6）。

- 备份：把 draws.parquet、SQLite、质量报告 复制到带时间戳的备份目录。
- 日志轮转：logging.py 已配置 RollingFileHandler(5MB×5)，此处仅做目录清理与提示。
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from src.config import get_settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


def backup(keep: int = 10) -> Path:
    """备份关键数据到 artifacts/backups/<timestamp>/，保留最近 keep 份。"""
    settings = get_settings()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = settings.root / "artifacts" / "backups" / stamp
    dest.mkdir(parents=True, exist_ok=True)

    targets = {
        "draws.parquet": settings.path("draws_parquet"),
        "ssq.sqlite": settings.path("db_path"),
        "data_quality_report.json": settings.path("quality_report"),
    }
    copied = 0
    for name, src in targets.items():
        if src.exists():
            shutil.copy2(src, dest / name)
            copied += 1
    logger.info("backup %d files -> %s", copied, dest)

    # 清理旧备份
    backup_root = settings.root / "artifacts" / "backups"
    backups = sorted([p for p in backup_root.iterdir() if p.is_dir()])
    for old in backups[:-keep] if len(backups) > keep else []:
        shutil.rmtree(old, ignore_errors=True)
        logger.info("removed old backup %s", old)
    return dest


def rotate_logs(max_files: int = 5) -> None:
    """日志轮转由 RollingFileHandler 负责，此处仅校验并列出当前日志文件。"""
    log_dir = get_settings().path("log_dir")
    if not log_dir.exists():
        return
    logs = sorted(log_dir.glob("ssq.log*"))
    for lf in logs:
        logger.debug("log file: %s (%.1f KB)", lf, lf.stat().st_size / 1024)
    if len(logs) > max_files + 1:
        logger.warning("more than %d rotated log files present", max_files)
