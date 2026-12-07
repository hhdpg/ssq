"""Parquet 存储：历史开奖主表。追加合并、按期号去重、幂等。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import get_settings, ensure_parent
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _key_columns() -> list[str]:
    return ["issue"]


def load_draws(path: Path | None = None) -> pd.DataFrame:
    path = path or get_settings().path("draws_parquet")
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def save_draws(df: pd.DataFrame, path: Path | None = None) -> Path:
    path = ensure_parent(path or get_settings().path("draws_parquet"))
    # 按期号去重，保留最后一条（新数据优先），并排序
    if "issue" in df.columns and not df.empty:
        df = df.sort_values("draw_date", na_position="last")
        df = df.drop_duplicates(subset=_key_columns(), keep="last")
        df = df.sort_values("issue").reset_index(drop=True)
    df.to_parquet(path, index=False)
    logger.info("saved %d draws to %s", len(df), path)
    return path


def merge_draws(new_df: pd.DataFrame, path: Path | None = None) -> tuple[pd.DataFrame, int]:
    """把新数据合并进现有主表，返回 (合并结果, 新增记录数)。

    - 已存在期号：若内容不同则视为修订，更新为最新（审计由 data_versions 记录）。
    - 空输入直接返回原表，绝不覆盖。
    """
    existing = load_draws(path)
    if new_df is None or new_df.empty:
        logger.info("merge skipped: incoming empty, existing kept (%d rows)", len(existing))
        return existing, 0

    before = set(existing["issue"]) if not existing.empty else set()
    combined = pd.concat([existing, new_df], ignore_index=True) if not existing.empty else new_df.copy()
    combined = combined.sort_values("draw_date", na_position="last")
    combined = combined.drop_duplicates(subset=_key_columns(), keep="last")
    combined = combined.sort_values("issue").reset_index(drop=True)

    after = set(combined["issue"])
    added = len(after - before) if before else len(after)
    save_draws(combined, path)
    logger.info("merge done: total=%d, new=%d", len(combined), added)
    return combined, added
