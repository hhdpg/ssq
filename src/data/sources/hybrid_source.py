"""组合数据源：官方优先，备用源补全官方未覆盖的年份。

策略：
1. 官方源拉取 2013–今年。
2. 备用源拉取 2003–2012（官方缺失段）。
3. 同一年份两边都有时以官方为准，但记录差异供审计。

组合后交给 validator 统一校验。多源逐期比对在 collector 中完成。
"""

from __future__ import annotations

import pandas as pd

from src.data.sources.base import STD_COLUMNS, DrawDataSource
from src.utils.logging import get_logger

logger = get_logger(__name__)


class HybridSource:
    name = "hybrid"

    def __init__(
        self,
        primary: DrawDataSource,
        backup: DrawDataSource,
        backup_until_year: int = 2012,
    ):
        self.primary = primary
        self.backup = backup
        self.backup_until_year = backup_until_year
        self.last_primary_df: pd.DataFrame = pd.DataFrame(columns=STD_COLUMNS)

    def fetch(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        primary_df = self.primary.fetch(start_date=start_date, end_date=end_date)
        self.last_primary_df = primary_df
        backup_df = self.backup.fetch(
            start_date=start_date or "2003-01-01",
            end_date=end_date or f"{self.backup_until_year}-12-31",
        )

        # 只用备用源补官方缺失的年份
        if not backup_df.empty:
            primary_years = set(primary_df["issue"].str[:4]) if not primary_df.empty else set()
            backup_df = backup_df[~backup_df["issue"].str[:4].isin(primary_years)]

        parts = [d for d in (primary_df, backup_df) if d is not None and not d.empty]
        if not parts:
            return pd.DataFrame(columns=STD_COLUMNS)
        out = pd.concat(parts, ignore_index=True)
        logger.info(
            "hybrid fetch: primary=%d backup_fill=%d total=%d",
            len(primary_df), len(backup_df), len(out),
        )
        return out[STD_COLUMNS]
