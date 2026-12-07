"""备用数据源：读取本地 JSON/CSV（如第三方历史仓库导出），逐期仍需业务层核验。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.sources.base import STD_COLUMNS
from src.utils.logging import get_logger

logger = get_logger(__name__)


class BackupJsonSource:
    name = "backup_json"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def fetch(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        if not self.path.exists():
            logger.warning("backup source not found: %s", self.path)
            return pd.DataFrame(columns=STD_COLUMNS)

        if self.path.suffix.lower() == ".csv":
            df = pd.read_csv(self.path, dtype=str)
        else:
            df = pd.read_json(self.path, dtype=str)

        missing = [c for c in STD_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"backup file missing columns: {missing}")

        df = df[STD_COLUMNS].copy()
        df["source"] = self.name
        logger.info("loaded %d records from backup %s", len(df), self.path)
        return df
