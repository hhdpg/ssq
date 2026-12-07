"""手工导入源：CSV/Excel，字段名须与标准列一致。

用于修复补录和官方/备用源都缺失的场景。业务校验仍在 validator。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.sources.base import STD_COLUMNS
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ManualImportSource:
    name = "manual_import"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def fetch(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"manual import file not found: {self.path}")

        suffix = self.path.suffix.lower()
        if suffix in (".xlsx", ".xls"):
            df = pd.read_excel(self.path, dtype=str)
        elif suffix == ".csv":
            df = pd.read_csv(self.path, dtype=str)
        elif suffix == ".json":
            df = pd.read_json(self.path, dtype=str)
        else:
            raise ValueError(f"unsupported import format: {suffix}")

        missing = [c for c in STD_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"import file missing columns: {missing}")

        df = df[STD_COLUMNS].copy()
        df["source"] = self.name
        logger.info("manual import %d records from %s", len(df), self.path)
        return df
