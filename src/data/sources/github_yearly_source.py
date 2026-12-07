"""备用数据源：第三方 GitHub 逐年 JSON（wangdaodao/DoubleColorBall）。

结构：data/<year>.json -> {"year","count","data":[{"code","date","red":[..6],"blue"}]}
数据范围 2003–至今，但属第三方，必须经 validator 核验，并与官方源逐期比对。
仅用于补全官方接口未覆盖的早年（2003–2012），不作为首选来源。
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import requests

from src.data.sources.base import STD_COLUMNS
from src.utils.logging import get_logger

logger = get_logger(__name__)

_BASE = "https://raw.githubusercontent.com/wangdaodao/DoubleColorBall/main/data"
_BACKUP_MIN_YEAR = 2003
_HEADERS = {"User-Agent": "ssq-lab/0.1"}


class GithubYearlySource:
    name = "github_yearly"

    def __init__(self, session: requests.Session | None = None):
        self.session = session or requests.Session()

    def _fetch_year(self, year: int) -> list[dict]:
        url = f"{_BASE}/{year}.json"
        try:
            resp = self.session.get(url, headers=_HEADERS, timeout=20)
            resp.raise_for_status()
            payload = resp.json()
        except (requests.RequestException, ValueError) as exc:
            logger.warning("backup %d fetch failed: %s", year, exc)
            return []
        rows = []
        for r in payload.get("data", []):
            reds = r.get("red", [])
            row = {
                "issue": str(r.get("code", "")).strip(),
                "draw_date": str(r.get("date", "")).strip(),
                "blue": r.get("blue", ""),
                "source": self.name,
                "source_updated_at": payload.get("updatedAt"),
            }
            for i in range(1, 7):
                row[f"red_{i}"] = reds[i - 1] if i - 1 < len(reds) else None
            rows.append(row)
        return rows

    def fetch(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        start_year = int(start_date[:4]) if start_date else _BACKUP_MIN_YEAR
        end_year = int(end_date[:4]) if end_date else date.today().year
        all_rows: list[dict] = []
        for year in range(start_year, end_year + 1):
            rows = self._fetch_year(year)
            logger.info("backup %d: %d records", year, len(rows))
            all_rows.extend(rows)
        if not all_rows:
            return pd.DataFrame(columns=STD_COLUMNS)
        return pd.DataFrame(all_rows)[STD_COLUMNS]
