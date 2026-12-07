"""官方中国福彩网开奖数据源（cwl.gov.cn）。

实测要点（2026-12 验证）：
- 必须 HTTPS，http 会 302；必须带浏览器 UA 与 Referer，否则被拦截。
- `pageNo/pageSize` 未生效（总返回同一批近 2098 期，覆盖 2013 至今）。
- 按日期区间 `dayStart/dayEnd` 过滤有效，返回该区间内全部开奖（无需分页）。
- 官方接口最早仅到 2013 年；2003–2012 需用备用源补全。

采集层职责：仅负责请求、重试、分段、原始响应存档和字段映射，
不做业务校验（交由 validator）。
"""

from __future__ import annotations

import json
import time
from datetime import date, datetime

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.config import get_settings, ensure_parent
from src.data.sources.base import STD_COLUMNS
from src.utils.logging import get_logger

logger = get_logger(__name__)

_API_URL = "https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
    ),
    "Referer": "https://www.cwl.gov.cn/ygkj/wqkjgg/ssq/",
    "Accept": "application/json, text/javascript, */*; q=0.01",
}

# 官方接口可核验的最早年（实测 2012 及更早返回空）
OFFICIAL_MIN_YEAR = 2013


class OfficialCwlSource:
    name = "official_cwl"

    def __init__(self, session: requests.Session | None = None):
        cfg = get_settings().block("data")
        self.timeout = int(cfg.get("request_timeout_seconds", 20))
        self.max_retries = int(cfg.get("max_retries", 3))
        self.interval = float(cfg.get("request_interval_seconds", 1.5))
        self.raw_dir = get_settings().path("raw_dir")
        self.session = session or requests.Session()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=15),
        retry=retry_if_exception_type((requests.RequestException, ValueError)),
        reraise=True,
    )
    def _request_range(self, day_start: str, day_end: str) -> dict:
        params = {
            "name": "ssq",
            "dayStart": day_start,
            "dayEnd": day_end,
            "pageNo": 1,
            "pageSize": 200,
        }
        resp = self.session.get(
            _API_URL, params=params, headers=_HEADERS, timeout=self.timeout
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError(f"unexpected payload type: {type(data)}")
        return data

    def _save_raw(self, tag: str, payload: dict) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        out = self.raw_dir / self.name / today / f"range_{tag}.json"
        ensure_parent(out)
        with out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    def _parse_records(self, records: list[dict]) -> list[dict]:
        rows = []
        for r in records:
            reds = r.get("red", [])
            if isinstance(reds, str):
                reds = [x.strip() for x in reds.split(",")]
            if len(reds) != 6:
                logger.warning("issue %s red count != 6: %s", r.get("code"), reds)
            row = {
                "issue": str(r.get("code", "")).strip(),
                "draw_date": str(r.get("date", "")).split("(")[0].strip(),
                "blue": r.get("blue", ""),
                "source": self.name,
                "source_updated_at": None,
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
        """按年区间拉取。默认从 OFFICIAL_MIN_YEAR 到今年。"""
        start_year = int(start_date[:4]) if start_date else OFFICIAL_MIN_YEAR
        end_year = int(end_date[:4]) if end_date else date.today().year
        start_year = max(start_year, OFFICIAL_MIN_YEAR)

        all_rows: list[dict] = []
        for year in range(start_year, end_year + 1):
            ds = start_date if (start_date and year == start_year) else f"{year}-01-01"
            de = end_date if (end_date and year == end_year) else f"{year}-12-31"
            payload = self._request_range(ds, de)
            self._save_raw(f"{ds}_{de}", payload)
            records = payload.get("result") or []
            all_rows.extend(self._parse_records(records))
            logger.info("official %d: %d records", year, len(records))
            time.sleep(self.interval)

        if not all_rows:
            return pd.DataFrame(columns=STD_COLUMNS)
        return pd.DataFrame(all_rows)[STD_COLUMNS]
