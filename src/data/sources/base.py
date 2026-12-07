"""数据源统一接口。所有适配器返回标准化列名的 DataFrame。

标准化列（采集层输出，保持字符串/原始类型，业务清洗在 parser 中完成）：
    issue, draw_date, red_1..red_6, blue, source, source_updated_at
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

STD_COLUMNS = [
    "issue",
    "draw_date",
    "red_1",
    "red_2",
    "red_3",
    "red_4",
    "red_5",
    "red_6",
    "blue",
    "source",
    "source_updated_at",
]


@runtime_checkable
class DrawDataSource(Protocol):
    name: str

    def fetch(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        ...
