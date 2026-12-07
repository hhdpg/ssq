"""标准化：把采集层输出的字符串列解析为强类型，并排序红球。

只做类型转换和格式规整，不做合法性判定（合法性由 validator 完成）。
"""

from __future__ import annotations

import pandas as pd

from src.data.sources.base import STD_COLUMNS


def _to_int_or_none(v) -> int | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


def parse_draws(df: pd.DataFrame) -> pd.DataFrame:
    """返回含 issue/draw_date/red_1..6(升序)/blue/source 的标准化表。"""
    if df is None or df.empty:
        return pd.DataFrame(columns=STD_COLUMNS)

    out = pd.DataFrame()
    out["issue"] = df["issue"].astype(str).str.strip()
    out["draw_date"] = pd.to_datetime(
        df["draw_date"].astype(str).str.strip(), errors="coerce"
    ).dt.date

    red_cols = [f"red_{i}" for i in range(1, 7)]
    parsed_reds = df[red_cols].map(_to_int_or_none)
    # 逐行升序排序（含 None 时 None 排前，交给 validator 判非法）
    ordered = parsed_reds.apply(
        lambda row: sorted(row.tolist(), key=lambda x: (x is None, x if x is not None else 0)),
        axis=1,
    )
    for i in range(6):
        out[f"red_{i + 1}"] = ordered.map(lambda x, i=i: x[i])

    out["blue"] = df["blue"].map(_to_int_or_none)
    out["source"] = df["source"].astype(str)
    out["source_updated_at"] = pd.to_datetime(
        df.get("source_updated_at"), errors="coerce"
    )
    return out[STD_COLUMNS].reset_index(drop=True)
