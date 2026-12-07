"""交易日历/期号工具：给模型提供"截止某期、只用更早数据"的视图。

所有模型与回测都必须通过这里裁切历史，避免未来数据泄漏。
"""

from __future__ import annotations

import pandas as pd

RED_COLS = [f"red_{i}" for i in range(1, 7)]


def sort_by_issue(df: pd.DataFrame) -> pd.DataFrame:
    """按期号升序（期号为 7 位零填充，字符串排序即时间序）。"""
    return df.sort_values("issue").reset_index(drop=True)


def history_before(df: pd.DataFrame, as_of_issue: str) -> pd.DataFrame:
    """返回严格早于 as_of_issue 的历史（不含目标期本身）。"""
    df = sort_by_issue(df)
    return df[df["issue"] < as_of_issue].reset_index(drop=True)


def issue_list(df: pd.DataFrame) -> list[str]:
    return sort_by_issue(df)["issue"].tolist()
