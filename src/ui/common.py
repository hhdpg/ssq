"""UI 共享层：数据加载、缓存、图表辅助、通用提示。

页面只读数据、只调用 src/ 下已有分析模块；不在这里重复业务逻辑。
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import get_settings
from src.data.timeline import sort_by_issue
from src.persistence import parquet_store

NO_ADVANTAGE_MSG = (
    "未发现稳定预测优势：样本外回测中，所有模型均未显著优于理论随机基准。"
    "下方候选号码仅供研究与娱乐展示，不代表中奖概率提升。"
)


# ---------------------------------------------------------------------------
# 数据加载（带缓存）
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_draws() -> pd.DataFrame:
    path = get_settings().path("draws_parquet")
    if not path.exists():
        return pd.DataFrame()
    return sort_by_issue(parquet_store.load_draws(path))


@st.cache_data(show_spinner=False)
def load_quality_report() -> dict:
    path = get_settings().path("quality_report")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_report(rel_path: str) -> dict | None:
    path = get_settings().root / rel_path
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def latest_issue(df: pd.DataFrame) -> str | None:
    return str(df["issue"].max()) if not df.empty else None


def clear_caches() -> None:
    st.cache_data.clear()


# ---------------------------------------------------------------------------
# 通用渲染
# ---------------------------------------------------------------------------
def require_data(df: pd.DataFrame) -> bool:
    if df is None or df.empty:
        st.warning("暂无开奖数据。请先到「数据中心」初始化或导入数据。")
        return False
    return True


def show_no_advantage_banner() -> None:
    st.warning(NO_ADVANTAGE_MSG)


def caption_scope(df: pd.DataFrame, extra: str = "") -> str:
    """统一展示统计口径：样本期数与截止期号。"""
    if df is None or df.empty:
        return "样本：无数据"
    text = (
        f"样本：{len(df)} 期 | 期号 {df['issue'].min()}–{df['issue'].max()} | "
        f"数据截止 {df['issue'].max()}"
    )
    return f"{text} | {extra}" if extra else text
