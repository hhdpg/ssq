"""双色球智能预测与概率统计平台 —— 首页 / 项目总览（文档 §9.1）。

启动：streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.config import get_settings
from src.ui.common import (
    caption_scope,
    latest_issue,
    load_draws,
    load_quality_report,
    load_report,
    show_no_advantage_banner,
)

st.set_page_config(
    page_title="双色球智能预测与概率统计平台",
    page_icon="🎯",
    layout="wide",
)

app_cfg = get_settings().block("app")


def main() -> None:
    st.title("🎯 " + app_cfg.get("name", "双色球智能预测与概率统计平台"))
    st.caption(
        "本地研究平台 · 核心原则：先保证数据与回测可信，再判断模型是否有预测价值。"
        " 本平台不承诺提高中奖概率。"
    )

    df = load_draws()
    report = load_quality_report()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("最新有效期号", latest_issue(df) or "—")
    with col2:
        total = len(df)
        st.metric("本地历史期数", f"{total:,}" if total else "—")
    with col3:
        if not df.empty:
            st.metric("覆盖范围", f"{df['issue'].min()} – {df['issue'].max()}")
        else:
            st.metric("覆盖范围", "—")
    with col4:
        bad = report.get("invalid", 0) + report.get("conflicts", 0)
        st.metric("异常/冲突期数", bad)

    st.divider()

    left, right = st.columns(2)
    with left:
        st.subheader("数据质量")
        if report:
            st.write(f"- 有效期数：**{report.get('valid', 0):,}**")
            st.write(f"- 非法记录：**{report.get('invalid', 0)}**")
            st.write(f"- 多源冲突：**{report.get('conflicts', 0)}**")
            st.write(f"- 疑似缺期：**{report.get('suspected_missing', 0)}**")
            local = report.get("local_dataset", {})
            if local.get("single_source_years"):
                years = ", ".join(sorted(local["single_source_years"]))
                st.caption(f"仅单源（未官方复核）年份：{years}")
            st.caption(f"报告生成：{report.get('generated_at', '—')}")
        else:
            st.info("尚无数据质量报告，请先初始化数据。")

    with right:
        st.subheader("最近一次回测摘要")
        wf = load_report("artifacts/reports/walk_forward.json")
        if wf:
            periods = wf.get("periods", {})
            st.write(f"- 回测测试期数：**{max(periods.values()) if periods else 0}**")
            comps = wf.get("comparisons", [])
            adjusted_sig = [
                c for c in comps if c.get("significant_adjusted") is True
            ]
            st.write(f"- 校正后显著优于基准的模型×指标：**{len(adjusted_sig)}**")
            st.caption("全部模型均未显著优于随机基准时，预测中心会显示'未发现稳定预测优势'。")
        else:
            st.info("尚无回测报告。可在命令行运行 `python -m scripts.run_backtest`。")

    st.divider()
    show_no_advantage_banner()
    st.caption(caption_scope(df))
    st.markdown(
        "**使用导航**（左侧）：数据中心 · 概率统计 · 预测中心 · 回测中心 · 模型实验室"
    )


main()
