"""数据中心（文档 §9.2）。

只读 + 增量更新 + 手工导入。危险操作需二次确认；默认只追加不删除。
"""

from __future__ import annotations

import streamlit as st

from src.ui.common import (
    caption_scope,
    clear_caches,
    load_draws,
    load_quality_report,
    require_data,
)
from src.ui.labels import rename_columns

st.set_page_config(page_title="数据中心", layout="wide")
st.title("📊 数据中心")

df = load_draws()
report = load_quality_report()

# ---------------- 总览 ----------------
if require_data(df):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("总期数", f"{len(df):,}")
    c2.metric("最早", df["issue"].min())
    c3.metric("最新", df["issue"].max())
    src_counts = df["source"].value_counts().to_dict() if "source" in df else {}
    c4.metric("来源数", len(src_counts))
    st.caption(caption_scope(df))
    if src_counts:
        st.caption("数据来源分布：" + "，".join(f"{k} {v} 期" for k, v in src_counts.items()))

st.divider()

# ---------------- 历史表格 ----------------
st.subheader("历史开奖")
if not df.empty:
    f1, f2, f3 = st.columns([2, 2, 1])
    min_i, max_i = df["issue"].min(), df["issue"].max()
    with f1:
        lo = st.text_input("起始期号", value=min_i)
    with f2:
        hi = st.text_input("结束期号", value=max_i)
    with f3:
        page_size = st.selectbox("每页", [20, 50, 100], index=1)

    view = df[(df["issue"] >= lo) & (df["issue"] <= hi)]
    total_pages = max(1, (len(view) - 1) // page_size + 1)
    page = st.number_input("页码", 1, total_pages, 1)
    start = (page - 1) * page_size
    page_df = view.iloc[start : start + page_size]

    show_cols = [
        "issue", "draw_date", "red_1", "red_2", "red_3", "red_4", "red_5", "red_6",
        "blue", "source",
    ]
    show_cols = [c for c in show_cols if c in page_df.columns]
    st.dataframe(rename_columns(page_df[show_cols]), width="stretch", hide_index=True)

    csv = view[show_cols].to_csv(index=False).encode("utf-8-sig")
    st.download_button("下载当前筛选 CSV", csv, file_name="ssq_draws.csv", mime="text/csv")

st.divider()

# ---------------- 采集/更新 ----------------
st.subheader("数据源与增量更新")
st.caption(
    "增量更新会拉取官方源与备用源，仅追加缺失期，不覆盖历史；空响应或失败不会清空旧数据。"
)
if st.button("🔄 立即增量更新"):
    with st.spinner("正在拉取最新开奖数据…"):
        try:
            from src.data.collector import collect
            from src.data.sources.github_yearly_source import GithubYearlySource
            from src.data.sources.hybrid_source import HybridSource
            from src.data.sources.lotterycn_source import OfficialCwlSource

            source = HybridSource(OfficialCwlSource(), GithubYearlySource())
            rep = collect(source)
            st.success(
                f"更新完成：本次有效 {rep.valid}，新增 {rep.added}，"
                f"本地累计 {rep.total_after} 期。"
            )
            clear_caches()
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"更新失败（旧数据已保留）：{exc}")

st.divider()

# ---------------- 手工导入 ----------------
st.subheader("手工导入（修复/补录）")
with st.expander("上传 CSV/Excel（列名需与标准字段一致）"):
    st.caption(
        "标准列：issue, draw_date, red_1..red_6, blue, source, source_updated_at。"
        "导入同样走校验，只有 VALID 才入库；默认追加，不删除已有数据。"
    )
    uploaded = st.file_uploader("选择文件", type=["csv", "xlsx", "xls"])
    confirm = st.checkbox("我确认本次为追加导入，不覆盖已有数据")
    if uploaded is not None and confirm:
        try:
            from src.data.collector import collect
            from src.data.sources.manual_import import ManualImportSource

            tmp = st.session_state.get("_import_path")
            # 落盘到临时文件供 ManualImportSource 读取
            import tempfile
            from pathlib import Path

            suffix = Path(uploaded.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                tf.write(uploaded.getbuffer())
                tmp = tf.name
            rep = collect(ManualImportSource(tmp))
            st.success(
                f"导入完成：有效 {rep.valid}，新增 {rep.added}，非法 {rep.invalid}，累计 {rep.total_after}。"
            )
            clear_caches()
        except Exception as exc:  # noqa: BLE001
            st.error(f"导入失败：{exc}")

st.divider()

# ---------------- 质量报告 ----------------
st.subheader("数据质量与差异")
if report:
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("有效期数", f"{report.get('valid', 0):,}")
    q2.metric("非法", report.get("invalid", 0))
    q3.metric("冲突", report.get("conflicts", 0))
    q4.metric("疑似缺期", report.get("suspected_missing", 0))

    if report.get("invalid_records"):
        st.write("**非法记录**")
        st.dataframe(report["invalid_records"], width="stretch", hide_index=True)
    if report.get("conflict_issues"):
        st.write("**冲突期号**：" + ", ".join(map(str, report["conflict_issues"])))
    if report.get("suspected_missing_issues"):
        st.warning(
            f"疑似缺期 {len(report['suspected_missing_issues'])} 个，需人工核实（可能是休市或历史期号编排，"
            f"不可直接补）：{', '.join(map(str, report['suspected_missing_issues'][:50]))}"
            + ("…" if len(report["suspected_missing_issues"]) > 50 else "")
        )
    single = report.get("local_dataset", {}).get("single_source_years")
    if single:
        st.info("以下年份仅来自第三方单源、未经官方二次核对：" + ", ".join(sorted(single)))
else:
    st.info("尚无质量报告。")
