"""回测中心（文档 §9.5）。

展示 walk-forward 结果：模型对比随机基准、Brier/LogLoss、Top-K、配对 CI 与校正后显著性。
数据来自 artifacts/reports/walk_forward.json（由 scripts/run_backtest.py 生成）。
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui.common import load_draws, load_report
from src.ui.labels import COLUMN_CN, rename_columns

st.set_page_config(page_title="回测中心", layout="wide")
st.title("🔬 回测中心")

df = load_draws()
report = load_report("artifacts/reports/walk_forward.json")

if report is None:
    st.info(
        "尚无回测报告。请在命令行运行：\n\n```\npython -m scripts.run_backtest --start 2023001\n```"
    )
    st.stop()

cfg = report.get("config", {})
periods = report.get("periods", {})
theo = report.get("theoretical_baseline", {})

st.caption(
    f"回测配置：起始 {cfg.get('start_issue') or '最早'}，最小训练 {cfg.get('min_train_draws')} 期，"
    f"重训间隔 {cfg.get('retrain_interval')} | 测试期数 {max(periods.values()) if periods else 0}"
)
if not df.empty:
    st.caption(f"本地数据截止 {df['issue'].max()}")

# ---------------- 理论基准 ----------------
st.subheader("理论随机基准")
c1, c2, c3, c4 = st.columns(4)
c1.metric("红球 Brier", f"{theo.get('red_brier', 0):.5f}")
c2.metric("红球 LogLoss", f"{theo.get('red_logloss', 0):.5f}")
c3.metric("红 Top10 期望命中", f"{theo.get('red_top10_expect', 0):.4f}")
c4.metric("蓝 Top1 期望命中率", f"{theo.get('blue_top1_expect', 0):.4f}")

comps = pd.DataFrame(report.get("comparisons", []))
if comps.empty:
    st.warning("报告中无对比数据。")
    st.stop()

# ---------------- 显著性总览 ----------------
st.subheader("模型 vs 随机基准（配对 · 区块 Bootstrap 95% CI · BH 校正）")
st.caption(
    "「CI排除0」：单个比较的 95% 置信区间是否排除 0；"
    "「校正后显著」：28 次比较经 BH 多重校正后是否仍显著。"
    "**只有「校正后显著」为真才算真正优于基准。**"
)
sig_count = int((comps.get("significant_adjusted") == True).sum()) if "significant_adjusted" in comps else 0
if sig_count == 0:
    st.warning("结论：没有任何模型在样本外显著优于理论随机基准（未发现稳定预测优势）。")
else:
    st.success(f"有 {sig_count} 个模型×指标在 BH 校正后显著。")

# ---------------- 指标筛选 ----------------
metrics = comps["metric"].unique().tolist()
metric = st.selectbox("选择指标", metrics, format_func=lambda m: COLUMN_CN.get(m, m))
sub = comps[comps["metric"] == metric].copy()

# 森林图：均值差 + CI
sub["label"] = sub["model"]
fig = px.scatter(
    sub, x="mean_diff", y="label", error_x="diff_se",
    title=f"{COLUMN_CN.get(metric, metric)}：相对随机基准的均值差（95% CI）",
    labels={"mean_diff": "均值差（模型 − 随机）", "label": ""},
)
fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="无差异")
st.plotly_chart(fig, width="stretch")

show_cols = ["model", "n_periods", "mean_diff", "ci_low", "ci_high",
             "ci_excludes_zero", "direction", "p_adjusted", "significant_adjusted"]
show_cols = [c for c in show_cols if c in sub.columns]
st.dataframe(rename_columns(sub[show_cols]).round(5), width="stretch", hide_index=True)

# ---------------- 全指标对比表 ----------------
st.subheader("全部指标对比")
pivot_metric = st.selectbox(
    "透视指标", ["mean_diff", "p_adjusted"], index=0,
    format_func=lambda m: COLUMN_CN.get(m, m),
)
pivot = comps.pivot_table(index="model", columns="metric", values=pivot_metric)
pivot.columns = [COLUMN_CN.get(c, c) for c in pivot.columns]
pivot.index = [COLUMN_CN.get(i, i) for i in pivot.index]
st.dataframe(pivot.round(5), width="stretch")

st.caption(
    "Brier/LogLoss 越小越好；Top-K 命中越大越好。均值差为「模型 − 随机」。"
    "本平台不把未通过验证的结果描述为预测优势。"
)
