"""概率统计（文档 §9.3）。

标签页：红球频率 / 蓝球频率 / 当前遗漏 / 历史遗漏分布 / 结构 / 共现 / 实际vs理论。
所有图表标注口径、样本期数与数据截止期号。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.statistics import cooccurrence as C
from src.statistics import frequency as F
from src.statistics import omission as O
from src.statistics import probability as P
from src.statistics import structure as S
from src.ui.common import caption_scope, load_draws, require_data
from src.ui.labels import METRIC_CN, rename_columns

st.set_page_config(page_title="概率统计", layout="wide")
st.title("📈 概率统计")

df = load_draws()
if not require_data(df):
    st.stop()
st.caption(caption_scope(df))

tabs = st.tabs(
    ["红球频率", "蓝球频率", "当前遗漏", "历史遗漏分布", "结构分布", "两两共现", "实际 vs 理论"]
)

# ---------------- 红球频率 ----------------
with tabs[0]:
    st.caption("红球单号出现频率，与理论值 6/33≈18.18% 对比。高频不代表未来更易出现。")
    fr = F.number_frequency(df, number_type="red")
    fig = px.bar(
        fr, x="number", y="rate_all", title="红球全历史出现频率",
        labels={"number": "红球号码", "rate_all": "出现频率"},
    )
    fig.add_hline(
        y=P.red_marginal_probability(), line_dash="dash", line_color="red",
        annotation_text="理论 6/33",
    )
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        rename_columns(fr[["number", "count_all", "rate_all", "theory_prob", "deviation",
                           "z_score", "ci_low", "ci_high"]]).round(4),
        width="stretch", hide_index=True,
    )

# ---------------- 蓝球频率 ----------------
with tabs[1]:
    st.caption("蓝球单号命中频率，与理论值 1/16=6.25% 对比。")
    fb = F.number_frequency(df, number_type="blue")
    fig = px.bar(
        fb, x="number", y="rate_all", title="蓝球全历史命中频率",
        labels={"number": "蓝球号码", "rate_all": "命中频率"},
    )
    fig.add_hline(
        y=P.blue_marginal_probability(), line_dash="dash", line_color="red",
        annotation_text="理论 1/16",
    )
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        rename_columns(fb[["number", "count_all", "rate_all", "theory_prob", "ci_low",
                           "ci_high"]]).round(4),
        width="stretch", hide_index=True,
    )

# ---------------- 当前遗漏 ----------------
with tabs[2]:
    st.caption("当前遗漏 = 截至最新一期连续未出现的期数。遗漏越久不代表下一期更易出现。")
    om = O.current_omission(df)
    fig = px.bar(
        om, x="number", y="current_omission", title="红球当前遗漏",
        labels={"number": "号码", "current_omission": "当前遗漏（期）"},
    )
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(rename_columns(om).round(4), width="stretch", hide_index=True)

# ---------------- 历史遗漏分布 ----------------
with tabs[3]:
    st.caption(
        "按当前遗漏分层估计下一期出现概率，与理论 6/33 对比。"
        "各层出现率若贴近理论值，说明无'遗漏越久越易出'的规律。"
    )
    cp = O.omission_conditional_prob(df)
    if not cp.empty:
        fig = px.bar(
            cp, x="gap_bucket", y="appear_rate", title="按当前遗漏分层的下期出现率",
            error_y=cp["ci_high"] - cp["appear_rate"],
            error_y_minus=cp["appear_rate"] - cp["ci_low"],
            labels={"gap_bucket": "当前遗漏分层", "appear_rate": "出现率"},
        )
        fig.add_hline(
            y=P.red_marginal_probability(), line_dash="dash", line_color="red",
            annotation_text="理论 6/33",
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(rename_columns(cp).round(4), width="stretch", hide_index=True)

# ---------------- 结构分布 ----------------
with tabs[4]:
    zd = S.zone_definition()
    st.caption(f"结构口径：{zd['size_rule']}；三区 {zd['three_zone']}。")
    ds = S.draw_structure(df)
    metric = st.selectbox(
        "选择结构指标",
        ["sum", "span", "odd_count", "big_count", "zone1", "zone2", "zone3",
         "consecutive_pairs", "same_tail_pairs", "overlap_prev"],
        format_func=lambda m: METRIC_CN.get(m, m),
    )
    fig = px.histogram(ds, x=metric, title=f"{METRIC_CN.get(metric, metric)} 实际分布", nbins=30)
    st.plotly_chart(fig, width="stretch")
    st.write("**汇总**")
    st.dataframe(rename_columns(S.structure_summary(df)).round(3), width="stretch", hide_index=True)

# ---------------- 两两共现 ----------------
with tabs[5]:
    st.caption(
        "33×33 共现：对角=单号出现次数，非对角=同期共现次数。"
        "528 对经 BH 多重校正后判定显著性；历史共现不等于预测规律。"
    )
    m = C.cooccurrence_matrix(df)
    fig = px.imshow(
        m.values, x=list(m.columns), y=list(m.index),
        labels=dict(x="号码", y="号码", color="次数"),
        title="红球两两共现矩阵", aspect="auto",
    )
    st.plotly_chart(fig, width="stretch")

    tab = C.cooccurrence_table(df)
    sig = tab[tab["significant"]]
    st.write(
        f"BH 校正后显著共现对数：**{len(sig)}** / {len(tab)}；"
        f"最小校正 p 值 {tab['p_adjusted'].min():.4f}"
    )
    st.dataframe(
        rename_columns(tab.sort_values("p_adjusted").head(20)).round(4),
        width="stretch", hide_index=True,
    )

# ---------------- 实际 vs 理论 ----------------
with tabs[6]:
    st.caption("红球命中数理论分布（超几何），用于与后续模型/实际结果对照。")
    dist = P.red_hit_distribution()
    df_pmf = pd.DataFrame({
        "命中红球数": np.arange(len(dist.pmf)),
        "理论概率": dist.pmf,
        "P(>=k)": dist.survival,
    })
    fig = px.bar(df_pmf, x="命中红球数", y="理论概率", title="固定一注红球命中数理论分布")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        df_pmf.assign(理论概率=lambda d: (d["理论概率"] * 100).round(4).astype(str) + "%",
                      **{"P(>=k)": lambda d: (d["P(>=k)"] * 100).round(4).astype(str) + "%"}),
        width="stretch", hide_index=True,
    )
    st.caption(
        "头奖概率 1/17,721,088；平均命中 1.0909。蓝球单号命中 6.25%。"
    )
