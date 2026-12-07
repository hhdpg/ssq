"""预测中心（文档 §9.4）。

生成下一期候选号码。模型未通过验证时必须提示"未发现稳定预测优势"，
且候选生成回退均匀随机并标记。预测先持久化再展示"已保存"。
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.models import registry
from src.ui.common import (
    caption_scope,
    latest_issue,
    load_draws,
    load_report,
    require_data,
    show_no_advantage_banner,
)
from src.ui.labels import rename_columns

st.set_page_config(page_title="预测中心", layout="wide")
st.title("🎲 预测中心")

df = load_draws()
if not require_data(df):
    st.stop()

# 判断是否通过样本外验证
wf = load_report("artifacts/reports/walk_forward.json")
validated = False
if wf:
    validated = any(
        c.get("significant_adjusted") is True for c in wf.get("comparisons", [])
    )
if not validated:
    show_no_advantage_banner()

st.caption(caption_scope(df))


def _next_issue(df: pd.DataFrame, latest: str | None) -> str:
    """粗估下一期号（仅展示用，真实下一期以官方为准）。"""
    if not latest or not latest.isdigit() or len(latest) != 7:
        return "下一期"
    year, seq = latest[:4], int(latest[4:])
    return f"{year}{seq + 1:03d}"

# ---------------- 参数 ----------------
c1, c2, c3 = st.columns(3)
with c1:
    model_name = st.selectbox("模型", list(registry.REGISTRY))
with c2:
    candidate_count = st.slider("候选组数", 1, 10, 5)
with c3:
    target = st.text_input("目标期号（留空=自动下一期）", value="")

auto_next = _next_issue(df, latest_issue(df)) if not target else target
# 截止期取严格早于目标期的最新一期（用户回填历史目标期时不会越过目标期）
_prior = df[df["issue"] < auto_next]["issue"]
auto_cutoff = str(_prior.max()) if not _prior.empty else latest_issue(df)
st.write(f"预测目标期：**{auto_next}** ｜ 数据截止：**{auto_cutoff}**")

if st.button("生成预测", type="primary"):
    with st.spinner("正在生成候选并保存快照…"):
        try:
            from src.prediction.service import generate_prediction

            uniform = not validated
            run = generate_prediction(
                target_issue=auto_next,
                data_cutoff_issue=auto_cutoff,
                model_name=model_name,
                candidate_count=candidate_count,
                seed=20261207,
                uniform=uniform,
                draws=df,
            )
            st.session_state["pred"] = {
                "target": auto_next, "model": model_name,
                "gen": run.candidates, "pred_r": run.red_scores,
                "pred_b": run.blue_scores, "uniform": uniform,
                "run_id": run.run_id,
            }
            st.success(f"预测已保存：批次 #{run.run_id}（快照不可覆盖）")
        except Exception as exc:  # noqa: BLE001
            st.error(f"生成失败：{exc}")

# ---------------- 展示 ----------------
res = st.session_state.get("pred")
if res:
    st.divider()
    st.subheader(f"候选号码（目标期 {res['target']}，模型 {res['model']}）")
    if res["uniform"]:
        st.info("当前模型未通过样本外验证，候选已回退为均匀随机生成，仅供展示。")

    gen = res["gen"]
    rows = []
    for i, cand in enumerate(gen.candidates, 1):
        nums = list(cand.reds)
        rows.append({
            "序号": i,
            "红球": " ".join(f"{n:02d}" for n in nums),
            "蓝球": f"{cand.blue:02d}",
            "和值": sum(nums),
            "跨度": max(nums) - min(nums),
            "奇偶": f"{sum(1 for n in nums if n % 2)}:{sum(1 for n in nums if n % 2 == 0)}",
            "大小": f"{sum(1 for n in nums if n > 16)}:{sum(1 for n in nums if n <= 16)}",
            "组合分数": round(cand.score, 4) if not pd.isna(cand.score) else "—",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.write("**红球评分排名**")
        pr = res["pred_r"].sort_values("score", ascending=False).head(15)
        st.dataframe(rename_columns(pr).round(4), width="stretch", hide_index=True)
    with col2:
        st.write("**蓝球评分排名**")
        pb = res["pred_b"].sort_values("score", ascending=False).head(10)
        st.dataframe(rename_columns(pb).round(4), width="stretch", hide_index=True)

    st.caption(
        "组合分数为模型分数，非中奖概率。所有候选与任意合法组合的一等奖概率相同（1/17,721,088）。"
    )

# ---------------- 已保存批次与核对结果 ----------------
st.divider()
st.subheader("已保存的预测批次（长期实验档案）")
try:
    from src.persistence import sqlite

    runs = sqlite.list_prediction_runs(limit=20)
except Exception as exc:  # noqa: BLE001
    runs = []
    st.info(f"读取预测档案失败：{exc}")

if not runs:
    st.caption("尚无已保存的预测批次。点击上方「生成预测」后会写入不可覆盖的快照。")
else:
    run_rows = []
    for r in runs:
        run_rows.append({
            "批次": r["id"],
            "目标期": r["target_issue"],
            "模型": r["model_name"],
            "状态": r["status"],
            "生成时间": r["created_at"],
        })
    st.dataframe(pd.DataFrame(run_rows), width="stretch", hide_index=True)

    sel = st.selectbox(
        "查看批次明细（含开奖核对）",
        options=[r["id"] for r in runs],
        format_func=lambda i: f"批次 #{i}｜" + next(
            f"目标期 {r['target_issue']} {r['status']}" for r in runs if r["id"] == i
        ),
    )
    if sel:
        cands = sqlite.get_run_candidates(sel)
        det = []
        for c in cands:
            det.append({
                "序号": c["candidate_no"],
                "红球": " ".join(f"{n:02d}" for n in c["red_numbers"]),
                "蓝球": f"{c['blue_number']:02d}",
                "红球命中": c["red_hit_count"] if c["red_hit_count"] is not None else "待开奖",
                "蓝球命中": c["blue_hit"] if c["blue_hit"] is not None else "待开奖",
                "奖级": c["prize_tier"] or "待开奖",
            })
        st.dataframe(pd.DataFrame(det), width="stretch", hide_index=True)
        st.caption("开奖核对由 run_daily 或「数据中心」的每日任务自动回填。")
