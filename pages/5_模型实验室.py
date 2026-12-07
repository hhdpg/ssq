"""模型实验室（文档 §9.6）。

选择模型、修改参数、选择区间、运行单模型 walk-forward、保存并与随机基准对比。
明确提示：不触碰封存测试集调参（此处默认只做小窗口快速验证）。
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.backtest.significance import block_bootstrap_stats, paired_diff
from src.backtest.walk_forward import WalkForwardConfig, run_walk_forward
from src.models import registry
from src.ui.common import caption_scope, load_draws, require_data

st.set_page_config(page_title="模型实验室", layout="wide")
st.title("🧪 模型实验室")

df = load_draws()
if not require_data(df):
    st.stop()
st.caption(caption_scope(df))

st.info(
    "实验提示：这里的快速验证仅用开发/验证区间，避免反复触碰封存测试集。"
    "正式结论以回测中心的完整报告为准。"
)


def _record_experiment(model, model_name, cfg, res) -> int:
    """把本次实验元数据与指标汇总写入 model_experiments，返回 exp_id。"""
    import json

    from src.persistence import sqlite
    from src.prediction.service import CODE_VERSION

    params = getattr(model, "params", None) or getattr(model, "weights", None) or {}
    if hasattr(model, "window"):
        params = {**(params if isinstance(params, dict) else {}), "window": model.window}
    metrics = {
        "n_periods": int(len(res)),
        "red_brier": _safe_mean(res, "red_brier"),
        "red_logloss": _safe_mean(res, "red_logloss"),
        "blue_brier": _safe_mean(res, "blue_brier"),
        "blue_logloss": _safe_mean(res, "blue_logloss"),
        "red_top6_hits": _safe_mean(res, "red_top6_hits"),
        "red_top10_hits": _safe_mean(res, "red_top10_hits"),
        "blue_top1_hit": _safe_mean(res, "blue_top1_hit"),
    }
    return sqlite.record_experiment(
        name=f"{model_name}-{cfg.start_issue}-{cfg.end_issue}",
        model_type=model_name,
        params_json=json.dumps(
            {"params": params, "min_train_draws": cfg.min_train_draws,
             "retrain_interval": cfg.retrain_interval},
            ensure_ascii=False, default=str,
        ),
        train_range=f"<{cfg.start_issue}",
        valid_range="",
        test_range=f"{cfg.start_issue}..{cfg.end_issue}",
        metrics_json=json.dumps(metrics, ensure_ascii=False),
        code_version=CODE_VERSION,
    )


def _safe_mean(df, col):
    if col not in df.columns:
        return None
    s = df[col]
    return float(s.mean()) if s.notna().any() else None

# ---------------- 参数 ----------------
c1, c2, c3 = st.columns(3)
with c1:
    model_name = st.selectbox("模型", list(registry.REGISTRY), index=0)
with c2:
    start = st.text_input("起始期号", value=str(df["issue"].max())[:4] + "001")
with c3:
    min_train = st.number_input("最小训练期数", 100, 3000, 500, step=50)

c4, c5 = st.columns(2)
with c4:
    end = st.text_input("结束期号（含）", value=str(df["issue"].max()))
with c5:
    retrain = st.number_input("重训间隔", 1, 200, 20)

run = st.button("▶ 运行实验", type="primary")

if run:
    with st.spinner(f"运行 {model_name} walk-forward…"):
        cfg = WalkForwardConfig(
            start_issue=start, end_issue=end,
            min_train_draws=int(min_train), retrain_interval=int(retrain),
        )
        try:
            kwargs = {"min_train_draws": int(min_train)} if model_name == "xgboost" else {}
            model = registry.build_model(model_name, **kwargs)
            res = run_walk_forward(model, df, cfg)
            rnd = run_walk_forward(registry.build_model("random"), df, cfg)
            exp_id = _record_experiment(model, model_name, cfg, res)
            st.session_state["lab"] = {
                "model": model_name, "res": res, "rnd": rnd, "cfg": cfg,
                "exp_id": exp_id,
            }
        except Exception as exc:  # noqa: BLE001
            st.error(f"实验失败：{exc}")

# ---------------- 结果 ----------------
lab = st.session_state.get("lab")
if lab:
    res, rnd = lab["res"], lab["rnd"]
    if res.empty:
        st.warning("无可用测试期（训练期不足或区间无效）。")
        st.stop()

    st.divider()
    st.subheader(f"结果：{lab['model']}（{len(res)} 期）")

    # 概率类指标（若模型提供概率）
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("红 Brier", f"{res['red_brier'].mean():.5f}" if res["red_brier"].notna().any() else "无概率")
    m2.metric("红 LogLoss", f"{res['red_logloss'].mean():.5f}" if res["red_logloss"].notna().any() else "无概率")
    m3.metric("红 Top10 命中", f"{res['red_top10_hits'].mean():.4f}")
    m4.metric("蓝 Top1 命中率", f"{res['blue_top1_hit'].mean():.4f}")

    # 与随机配对
    st.write("**对随机基准的配对比较（区块 Bootstrap 95% CI）**")
    rows = []
    for metric in ["red_brier", "red_logloss", "blue_brier", "blue_logloss",
                   "red_top6_hits", "red_top10_hits", "blue_top1_hit"]:
        d = paired_diff(res, rnd, metric)
        if d.size == 0:
            continue
        mean, lo, hi, se = block_bootstrap_stats(d, n_boot=1500, seed=20261207)
        rows.append({
            "指标": metric, "均值差": mean, "CI下限": lo, "CI上限": hi,
            "CI排除0": bool(lo > 0 or hi < 0),
        })
    st.dataframe(pd.DataFrame(rows).round(5), width="stretch", hide_index=True)

    # 滚动表现
    st.write("**红球 Top10 命中（逐期）**")
    fig = px.line(
        res, x="issue", y="red_top10_hits",
        title="逐期红球 Top10 命中数",
        labels={"issue": "期号", "red_top10_hits": "Top10 命中数"},
    )
    # 叠加随机基准
    merged = res[["issue", "red_top10_hits"]].merge(
        rnd[["issue", "red_top10_hits"]], on="issue", suffixes=("_模型", "_随机")
    )
    fig2 = px.line(
        merged.reset_index(), x="issue", y=["red_top10_hits_模型", "red_top10_hits_随机"],
        title="模型 vs 随机：逐期 Top10 命中",
    )
    st.plotly_chart(fig2, width="stretch")
    st.caption(
        "若两条曲线长期交织，说明模型未产生稳定优势。"
        "本实验为开发区间快速验证，不代表最终结论。"
    )
    if lab.get("exp_id"):
        st.success(f"实验已归档到 model_experiments（记录 #{lab['exp_id']}）")

# ---------------- 历史实验记录 ----------------
st.divider()
st.subheader("实验记录（model_experiments）")
try:
    from src.persistence import sqlite

    exps = sqlite.list_experiments(limit=20)
except Exception as exc:  # noqa: BLE001
    exps = []
    st.info(f"读取实验记录失败：{exc}")

if not exps:
    st.caption("尚无实验记录。运行实验后会自动写入，便于对比与追溯。")
else:
    exp_rows = [{
        "记录": e["id"],
        "名称": e["name"],
        "模型": e["model_type"],
        "测试区间": e["test_range"],
        "代码版本": e["code_version"],
        "时间": e["created_at"],
    } for e in exps]
    st.dataframe(pd.DataFrame(exp_rows), width="stretch", hide_index=True)
