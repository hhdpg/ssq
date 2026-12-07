"""自动化报告生成（文档 §13 阶段6：自动报告）。

生成 Markdown 报告：数据更新情况、预测核对台账、模型近期表现摘要。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import get_settings, ensure_parent
from src.persistence import sqlite


def _fmt_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _settled_summary() -> tuple[pd.DataFrame, dict]:
    runs = sqlite.list_prediction_runs(limit=1000)
    if not runs:
        return pd.DataFrame(), {}
    rows = []
    for run in runs:
        cands = sqlite.get_run_candidates(run["id"])
        settled = [c for c in cands if c.get("settled_at")]
        if not settled:
            continue
        for c in settled:
            rows.append({
                "run_id": run["id"],
                "target_issue": run["target_issue"],
                "model": run["model_name"],
                "red_hits": c["red_hit_count"],
                "blue_hit": c["blue_hit"],
                "prize": c["prize_tier"],
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df, {}
    stats = {
        "candidates": len(df),
        "avg_red_hits": float(df["red_hits"].mean()),
        "blue_hit_rate": float(df["blue_hit"].mean()),
        "tiers": df["prize"].value_counts().to_dict(),
    }
    return df, stats


def build_report() -> str:
    settings = get_settings()
    lines = [f"# 双色球平台运行报告", "", f"- 生成时间：{_fmt_ts()}", ""]

    # 数据
    draws_path = settings.path("draws_parquet")
    if draws_path.exists():
        df = pd.read_parquet(draws_path)
        lines += [
            "## 数据概览", "",
            f"- 总期数：{len(df):,}",
            f"- 覆盖：{df['issue'].min()} – {df['issue'].max()}",
            f"- 数据截止：{df['issue'].max()}", "",
        ]
    else:
        lines += ["## 数据概览", "", "- 暂无数据", ""]

    # 预测台账
    lines += ["## 预测核对台账", ""]
    ledger, stats = _settled_summary()
    if ledger.empty:
        lines += ["- 暂无已核对的预测记录。", ""]
    else:
        lines += [
            f"- 已核对候选数：{stats['candidates']}",
            f"- 平均红球命中：{stats['avg_red_hits']:.4f}（理论 1.0909）",
            f"- 蓝球命中率：{stats['blue_hit_rate']:.4f}（理论 0.0625）",
            f"- 奖级分布：{stats['tiers']}", "",
        ]

    # 运行批次
    runs = sqlite.list_prediction_runs(limit=10)
    lines += ["## 最近预测批次", ""]
    if runs:
        for r in runs:
            lines.append(
                f"- 批次 {r['id']}｜目标期 {r['target_issue']}｜模型 {r['model_name']}"
                f"｜状态 {r['status']}｜{r['created_at']}"
            )
    else:
        lines.append("- 暂无预测批次")
    lines.append("")

    lines += [
        "## 说明", "",
        "- 本报告仅记录运行状态与核对结果，不构成任何中奖预测或收益承诺。",
        "- 历史统计特征不构成未来预测优势；模型须与理论随机基准做样本外比较。",
        "",
    ]
    return "\n".join(lines)


def write_report(path: Path | None = None) -> Path:
    path = ensure_parent(path or get_settings().root / "artifacts/reports/run_report.md")
    path.write_text(build_report(), encoding="utf-8")
    return path
