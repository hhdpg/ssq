"""开奖核对与奖级（文档 §8.4）。

双色球奖级（现行规则，单式）：
- 一等奖：6红 + 蓝
- 二等奖：6红 + 不中蓝
- 三等奖：5红 + 蓝
- 四等奖：5红 + 不中蓝  或  4红 + 蓝
- 五等奖：4红 + 不中蓝  或  3红 + 蓝
- 六等奖：2红 + 蓝       或  1红 + 蓝  或  0红 + 蓝

注意：奖级规则历史上有变更；此处按"现行规则"计算，报告中注明口径。
仅用于研究档案，不计算奖金 ROI（缺真实历史奖金数据）。
"""

from __future__ import annotations

import pandas as pd

from src.persistence import sqlite
from src.utils.logging import get_logger

logger = get_logger(__name__)

RED_COLS = [f"red_{i}" for i in range(1, 7)]


def prize_tier(red_hits: int, blue_hit: bool) -> str:
    """按现行双色球规则返回奖级字符串；未中奖返回 '未中奖'。"""
    if red_hits == 6:
        return "一等奖" if blue_hit else "二等奖"
    if red_hits == 5:
        return "三等奖" if blue_hit else "四等奖"
    if red_hits == 4:
        return "四等奖" if blue_hit else "五等奖"
    if red_hits == 3:
        return "五等奖" if blue_hit else "未中奖"
    # <=2 红：仅命中蓝球有六等奖
    if blue_hit:
        return "六等奖"
    return "未中奖"


def count_red_hits(pred_reds: list[int], draw_row: pd.Series) -> int:
    actual = set(int(draw_row[c]) for c in RED_COLS)
    return len(set(pred_reds) & actual)


def settle_run(run_id: int, draws: pd.DataFrame) -> dict:
    """对单个预测批次，按目标期真实开奖回填所有候选。返回汇总。"""
    run_candidates = sqlite.get_run_candidates(run_id)
    if not run_candidates:
        return {"run_id": run_id, "settled": 0, "note": "no candidates"}

    # 取目标期（从 run 记录）
    with sqlite.connect() as conn:
        row = conn.execute(
            "SELECT target_issue FROM prediction_runs WHERE id=?", (run_id,)
        ).fetchone()
    if row is None:
        return {"run_id": run_id, "settled": 0, "note": "run not found"}
    target = row[0]

    draw_match = draws[draws["issue"] == target]
    if draw_match.empty:
        return {"run_id": run_id, "target_issue": target, "status": "NO_DRAW",
                "settled": 0}
    draw = draw_match.iloc[0]
    actual_blue = int(draw["blue"])

    settled = 0
    for cand in run_candidates:
        if cand.get("settled_at") is not None:
            continue
        rh = count_red_hits(cand["red_numbers"], draw)
        bh = int(int(cand["blue_number"]) == actual_blue)
        tier = prize_tier(rh, bool(bh))
        sqlite.settle_candidate(cand["id"], rh, bh, tier)
        settled += 1

    sqlite.mark_run_status(run_id, "SETTLED")
    logger.info("settled run=%s issue=%s candidates=%d", run_id, target, settled)
    return {"run_id": run_id, "target_issue": target, "settled": settled,
            "actual_red": sorted(int(draw[c]) for c in RED_COLS),
            "actual_blue": actual_blue}


def settle_all(draws: pd.DataFrame) -> list[dict]:
    """对所有含未结算候选的批次执行核对。"""
    pending = sqlite.get_uns_bettled_runs()
    run_ids = sorted({p["run_id"] for p in pending})
    results = [settle_run(rid, draws) for rid in run_ids]
    return results
