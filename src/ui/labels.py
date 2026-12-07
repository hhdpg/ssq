"""表格列名中文化：统一把内部英文字段映射为中文展示名。

只影响展示，不改数据本身。未在映射表中的列保持原名。
"""

from __future__ import annotations

import pandas as pd

# 内部字段 -> 中文展示名
COLUMN_CN: dict[str, str] = {
    # 通用
    "issue": "期号",
    "draw_date": "开奖日期",
    "number": "号码",
    "source": "数据来源",
    "red_1": "红1",
    "red_2": "红2",
    "red_3": "红3",
    "red_4": "红4",
    "red_5": "红5",
    "red_6": "红6",
    "blue": "蓝球",
    # 频率
    "count_all": "全历史次数",
    "rate_all": "全历史频率",
    "theory_prob": "理论概率",
    "deviation": "偏差",
    "z_score": "标准化偏差",
    "ci_low": "置信下限",
    "ci_high": "置信上限",
    "count": "出现次数",
    "rate": "频率",
    "available_draws": "可用期数",
    # 遗漏
    "current_omission": "当前遗漏",
    "max_gap": "最大间隔",
    "mean_gap": "平均间隔",
    "median_gap": "中位间隔",
    "gap_quantile": "遗漏分位",
    "gap_samples": "间隔样本数",
    "gap_bucket": "遗漏区间",
    "n_samples": "样本数",
    "appear_count": "出现次数",
    "appear_rate": "出现率",
    # 共现
    "a": "号码A",
    "b": "号码B",
    "obs_count": "观测次数",
    "expected_count": "期望次数",
    "ratio": "观测/期望",
    "p_value": "p值",
    "p_adjusted": "校正后p值",
    "significant": "显著",
    # 结构
    "metric": "指标",
    "mean": "均值",
    "std": "标准差",
    "min": "最小",
    "max": "最大",
    "q25": "25分位",
    "q50": "中位数",
    "q75": "75分位",
    "sum": "和值",
    "span": "跨度",
    "odd_count": "奇数个数",
    "even_count": "偶数个数",
    "big_count": "大号个数",
    "small_count": "小号个数",
    "zone1": "一区个数",
    "zone2": "二区个数",
    "zone3": "三区个数",
    "consecutive_pairs": "连号对数",
    "same_tail_pairs": "同尾对数",
    "overlap_prev": "与上期重合",
    # 回测
    "model": "模型",
    "n_periods": "期数",
    "mean_diff": "均值差",
    "direction": "结论",
    "ci_excludes_zero": "CI排除0",
    "significant_adjusted": "校正后显著",
    "model_mean": "模型均值",
    "random_mean": "随机均值",
    "diff_se": "标准误",
    "lower_is_better": "越小越好",
    "red_brier": "红Brier",
    "red_logloss": "红LogLoss",
    "blue_brier": "蓝Brier",
    "blue_logloss": "蓝LogLoss",
    "red_top6_hits": "红Top6命中",
    "red_top10_hits": "红Top10命中",
    "red_mean_rank": "红平均排名",
    "blue_top1_hit": "蓝Top1命中",
    "blue_top3_hits": "蓝Top3命中",
    # 预测评分
    "score": "模型分数",
    "probability": "概率",
    "run_id": "批次",
    "candidate_no": "序号",
    "status": "状态",
    "created_at": "生成时间",
    "target_issue": "目标期",
    "model_name": "模型",
}

# 结构指标值的中文名（用于直方图标题等）
METRIC_CN: dict[str, str] = {
    "sum": "和值",
    "span": "跨度",
    "odd_count": "奇数个数",
    "big_count": "大号个数",
    "zone1": "一区个数",
    "zone2": "二区个数",
    "zone3": "三区个数",
    "consecutive_pairs": "连号对数",
    "same_tail_pairs": "同尾对数",
    "overlap_prev": "与上期重合数",
}


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """返回列名已中文化的副本（不改原表）。"""
    return df.rename(columns={c: COLUMN_CN.get(c, c) for c in df.columns})
