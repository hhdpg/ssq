"""防泄漏测试（文档 §12.3）。

核心：修改目标期及未来期的开奖号码后，目标期特征/模型预测必须完全不变。
若变化说明存在未来数据泄漏。
"""

import numpy as np
import pandas as pd

from src.data.timeline import history_before
from src.models.frequency_model import FrequencyModel


def make_df(n=50, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        reds = sorted(rng.choice(np.arange(1, 34), 6, replace=False).tolist())
        r = {"issue": f"{2003000 + i:07d}", "draw_date": None, "blue": int(rng.integers(1, 17))}
        for j, v in enumerate(reds, 1):
            r[f"red_{j}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


def test_future_mutation_does_not_change_past_history():
    df = make_df(80)
    target_idx = 60
    target_issue = df["issue"].iloc[target_idx]

    hist_before = history_before(df, target_issue)

    # 篡改目标期与之后所有期的号码
    mutated = df.copy()
    mutated.loc[target_idx:, ["red_1", "red_2", "red_3", "red_4", "red_5", "red_6"]] = [1, 2, 3, 4, 5, 6]
    mutated.loc[target_idx:, "blue"] = 1

    hist_after = history_before(mutated, target_issue)
    pd.testing.assert_frame_equal(hist_before, hist_after)


def test_model_prediction_invariant_to_future():
    df = make_df(100)
    target_idx = 70
    target_issue = df["issue"].iloc[target_idx]

    m1 = FrequencyModel()
    m1.fit(history_before(df, target_issue))
    p1 = m1.predict_red(target_issue)

    mutated = df.copy()
    mutated.loc[target_idx:, [f"red_{i}" for i in range(1, 7)]] = [1, 2, 3, 4, 5, 6]
    m2 = FrequencyModel()
    m2.fit(history_before(mutated, target_issue))
    p2 = m2.predict_red(target_issue)

    pd.testing.assert_frame_equal(p1, p2)


def test_evaluator_only_uses_past():
    # 评估目标期的预测应只依赖更早历史；篡改未来期不改变该期指标
    from src.backtest.evaluator import evaluate_model

    df = make_df(120, seed=3)
    start = df["issue"].iloc[90]
    end = df["issue"].iloc[95]
    r1 = evaluate_model(FrequencyModel(), df, start_issue=start, end_issue=end, min_train_draws=10)

    mutated = df.copy()
    future = mutated["issue"] > end
    mutated.loc[future, [f"red_{i}" for i in range(1, 7)]] = [1, 2, 3, 4, 5, 6]
    r2 = evaluate_model(FrequencyModel(), mutated, start_issue=start, end_issue=end, min_train_draws=10)

    pd.testing.assert_frame_equal(r1, r2)
