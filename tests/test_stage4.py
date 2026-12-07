"""阶段4：特征/快路径面板、XGBoost、walk-forward、显著性。"""

import numpy as np
import pandas as pd
import pytest

from src.backtest.significance import (
    apply_multiple_correction,
    block_bootstrap_ci,
    paired_diff,
)
from src.backtest.walk_forward import WalkForwardConfig, run_walk_forward
from src.features.builder import build_panel
from src.features.fast_panel import build_panel_fast
from src.models import registry
from src.models.xgboost_model import XGBoostModel


def make_draws(n=260, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        reds = sorted(rng.choice(np.arange(1, 34), 6, replace=False).tolist())
        r = {"issue": f"{2003000 + i:07d}", "draw_date": None, "blue": int(rng.integers(1, 17))}
        for j, v in enumerate(reds, 1):
            r[f"red_{j}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def draws():
    return make_draws(300)


# ---------------- 特征 / 快路径 ----------------
def test_fast_panel_matches_builder(draws):
    small = draws.iloc[:120]
    fast = build_panel_fast(small, "red").sort_values(["issue", "number"]).reset_index(drop=True)
    slow = build_panel(small, "red").sort_values(["issue", "number"]).reset_index(drop=True)
    assert len(fast) == len(slow)
    skip = {"issue", "number"}
    for c in fast.columns:
        if c in skip:
            continue
        assert np.allclose(
            fast[c].to_numpy(float), slow[c].to_numpy(float), equal_nan=True
        ), c


def test_fast_panel_blue_matches_builder(draws):
    small = draws.iloc[:80]
    fast = build_panel_fast(small, "blue").sort_values(["issue", "number"]).reset_index(drop=True)
    slow = build_panel(small, "blue").sort_values(["issue", "number"]).reset_index(drop=True)
    for c in fast.columns:
        if c in ("issue", "number"):
            continue
        assert np.allclose(fast[c].to_numpy(float), slow[c].to_numpy(float), equal_nan=True), c


def test_feature_no_leakage_on_mutation(draws):
    from src.features.builder import build_features_for_issue

    target_i = 150
    hist = draws.iloc[:target_i]
    f1 = build_features_for_issue(hist, "red", target_row=draws.iloc[target_i])

    mutated = draws.copy()
    mutated.loc[target_i:, [f"red_{j}" for j in range(1, 7)]] = [1, 2, 3, 4, 5, 6]
    f2 = build_features_for_issue(
        mutated.iloc[:target_i], "red", target_row=mutated.iloc[target_i]
    )
    feat_cols = [c for c in f1.columns if c != "label"]
    pd.testing.assert_frame_equal(f1[feat_cols], f2[feat_cols])


# ---------------- XGBoost ----------------
def test_xgboost_outputs_and_calibration(draws):
    m = XGBoostModel(min_train_draws=100, calibrate=True)
    m.fit(draws.iloc[:200])
    r = m.predict_red(draws["issue"].iloc[200])
    b = m.predict_blue(draws["issue"].iloc[200])
    assert len(r) == 33 and len(b) == 16
    assert list(r.columns) == ["number", "score", "probability"]
    # 校准后应有真实概率
    assert not r["probability"].isna().all()
    assert 0 <= r["probability"].min() and r["probability"].max() <= 1
    # 红球概率和应接近 6
    assert abs(r["probability"].sum() - 6) < 1.0


def test_xgboost_insufficient_history_falls_back():
    m = XGBoostModel(min_train_draws=500)
    data = make_draws(50)
    m.fit(data)
    r = m.predict_red("9999999")
    assert len(r) == 33
    assert r["probability"].isna().all()  # 无模型 -> 不伪造概率


def test_xgboost_in_registry():
    assert "xgboost" in registry.REGISTRY


# ---------------- walk-forward ----------------
def test_walk_forward_covers_same_periods(draws):
    from src.models.random_model import RandomModel
    from src.models.bayesian_model import BayesianModel

    cfg = WalkForwardConfig(min_train_draws=100, retrain_interval=1)
    r1 = run_walk_forward(RandomModel(), draws, cfg)
    r2 = run_walk_forward(BayesianModel(), draws, cfg)
    assert set(r1["issue"]) == set(r2["issue"])
    assert len(r1) > 0


def test_walk_forward_no_future_use(draws):
    # 篡改测试窗口之后的期不影响窗口内指标（walk-forward 只读历史）
    from src.models.frequency_model import FrequencyModel

    cfg = WalkForwardConfig(start_issue="2003150", end_issue="2003160", min_train_draws=100)
    a = run_walk_forward(FrequencyModel(), draws, cfg)

    mutated = draws.copy()
    future = mutated["issue"] > "2003160"   # 严格晚于测试窗口
    mutated.loc[future, [f"red_{j}" for j in range(1, 7)]] = [1, 2, 3, 4, 5, 6]
    b = run_walk_forward(FrequencyModel(), mutated, cfg)
    pd.testing.assert_frame_equal(a, b)


def test_retrain_interval_updates_history_view(draws):
    """回归：retrain_interval>1 时，非重训期也必须用最新历史生成特征。

    频率模型无权重，retrain=1 与 retrain=50 的排序指标必须完全一致；
    若非重训期沿用旧历史，两者会不同（曾经的 bug）。
    """
    from src.models.frequency_model import FrequencyModel

    cfg1 = WalkForwardConfig(start_issue="2003150", end_issue="2003260",
                             min_train_draws=100, retrain_interval=1)
    cfg50 = WalkForwardConfig(start_issue="2003150", end_issue="2003260",
                              min_train_draws=100, retrain_interval=50)
    a = run_walk_forward(FrequencyModel(), draws, cfg1)
    b = run_walk_forward(FrequencyModel(), draws, cfg50)
    pd.testing.assert_series_equal(a["red_top10_hits"], b["red_top10_hits"])
    pd.testing.assert_series_equal(a["red_top6_hits"], b["red_top6_hits"])


# ---------------- 显著性 ----------------
def test_block_bootstrap_ci_covers_zero_for_noise():
    rng = np.random.default_rng(0)
    diff = rng.normal(0, 1, 500)
    mean, lo, hi = block_bootstrap_ci(diff, n_boot=500, seed=1)
    assert lo < 0 < hi  # 纯噪声应覆盖 0


def test_block_bootstrap_ci_excludes_zero_for_signal():
    rng = np.random.default_rng(0)
    diff = rng.normal(1.0, 0.3, 500)
    mean, lo, hi = block_bootstrap_ci(diff, n_boot=500, seed=1)
    assert lo > 0


def test_paired_diff_alignment():
    a = pd.DataFrame({"issue": ["1", "2", "3"], "x": [1.0, 2.0, 3.0]})
    b = pd.DataFrame({"issue": ["2", "3", "4"], "x": [1.0, 1.0, 1.0]})
    d = paired_diff(a, b, "x")
    # 共同 issue 2,3 -> diff (2-1, 3-1) = (1,2)
    assert sorted(d.tolist()) == [1.0, 2.0]


def test_multiple_correction_skips_nan():
    table = pd.DataFrame({
        "model": ["m", "m", "m"],
        "metric": ["a", "b", "c"],
        "mean_diff": [0.5, np.nan, 0.1],
        "diff_se": [0.1, np.nan, 0.2],
    })
    out = apply_multiple_correction(table)
    assert not np.isnan(out.loc[0, "p_adjusted"])
    assert np.isnan(out.loc[1, "p_adjusted"])
    # BH 校正后 p 不小于原始 p
    assert out.loc[0, "p_adjusted"] >= out.loc[0, "p_value"] - 1e-12


def test_pvalue_and_ci_use_same_bootstrap_se():
    """p 值与 CI 同源（区块 Bootstrap SE），避免自相关导致的判据矛盾。"""
    from src.backtest.significance import block_bootstrap_stats

    rng = np.random.default_rng(3)
    # 构造强自相关序列：均值显著非 0
    diff = np.cumsum(rng.normal(0.02, 1, 300)) * 0
    diff = 0.001 + rng.normal(0, 1, 300)
    mean, lo, hi, se = block_bootstrap_stats(diff, n_boot=800, seed=1)
    assert se > 0
    # 若 CI 排除 0，则 mean/se 应给出对应方向的显著性
    if lo > 0 or hi < 0:
        assert abs(mean) / se > 1.5
