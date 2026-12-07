"""基线模型测试（阶段3）。"""

import numpy as np
import pandas as pd
import pytest

from src.data.timeline import history_before
from src.models import registry
from src.models.base import make_prediction
from src.models.bayesian_model import BayesianModel
from src.models.frequency_model import FrequencyModel
from src.models.multi_window_model import MultiWindowModel
from src.models.random_model import RandomModel


def make_df(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        reds = sorted(rng.choice(np.arange(1, 34), size=6, replace=False).tolist())
        blue = int(rng.integers(1, 17))
        r = {"issue": f"{2003000 + i:07d}", "draw_date": None, "blue": blue}
        for j, v in enumerate(reds, 1):
            r[f"red_{j}"] = v
        rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def data():
    return make_df(400)


def test_history_before_excludes_target(data):
    cutoff = data["issue"].iloc[250]
    hist = history_before(data, cutoff)
    assert cutoff not in set(hist["issue"])
    assert (hist["issue"] < cutoff).all()


def test_make_prediction_columns_and_na():
    p = make_prediction([1, 2, 3], score=np.array([0.1, 0.2, 0.3]), probability=None)
    assert list(p.columns) == ["number", "score", "probability"]
    assert p["probability"].isna().all()
    assert not p["score"].isna().any()


@pytest.mark.parametrize("name", list(registry.REGISTRY))
def test_model_shapes_and_contract(name, data):
    cutoff = data["issue"].iloc[300]
    m = registry.build_model(name)
    m.fit(history_before(data, cutoff))
    r = m.predict_red(cutoff)
    b = m.predict_blue(cutoff)
    assert len(r) == 33 and len(b) == 16
    for df in (r, b):
        assert list(df.columns) == ["number", "score", "probability"]
        assert df["number"].is_unique


def test_random_is_theoretical_probability(data):
    cutoff = data["issue"].iloc[300]
    m = RandomModel(); m.fit(history_before(data, cutoff))
    r = m.predict_red(cutoff)
    assert (r["probability"] == 6 / 33).all()
    assert (r["score"] == 0).all()


def test_frequency_score_equals_rate(data):
    cutoff = data["issue"].iloc[300]
    hist = history_before(data, cutoff)
    m = FrequencyModel(); m.fit(hist)
    r = m.predict_red(cutoff)
    from collections import Counter

    c = Counter(hist[[f"red_{i}" for i in range(1, 7)]].to_numpy().ravel())
    for _, row in r.iterrows():
        assert abs(row["score"] - c[int(row["number"])] / len(hist)) < 1e-12
    assert r["probability"].isna().all()  # 频率不是概率


def test_frequency_window_uses_recent_only(data):
    cutoff = data["issue"].iloc[300]
    hist = history_before(data, cutoff)
    m = FrequencyModel(window=30); m.fit(hist)
    r = m.predict_red(cutoff)
    from collections import Counter

    c = Counter(hist.iloc[-30:][[f"red_{i}" for i in range(1, 7)]].to_numpy().ravel())
    n1 = r.loc[r.number == 1, "score"].iloc[0]
    assert abs(n1 - c[1] / 30) < 1e-12


def test_bayesian_posterior_sums_to_red_count(data):
    cutoff = data["issue"].iloc[300]
    m = BayesianModel(); m.fit(history_before(data, cutoff))
    r = m.predict_red(cutoff)
    b = m.predict_blue(cutoff)
    assert abs(r["probability"].sum() - 6.0) < 1e-9
    assert abs(b["probability"].sum() - 1.0) < 1e-9


def test_bayesian_prior_equals_theory_on_empty_adjust():
    # 没有样本时后验均值应等于理论概率 6/33（空历史但有正确列）
    m = BayesianModel()
    empty = make_df(400).iloc[:0]
    m.fit(empty)
    r = m.predict_red("9999999")
    assert np.allclose(r["probability"], 6 / 33)


def test_multi_window_uniform_weights_baseline(data):
    cutoff = data["issue"].iloc[300]
    m = MultiWindowModel(); m.fit(history_before(data, cutoff))
    r = m.predict_red(cutoff)
    assert len(r) == 33
    assert r["probability"].isna().all()


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        registry.build_model("nope")


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        RandomModel().predict_red("2026001")
