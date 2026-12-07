"""阶段6：预测快照、开奖核对、奖级、备份、报告、自动化。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.persistence import sqlite
from src.prediction.reconcile import count_red_hits, prize_tier


@pytest.fixture
def tmp_db(monkeypatch):
    tmp = tempfile.mktemp(suffix=".sqlite")
    monkeypatch.setattr(sqlite, "db_path", lambda: Path(tmp))
    yield Path(tmp)
    if Path(tmp).exists():
        Path(tmp).unlink()


# ---------------- 奖级 ----------------
@pytest.mark.parametrize("rh,bh,tier", [
    (6, True, "一等奖"), (6, False, "二等奖"),
    (5, True, "三等奖"), (5, False, "四等奖"),
    (4, True, "四等奖"), (4, False, "五等奖"),
    (3, True, "五等奖"), (3, False, "未中奖"),
    (2, True, "六等奖"), (1, True, "六等奖"), (0, True, "六等奖"),
    (2, False, "未中奖"), (0, False, "未中奖"),
])
def test_prize_tier(rh, bh, tier):
    assert prize_tier(rh, bh) == tier


def test_count_red_hits():
    draw = pd.Series({
        "red_1": 1, "red_2": 6, "red_3": 7, "red_4": 10, "red_5": 12, "red_6": 18,
    })
    assert count_red_hits([1, 6, 7, 10, 12, 18], draw) == 6
    assert count_red_hits([1, 2, 3, 4, 5, 6], draw) == 2
    assert count_red_hits([20, 21, 22, 23, 24, 25], draw) == 0


# ---------------- 快照持久化 ----------------
def test_snapshot_immutable(tmp_db):
    rid = sqlite.create_prediction_run("2026141", "2026140", "bayesian", "v1", "2026140", "{}", 42)
    sqlite.add_prediction_candidates(rid, [
        {"candidate_no": 1, "red_numbers": [1, 2, 3, 4, 5, 6], "blue_number": 1,
         "score": 0.1, "strategy": "x"},
    ])
    with pytest.raises(Exception):
        with sqlite.connect() as conn:
            conn.execute(
                "UPDATE prediction_candidates SET red_numbers_json='[7]' WHERE run_id=?",
                (rid,),
            )


def test_settle_backfills_not_overwrites_numbers(tmp_db):
    rid = sqlite.create_prediction_run("2026141", "2026140", "bayesian", "v1", None, "{}", 42)
    sqlite.add_prediction_candidates(rid, [
        {"candidate_no": 1, "red_numbers": [1, 2, 3, 4, 5, 6], "blue_number": 1,
         "score": 0.1, "strategy": "x"},
    ])
    c = sqlite.get_run_candidates(rid)[0]
    sqlite.settle_candidate(c["id"], 3, 1, "五等奖")
    c2 = sqlite.get_run_candidates(rid)[0]
    assert c2["red_numbers"] == [1, 2, 3, 4, 5, 6]   # 号码不变
    assert c2["red_hit_count"] == 3 and c2["blue_hit"] == 1
    assert c2["prize_tier"] == "五等奖"


def test_new_run_does_not_overwrite_old(tmp_db):
    r1 = sqlite.create_prediction_run("2026141", "2026140", "bayesian", "v1", None, "{}", 1)
    r2 = sqlite.create_prediction_run("2026141", "2026140", "bayesian", "v1", None, "{}", 2)
    assert r1 != r2
    runs = sqlite.list_prediction_runs()
    assert len(runs) == 2


# ---------------- 生成+核对 集成 ----------------
def test_generate_and_settle_integration(tmp_db, monkeypatch):
    import src.prediction.service as svc
    import src.prediction.reconcile as rec

    # 构造小型开奖数据
    rows = []
    for i in range(1, 40):
        reds = sorted(((i * 3 + j) % 33) + 1 for j in range(6))
        reds = sorted(set(reds))
        while len(reds) < 6:
            reds.append(len(reds) + 20)
        rows.append({
            "issue": f"{2026000 + i:07d}", "draw_date": None, "blue": (i % 16) + 1,
            **{f"red_{j}": reds[j - 1] for j in range(1, 7)},
        })
    df = pd.DataFrame(rows)

    target = df["issue"].iloc[-1]
    cutoff = df["issue"].iloc[-2]
    run = svc.generate_prediction(target, cutoff, "bayesian", candidate_count=3,
                                  seed=1, uniform=True, draws=df)
    assert run.run_id > 0
    runs = sqlite.list_prediction_runs()
    assert runs[0]["status"] == "GENERATED"

    res = rec.settle_run(run.run_id, df)
    assert res["settled"] == 3
    assert sqlite.list_prediction_runs()[0]["status"] == "SETTLED"
    cands = sqlite.get_run_candidates(run.run_id)
    assert all(c["settled_at"] is not None for c in cands)


def test_generate_rejects_bad_cutoff(tmp_db):
    import src.prediction.service as svc
    rows = [{"issue": f"{2026000+i:07d}", "draw_date": None, "blue": 1,
             **{f"red_{j}": j for j in range(1, 7)}} for i in range(1, 20)]
    df = pd.DataFrame(rows)
    with pytest.raises(ValueError):
        svc.generate_prediction("2026005", "2026010", "bayesian", draws=df)


# ---------------- 实验记录（P1 闭环）----------------
def test_record_and_list_experiment(tmp_db):
    import json

    eid = sqlite.record_experiment(
        name="frequency-2026001-2026100",
        model_type="frequency",
        params_json=json.dumps({"window": 30}),
        train_range="<2026001",
        test_range="2026001..2026100",
        metrics_json=json.dumps({"red_top10_hits": 1.83}),
        code_version="ssq-lab-1.0",
    )
    assert eid > 0
    exps = sqlite.list_experiments()
    assert len(exps) == 1
    e = exps[0]
    assert e["model_type"] == "frequency"
    assert e["name"] == "frequency-2026001-2026100"
    assert e["test_range"] == "2026001..2026100"
    assert e["code_version"] == "ssq-lab-1.0"
    assert json.loads(e["params_json"])["window"] == 30


def test_list_experiments_order_and_limit(tmp_db):
    for i in range(5):
        sqlite.record_experiment(name=f"e{i}", model_type="random", params_json="{}")
    exps = sqlite.list_experiments(limit=3)
    assert len(exps) == 3
    # 新→旧
    assert exps[0]["name"] == "e4"


def test_experiment_tables_have_no_immutability_requirement(tmp_db):
    # model_experiments 不做不可覆盖约束（实验记录可多次追加），但要能正常插入多条
    a = sqlite.record_experiment(name="a", model_type="random", params_json="{}")
    b = sqlite.record_experiment(name="b", model_type="random", params_json="{}")
    assert a != b
    assert len(sqlite.list_experiments()) == 2
