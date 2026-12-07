"""SQLite 元数据存储：数据版本、任务状态等。

阶段1 仅建表并落地 data_versions；预测相关表在此预留 schema（阶段3 起使用）。
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from src.config import get_settings, ensure_parent
from src.utils.logging import get_logger

logger = get_logger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS data_versions (
    version_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    max_issue      TEXT NOT NULL,
    valid_count    INTEGER NOT NULL,
    total_count    INTEGER NOT NULL,
    invalid_count  INTEGER NOT NULL,
    conflict_count INTEGER NOT NULL,
    missing_count  INTEGER NOT NULL,
    report_path    TEXT,
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS task_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_name   TEXT NOT NULL,
    status      TEXT NOT NULL,
    detail      TEXT,
    created_at  TEXT NOT NULL
);

-- 预测批次：快照不可覆盖，纠错另开新 run
CREATE TABLE IF NOT EXISTS prediction_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    target_issue    TEXT NOT NULL,
    data_cutoff_issue TEXT NOT NULL,
    model_name      TEXT NOT NULL,
    model_version   TEXT NOT NULL,
    data_version    TEXT,
    config_json     TEXT NOT NULL,
    seed            INTEGER NOT NULL,
    status          TEXT NOT NULL DEFAULT 'GENERATED',
    created_at      TEXT NOT NULL
);

-- 候选组合：开奖后回填命中；原始号码永不被修改
CREATE TABLE IF NOT EXISTS prediction_candidates (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              INTEGER NOT NULL,
    candidate_no        INTEGER NOT NULL,
    red_numbers_json    TEXT NOT NULL,
    blue_number         INTEGER NOT NULL,
    score               REAL,
    strategy            TEXT,
    red_hit_count       INTEGER,
    blue_hit            INTEGER,
    prize_tier          TEXT,
    settled_at          TEXT,
    FOREIGN KEY (run_id) REFERENCES prediction_runs(id)
);

-- 实验元数据（模型实验室）
CREATE TABLE IF NOT EXISTS model_experiments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    model_type      TEXT NOT NULL,
    params_json     TEXT,
    train_range     TEXT,
    valid_range     TEXT,
    test_range      TEXT,
    metrics_json    TEXT,
    code_version    TEXT,
    created_at      TEXT NOT NULL
);
"""


# 防止快照被覆盖：候选表禁止 UPDATE 原始号码字段
TRIGGER_GUARD = """
CREATE TRIGGER IF NOT EXISTS no_update_candidate_numbers
BEFORE UPDATE OF red_numbers_json, blue_number, run_id, candidate_no
ON prediction_candidates
BEGIN
    SELECT RAISE(ABORT, 'prediction snapshot is immutable');
END;
"""


def db_path() -> Path:
    return get_settings().path("db_path")


@contextmanager
def connect():
    path = ensure_parent(db_path())
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        conn.executescript(TRIGGER_GUARD)
        yield conn
        conn.commit()
    finally:
        conn.close()


def record_data_version(
    max_issue: str,
    valid_count: int,
    total_count: int,
    invalid_count: int,
    conflict_count: int,
    missing_count: int,
    report_path: str,
) -> int:
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO data_versions
               (max_issue, valid_count, total_count, invalid_count,
                conflict_count, missing_count, report_path, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                max_issue, valid_count, total_count, invalid_count,
                conflict_count, missing_count, report_path,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        vid = cur.lastrowid
    logger.info("recorded data version %s (max_issue=%s)", vid, max_issue)
    return vid


def record_task(task_name: str, status: str, detail: str = "") -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO task_runs (task_name, status, detail, created_at) VALUES (?, ?, ?, ?)",
            (task_name, status, detail, datetime.now().isoformat(timespec="seconds")),
        )


# ---------------------------------------------------------------------------
# 预测快照
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def create_prediction_run(
    target_issue: str,
    data_cutoff_issue: str,
    model_name: str,
    model_version: str,
    data_version: str | None,
    config_json: str,
    seed: int,
) -> int:
    """写入一个新预测批次，返回 run_id。只插入，不覆盖历史。"""
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO prediction_runs
               (target_issue, data_cutoff_issue, model_name, model_version,
                data_version, config_json, seed, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'GENERATED', ?)""",
            (target_issue, data_cutoff_issue, model_name, model_version,
             data_version, config_json, seed, _now()),
        )
        run_id = cur.lastrowid
    logger.info("created prediction run %s -> issue %s", run_id, target_issue)
    return run_id


def add_prediction_candidates(run_id: int, candidates: list[dict]) -> None:
    """批量写入候选。candidates: [{candidate_no, red_numbers(list), blue_number, score, strategy}]"""
    import json as _json

    with connect() as conn:
        conn.executemany(
            """INSERT INTO prediction_candidates
               (run_id, candidate_no, red_numbers_json, blue_number, score, strategy)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [
                (
                    run_id, c["candidate_no"], _json.dumps(c["red_numbers"]),
                    c["blue_number"], c.get("score"), c.get("strategy"),
                )
                for c in candidates
            ],
        )


def get_uns_bettled_runs() -> list[dict]:
    """返回尚含未结算候选的批次的候选明细（用于开奖核对）。"""
    import json as _json

    query = """
        SELECT c.id, c.run_id, r.target_issue, c.candidate_no,
               c.red_numbers_json, c.blue_number
        FROM prediction_candidates c
        JOIN prediction_runs r ON r.id = c.run_id
        WHERE c.settled_at IS NULL
    """
    with connect() as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(query)
        rows = [dict(r) for r in cur.fetchall()]
    for r in rows:
        r["red_numbers"] = _json.loads(r["red_numbers_json"])
    return rows


def settle_candidate(candidate_id: int, red_hit_count: int, blue_hit: int,
                     prize_tier: str | None) -> None:
    """回填开奖结果到候选（仅允许更新命中相关字段，号码不可改）。"""
    with connect() as conn:
        conn.execute(
            """UPDATE prediction_candidates
               SET red_hit_count=?, blue_hit=?, prize_tier=?, settled_at=?
               WHERE id=? AND settled_at IS NULL""",
            (red_hit_count, blue_hit, prize_tier, _now(), candidate_id),
        )


def mark_run_status(run_id: int, status: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE prediction_runs SET status=? WHERE id=?", (status, run_id))


def list_prediction_runs(limit: int = 100) -> list[dict]:
    with connect() as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM prediction_runs ORDER BY id DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in cur.fetchall()]


def get_run_candidates(run_id: int) -> list[dict]:
    import json as _json

    with connect() as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM prediction_candidates WHERE run_id=? ORDER BY candidate_no",
            (run_id,),
        )
        rows = [dict(r) for r in cur.fetchall()]
    for r in rows:
        r["red_numbers"] = _json.loads(r["red_numbers_json"])
    return rows


def record_experiment(
    name: str, model_type: str, params_json: str,
    train_range: str = "", valid_range: str = "", test_range: str = "",
    metrics_json: str = "", code_version: str = "",
) -> int:
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO model_experiments
               (name, model_type, params_json, train_range, valid_range,
                test_range, metrics_json, code_version, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (name, model_type, params_json, train_range, valid_range,
             test_range, metrics_json, code_version, _now()),
        )
    return cur.lastrowid


def list_experiments(limit: int = 100) -> list[dict]:
    """返回最近的实验记录，新→旧。"""
    with connect() as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM model_experiments ORDER BY id DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in cur.fetchall()]
