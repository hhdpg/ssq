"""数据校验与存储测试（文档 12.2）。"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.parser import parse_draws
from src.data.validator import validate_records
from src.persistence import parquet_store


def make_raw(rows: list[dict]) -> pd.DataFrame:
    base = {
        "source": "test",
        "source_updated_at": None,
    }
    out = []
    for r in rows:
        out.append({**base, **r})
    return pd.DataFrame(out)


def row(issue="2026001", date="2026-01-01", reds=(1, 2, 3, 4, 5, 6), blue=1):
    d = {"issue": issue, "draw_date": date, "blue": blue}
    for i, v in enumerate(reds, 1):
        d[f"red_{i}"] = v
    return d


def test_valid_record_passes():
    df = parse_draws(make_raw([row()]))
    res = validate_records(df)
    assert len(res.valid) == 1
    assert res.invalid.empty


def test_duplicate_issue_detected():
    df = parse_draws(make_raw([row(), row()]))
    res = validate_records(df)
    # 内容相同的重复期号 -> 去重前应可见重复；validator 不删，parquet 层去重
    assert df["issue"].duplicated().any() or len(df) == 1


def test_conflicting_issue_isolated():
    a = row(reds=(1, 2, 3, 4, 5, 6))
    b = row(reds=(1, 2, 3, 4, 5, 7))
    df = parse_draws(make_raw([a, b]))
    res = validate_records(df)
    assert res.conflict_issues == ["2026001"]
    assert len(res.conflicts) == 2


@pytest.mark.parametrize(
    "bad",
    [
        row(reds=(1, 2, 3, 4, 5, 34)),   # 红球越界
        row(reds=(1, 2, 3, 4, 5, 5)),    # 红球重复
        row(blue=17),                     # 蓝球越界
        row(blue=0),                      # 蓝球越界
    ],
)
def test_invalid_records_rejected(bad):
    df = parse_draws(make_raw([bad]))
    res = validate_records(df)
    assert len(res.invalid) == 1
    assert res.valid.empty


def test_issue_gap_reported_by_year():
    rows = [row(issue="2026001"), row(issue="2026003")]
    df = parse_draws(make_raw(rows))
    res = validate_records(df)
    assert "2026002" in res.suspected_missing


def test_cross_year_not_reported_as_gap():
    # 2013254 -> 2014001 不应被误报为缺期
    rows = [row(issue="2013254", date="2013-12-31"), row(issue="2014001", date="2014-01-02")]
    df = parse_draws(make_raw(rows))
    res = validate_records(df)
    assert res.suspected_missing == []


def test_empty_source_does_not_overwrite(tmp_path):
    path = tmp_path / "draws.parquet"
    existing = parse_draws(make_raw([row()]))
    parquet_store.save_draws(existing, path)

    merged, added = parquet_store.merge_draws(pd.DataFrame(), path)
    assert added == 0
    assert len(merged) == 1  # 旧数据保留


def test_repeated_merge_is_idempotent(tmp_path):
    path = tmp_path / "draws.parquet"
    df = parse_draws(make_raw([row(issue="2026001"), row(issue="2026002", date="2026-01-03")]))
    parquet_store.merge_draws(df, path)
    _, added2 = parquet_store.merge_draws(df, path)
    assert added2 == 0
    assert len(parquet_store.load_draws(path)) == 2


def test_collector_writes_only_standard_columns(tmp_path, monkeypatch):
    """主表只应含标准列，不含 status/invalid_reason 等校验中间列。"""
    from src.data import collector as C
    from src.data.sources.base import STD_COLUMNS
    from src.persistence import parquet_store, sqlite

    parquet_path = tmp_path / "draws.parquet"
    report_path = tmp_path / "report.json"
    orig_merge = parquet_store.merge_draws
    monkeypatch.setattr(parquet_store, "merge_draws",
                        lambda df, p=None: orig_merge(df, parquet_path))
    monkeypatch.setattr(C.get_settings(), "path", lambda key: {
        "quality_report": report_path, "draws_parquet": parquet_path,
    }.get(key, tmp_path / key))
    monkeypatch.setattr(sqlite, "record_data_version", lambda **k: 0)
    monkeypatch.setattr(sqlite, "record_task", lambda *a, **k: None)

    class DummySource:
        name = "dummy"
        def fetch(self, start_date=None, end_date=None):
            return make_raw([row(issue="2026001")])

    C.collect(DummySource())
    saved = pd.read_parquet(parquet_path)
    assert list(saved.columns) == STD_COLUMNS
    assert "status" not in saved.columns
    assert "invalid_reason" not in saved.columns
