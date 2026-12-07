"""采集编排：调用数据源 → 解析 → 校验 → 合并入库 → 生成质量报告 → 记录版本。

阶段1 核心流程。区分"取到空数据"和"请求失败"：两者都不得覆盖旧数据。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json

import pandas as pd

from src.config import get_settings, ensure_parent
from src.data.parser import parse_draws
from src.data.validator import validate_records, ValidationResult
from src.data.sources.base import DrawDataSource, STD_COLUMNS
from src.persistence import parquet_store, sqlite
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CollectReport:
    fetched: int = 0
    valid: int = 0
    invalid: int = 0
    conflicts: int = 0
    missing: int = 0
    max_issue: str = ""
    min_issue: str = ""
    added: int = 0
    total_after: int = 0
    cross_source_diff: int = 0
    status: str = "OK"          # OK / EMPTY / ERROR
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "status": self.status,
            "fetched": self.fetched,
            "valid": self.valid,
            "invalid": self.invalid,
            "conflicts": self.conflicts,
            "suspected_missing": self.missing,
            "cross_source_diff": self.cross_source_diff,
            "min_issue": self.min_issue,
            "max_issue": self.max_issue,
            "added": self.added,
            "total_after": self.total_after,
            "notes": self.notes,
        }


def _cross_source_diff(
    hybrid: DrawDataSource,
    parsed: pd.DataFrame,
) -> int:
    """仅当源为 HybridSource 时，核对官方/备用重叠年份的逐期差异条数。

    只对官方源覆盖的年份回拉备用数据比对，避免全量重复请求。
    返回 -1 表示未完成核对（备用源不可用）。
    """
    from src.data.sources.hybrid_source import HybridSource
    from src.data.parser import parse_draws

    if not isinstance(hybrid, HybridSource):
        return 0
    primary_df = hybrid.last_primary_df
    if primary_df is None or primary_df.empty:
        return 0

    years = sorted({i[:4] for i in primary_df["issue"] if isinstance(i, str)})
    if not years:
        return 0
    try:
        backup_raw = hybrid.backup.fetch(
            start_date=f"{years[0]}-01-01", end_date=f"{years[-1]}-12-31"
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("cross-source check skipped: %s", exc)
        return -1
    if backup_raw is None or backup_raw.empty:
        return -1
    backup_df = parse_draws(backup_raw)

    cols = ["red_1", "red_2", "red_3", "red_4", "red_5", "red_6", "blue", "draw_date"]
    o = parse_draws(primary_df).drop_duplicates("issue").set_index("issue")
    b = backup_df.drop_duplicates("issue").set_index("issue")
    common = o.index.intersection(b.index)
    if len(common) == 0:
        return 0
    diff = (o.loc[common, cols].astype(str) != b.loc[common, cols].astype(str)).any(axis=1)
    n = int(diff.sum())
    if n:
        logger.warning("cross-source diff on %d/%d shared issues", n, len(common))
    else:
        logger.info("cross-source check passed: %d shared issues identical", len(common))
    return n


def collect(
    source: DrawDataSource,
    dry_run: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> CollectReport:
    report = CollectReport()
    try:
        raw = source.fetch(start_date=start_date, end_date=end_date)
    except Exception as exc:  # 请求失败：绝不动旧数据
        logger.error("source %s fetch failed: %s", getattr(source, "name", "?"), exc)
        report.status = "ERROR"
        report.notes.append(f"fetch_failed: {exc}")
        sqlite.record_task("collect", "ERROR", str(exc))
        return report

    if raw is None or raw.empty:
        logger.warning("source returned empty; existing data preserved")
        report.status = "EMPTY"
        report.notes.append("empty_response")
        report.total_after = len(parquet_store.load_draws())
        sqlite.record_task("collect", "EMPTY", "empty response")
        return report

    parsed = parse_draws(raw)
    result = validate_records(parsed)

    report.cross_source_diff = _cross_source_diff(source, parsed)

    report.fetched = len(parsed)
    report.valid = len(result.valid)
    report.invalid = len(result.invalid)
    report.conflicts = len(result.conflicts)
    report.missing = len(result.suspected_missing)
    if not result.valid.empty:
        report.min_issue = str(result.valid["issue"].min())
        report.max_issue = str(result.valid["issue"].max())

    if dry_run:
        report.notes.append("dry_run: not persisted")
        return report

    # 只入库 VALID 数据；异常数据保留在报告中，不静默删除原始响应
    # 主表只保留标准列，剔除校验中间列（status/invalid_reason 不进主表）
    valid_clean = result.valid[STD_COLUMNS].copy()
    merged, added = parquet_store.merge_draws(valid_clean)
    report.added = added
    report.total_after = len(merged)

    report_path = get_settings().path("quality_report")
    _write_quality_report(result, report, report_path, merged)

    # data_versions 记录本地数据全量版本（而非仅本次拉取）
    sqlite.record_data_version(
        max_issue=str(merged["issue"].max()) if not merged.empty else report.max_issue,
        valid_count=len(merged),
        total_count=len(merged),
        invalid_count=report.invalid,
        conflict_count=report.conflicts,
        missing_count=report.missing,
        report_path=str(report_path),
    )
    sqlite.record_task("collect", "OK", f"valid={report.valid}, added={added}")
    logger.info("collect done: %s", report.to_dict())
    return report


def _local_overview(full_df: pd.DataFrame) -> dict:
    """本地主表全量状态，供报告展示与页面首页使用。"""
    if full_df is None or full_df.empty:
        return {"total": 0, "min_issue": None, "max_issue": None,
                "sources": {}, "single_source_years": []}
    sources = full_df["source"].value_counts().to_dict() if "source" in full_df else {}
    # 逐年来源：某年全部来自同一非官方源时，标注为"仅单源未官方复核"
    single_source_years: dict[str, str] = {}
    if "source" in full_df:
        per_year = full_df.groupby(full_df["issue"].str[:4])["source"].nunique()
        for year, n in per_year.items():
            if n == 1:
                src = full_df.loc[full_df["issue"].str[:4] == year, "source"].iloc[0]
                if src != "official_cwl":
                    single_source_years[year] = src
    return {
        "total": int(len(full_df)),
        "min_issue": str(full_df["issue"].min()),
        "max_issue": str(full_df["issue"].max()),
        "sources": sources,
        "single_source_years": single_source_years,
    }


def _write_quality_report(
    result: ValidationResult,
    report: CollectReport,
    path,
    full_df: pd.DataFrame | None = None,
) -> None:
    payload = report.to_dict()
    payload["invalid_records"] = (
        result.invalid[["issue", "invalid_reason"]].to_dict("records")
        if not result.invalid.empty else []
    )
    payload["conflict_issues"] = result.conflict_issues
    payload["suspected_missing_issues"] = result.suspected_missing
    payload["local_dataset"] = _local_overview(full_df if full_df is not None else pd.DataFrame())
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info("quality report written to %s", path)
