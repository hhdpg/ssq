"""数据校验：单条记录合法性 + 多源一致性 + 期号缺口检测。

产出带 `status` 列的表：
    VALID / INVALID / CONFLICT
以及单独的 `suspected_missing` 期号清单（不修改数据本身）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.rules import LotteryRules, DEFAULT_RULES
from src.utils.logging import get_logger

logger = get_logger(__name__)

RED_COLS = [f"red_{i}" for i in range(1, 7)]


@dataclass
class ValidationResult:
    df: pd.DataFrame                       # 含 status 列
    suspected_missing: list[str] = field(default_factory=list)
    conflict_issues: list[str] = field(default_factory=list)

    @property
    def valid(self) -> pd.DataFrame:
        return self.df[self.df["status"] == "VALID"]

    @property
    def invalid(self) -> pd.DataFrame:
        return self.df[self.df["status"] == "INVALID"]

    @property
    def conflicts(self) -> pd.DataFrame:
        return self.df[self.df["status"] == "CONFLICT"]


def _is_valid_row(row: pd.Series, rules: LotteryRules) -> tuple[bool, str]:
    issue = row["issue"]
    if not issue or issue.lower() == "nan":
        return False, "empty_issue"
    if pd.isna(row["draw_date"]):
        return False, "bad_date"

    reds = []
    for c in RED_COLS:
        v = row[c]
        if v is None or pd.isna(v):
            return False, "missing_red"
        try:
            iv = int(v)
        except (TypeError, ValueError):
            return False, "non_int_red"
        if not (rules.red_min <= iv <= rules.red_max):
            return False, f"red_out_of_range:{iv}"
        reds.append(iv)
    if len(reds) != rules.red_count:
        return False, "red_count"
    if len(set(reds)) != rules.red_count:
        return False, "red_duplicate"
    if reds != sorted(reds):
        return False, "red_not_sorted"

    blue = row["blue"]
    if blue is None or pd.isna(blue):
        return False, "missing_blue"
    try:
        b = int(blue)
    except (TypeError, ValueError):
        return False, "non_int_blue"
    if not (rules.blue_min <= b <= rules.blue_max):
        return False, f"blue_out_of_range:{b}"
    return True, ""


def validate_records(
    df: pd.DataFrame,
    rules: LotteryRules = DEFAULT_RULES,
    check_gaps: bool = True,
) -> ValidationResult:
    if df is None or df.empty:
        empty = pd.DataFrame(columns=list(df.columns) + ["status"] if df is not None else [])
        return ValidationResult(df=empty)

    out = df.copy()

    # 1) 单条合法性
    statuses, reasons = [], []
    for _, row in out.iterrows():
        ok, reason = _is_valid_row(row, rules)
        statuses.append("VALID" if ok else "INVALID")
        reasons.append(reason)
    out["status"] = statuses
    out["invalid_reason"] = reasons

    # 2) 重复期号：同 issue 出现 >1 次且内容不同 => CONFLICT
    conflict_issues: list[str] = []
    dup_mask = out["issue"].duplicated(keep=False)
    if dup_mask.any():
        for issue, grp in out[dup_mask].groupby("issue"):
            sig_cols = RED_COLS + ["blue"]
            sigs = grp[sig_cols].astype(str).agg("|".join, axis=1).nunique()
            if sigs > 1:
                out.loc[grp.index, "status"] = "CONFLICT"
                conflict_issues.append(str(issue))

    # 3) 期号缺口：双色球期号 = 4 位年份 + 3 位年内序号，必须按年份分组检测，
    #    否则跨年跳变（如 2013254 -> 2014001）会被误报为大量缺期。
    suspected_missing: list[str] = []
    if check_gaps:
        valid_issues = [
            i for i in out.loc[out["status"] == "VALID", "issue"]
            if isinstance(i, str) and i.isdigit()
        ]
        by_year: dict[str, list[int]] = {}
        for i in valid_issues:
            if len(i) == 7:
                by_year.setdefault(i[:4], []).append(int(i[4:]))
        for year, seqs in by_year.items():
            seqs = sorted(set(seqs))
            for a, b in zip(seqs, seqs[1:]):
                if b - a > 1:
                    for missing in range(a + 1, b):
                        suspected_missing.append(f"{year}{missing:03d}")

    if suspected_missing:
        logger.warning("suspected missing issues: %d", len(suspected_missing))
    if conflict_issues:
        logger.warning("conflicting issues: %s", conflict_issues)

    return ValidationResult(
        df=out,
        suspected_missing=suspected_missing,
        conflict_issues=conflict_issues,
    )
