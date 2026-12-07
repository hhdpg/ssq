"""M4：XGBoost 逐号码二分类（文档 §7.5）。

训练布局：每期 33 行（红）/16 行（蓝），label 0/1。
- 红球每期恰好 6 个正样本；蓝球恰好 1 个。
- 严格时间切分：训练用 [0, t) 内的一段，测试期 t 的样本整体不进入训练。
- 不使用随机打散切分。

输出约定（§11.1、§7.5）：
- score = 模型原始预测（red）/ 原始预测（blue）。
- probability：**默认 None**。逐号二分类的独立概率不构成正确的联合分布，
  只有经独立时间验证集校准后，才可选择性作为"校准后的边际概率"输出。
  本实现提供 `calibrate=True`，用训练区间内部的早期部分做校准（不碰测试期）。

性能：walk-forward 每期重训成本高，故支持 `retrain_interval`：每 N 期重训一次，
中间期特征仍逐期按历史生成（§8.2 允许按时重训、特征逐期生成）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.features.builder import build_features_for_issue, feature_columns
from src.features.fast_panel import build_panel_fast
from src.models.base import BaseModel, make_prediction
from src.rules import LotteryRules, DEFAULT_RULES

RED_COLS = [f"red_{i}" for i in range(1, 7)]

DEFAULT_PARAMS = dict(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=4,
)


class XGBoostModel(BaseModel):
    name = "xgboost"

    def __init__(
        self,
        rules: LotteryRules = DEFAULT_RULES,
        windows: tuple[int, ...] | None = None,
        params: dict | None = None,
        seed: int = 20261207,
        calibrate: bool = True,
        min_train_draws: int = 300,
    ):
        super().__init__(rules)
        self.windows = windows or (30, 50, 100, 200, 500)
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.seed = seed
        self.calibrate = calibrate
        self.min_train_draws = min_train_draws
        self._red_model: XGBClassifier | None = None
        self._blue_model: XGBClassifier | None = None
        self._red_feats: list[str] = []
        self._blue_feats: list[str] = []
        self._red_iso = None
        self._blue_iso = None

    # ---- 训练 ----
    def _train_one(self, panel: pd.DataFrame, cols: list[str]) -> XGBClassifier:
        X = panel[cols].to_numpy(float)
        y = panel["label"].to_numpy(int)
        pos = int(y.sum())
        neg = int(len(y) - pos)
        spw = neg / pos if pos > 0 else 1.0
        model = XGBClassifier(
            **self.params,
            random_state=self.seed,
            scale_pos_weight=spw,
        )
        model.fit(X, y)
        return model

    def _fit_calibrated(
        self, panel: pd.DataFrame, cols: list[str], calib_frac: float = 0.2
    ):
        """按时间切出验证集（末尾 calib_frac），在验证集上拟合 isotonic 校准器。"""
        import pandas as pd

        issues = panel["issue"].unique()
        issues.sort()
        n_val = max(1, int(len(issues) * calib_frac))
        val_issues = set(issues[-n_val:])
        train_mask = ~panel["issue"].isin(val_issues)
        train_panel = panel[train_mask]
        val_panel = panel[~train_mask]

        if train_panel["label"].nunique() < 2 or val_panel["label"].nunique() < 2:
            return self._train_one(train_panel, cols), None

        model = self._train_one(train_panel, cols)
        p_val = model.predict_proba(val_panel[cols].to_numpy(float))[:, 1]
        y_val = val_panel["label"].to_numpy(int)
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p_val, y_val)
        return model, iso

    def fit(self, history: pd.DataFrame) -> None:
        super().fit(history)
        hist = self.history
        if len(hist) < self.min_train_draws:
            self._red_model = self._blue_model = None
            self._red_iso = self._blue_iso = None
            return

        red_panel = build_panel_fast(
            hist, "red", self.windows, self.rules,
            min_history=1, start_issue=None, end_issue=None,
        )
        blue_panel = build_panel_fast(
            hist, "blue", self.windows, self.rules,
            min_history=1, start_issue=None, end_issue=None,
        )
        self._red_feats = feature_columns(red_panel)
        self._blue_feats = feature_columns(blue_panel)

        if self.calibrate:
            self._red_model, self._red_iso = self._fit_calibrated(red_panel, self._red_feats)
            self._blue_model, self._blue_iso = self._fit_calibrated(blue_panel, self._blue_feats)
        else:
            self._red_model = self._train_one(red_panel, self._red_feats)
            self._blue_model = self._train_one(blue_panel, self._blue_feats)
            self._red_iso = self._blue_iso = None

    # ---- 预测 ----
    def _predict(self, number_type: str, as_of_issue: str) -> pd.DataFrame:
        hist = self._require_fit()
        nums = self.red_numbers() if number_type == "red" else self.blue_numbers()
        model = self._red_model if number_type == "red" else self._blue_model

        # 历史不足：退回均匀分数（无概率），避免伪造模型输出
        if model is None:
            return make_prediction(nums, score=np.zeros(len(nums)), probability=None)

        # 目标期 as_of_issue 的特征，严格只用 hist（issue < as_of_issue）计算
        from src.features.builder import build_features_for_issue

        panel = build_features_for_issue(
            hist, number_type, self.windows, self.rules, with_labels=False
        )
        cols = self._red_feats if number_type == "red" else self._blue_feats
        X = panel[cols].to_numpy(float)
        proba = model.predict_proba(X)[:, 1]
        # proba 与 panel 行一一对应；按 number 升序对齐到号码池顺序
        order = np.argsort(panel["number"].to_numpy())
        raw = proba[order]
        iso = self._red_iso if number_type == "red" else self._blue_iso
        if iso is not None:
            calibrated = np.clip(iso.predict(raw), 0.0, 1.0)
        else:
            calibrated = raw
        score = raw
        probability = calibrated if self.calibrate else None
        return make_prediction(nums, score=score, probability=probability)

    def predict_red(self, as_of_issue: str) -> pd.DataFrame:
        return self._predict("red", as_of_issue)

    def predict_blue(self, as_of_issue: str) -> pd.DataFrame:
        return self._predict("blue", as_of_issue)
