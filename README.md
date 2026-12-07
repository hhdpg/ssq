# ssq-lab — 双色球智能预测与概率统计平台

本地运行的双色球数据研究平台。**核心原则：先保证数据与回测可信，再判断模型是否有预测价值。**
本项目不承诺提高中奖概率，所有模型须与理论随机基准做样本外比较。

## 当前进度

- [x] **阶段 1：项目骨架与数据中心**
- [x] **阶段 2：理论概率与统计模块**
- [x] **阶段 3：基线预测模型**
- [x] **阶段 4：XGBoost 与回测系统**
- [x] **阶段 5：Streamlit 可视化**
- [x] **阶段 6：自动化与发布**

## 阶段3 基线结论（2023–2026，593 期，min_train=500）

对比理论随机基准（同期配对）：

| 模型 | 红 Brier | 红 Top10 | 蓝 Top1 |
|---|---|---|---|
| random | =理论 | =理论 | =理论 |
| frequency | 无概率* | ≈随机 | **差于随机**(−2.3σ) |
| multi_window | 无概率* | ≈随机 | ≈随机 |
| bayesian | ≈随机 | ≈随机 | **差于随机**(−2.3σ) |

\* 频率/多窗口只输出排序分数，不强行当概率评测（§11.1）。
**结论：没有任何基线模型在样本外显著优于随机基准。** 蓝球 Top-1 反而更差，
因评分长期锁定同一号、形成确定性押注。后续模型须以此为对照，拿不出优势即如实显示。

## 阶段4 严格 walk-forward 结论（2023–2026，593 期，retrain=20）

对比随机基准，**区块 Bootstrap 95% CI + BH 多重校正**后：

| 模型 | 显著指标数 | 说明 |
|---|---|---|
| frequency | 0 / 7 | 全部 CI 跨 0 |
| multi_window | 0 / 7 | 全部 CI 跨 0 |
| bayesian | 0 / 7 | 全部 CI 跨 0 |
| xgboost | 0 / 7 | 全部 CI 跨 0，校准后概率仍无优势 |

**结论：XGBoost 与所有基线均未在样本外显著优于理论随机基准。** 符合双色球独立公平假设，
系统据此应展示"未发现稳定预测优势"，不得强行赋权或宣称提高中奖概率。

## 环境

Python 3.12（由 `uv` 管理）。依赖见 `requirements.txt`。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## 运行

```bash
source .venv/bin/activate        # 或使用 ./.venv/bin/python

python -m scripts.init_data       # 初始化历史数据（官方 + 备用补早年）
python -m scripts.update_data     # 增量更新（幂等，空响应不覆盖旧数据）
python -m scripts.run_backtest --start 2023001   # walk-forward 回测 + 显著性
python -m scripts.generate_prediction --model bayesian --count 5   # 生成并保存预测快照
python -m scripts.run_daily       # 自动化：更新→开奖核对→备份→报告
streamlit run app.py              # 启动可视化（首页 + 五个子页面）
python -m pytest                  # 运行测试
```

页面：数据中心 · 概率统计 · 预测中心 · 回测中心 · 模型实验室。
回测中心的显著性分析依赖 `python -m scripts.run_backtest` 生成的
`artifacts/reports/walk_forward.json`。

### 每日运行（可选）

`run_daily` 串联：增量更新 → 对已保存预测做开奖核对 → 备份关键数据 → 生成
`artifacts/reports/run_report.md`。数据源失败不影响旧数据，各环节独立容错。
需要定时执行时，由使用者通过系统调度（cron/launchd）调用该脚本；本仓库不内置系统级调度。

### 预测快照

每次 `generate_prediction` 都会写入不可覆盖的数据库快照
（`prediction_runs` / `prediction_candidates`）。开奖后 `run_daily` 自动回填
红球命中数、是否中蓝、奖级。原始候选号码永不被修改，纠错只能新建批次。

## 已知边界（诚实声明）

- **双色球独立公平**：任意合法组合一等奖概率相同（1/17,721,088）。
- 阶段3/4 的样本外回测中，**所有模型（含 XGBoost）均未显著优于理论随机基准**。
  平台据此在预测中心显示"未发现稳定预测优势"，并在无优势时回退均匀随机。
- 不计算奖金 ROI（缺真实历史奖金数据）；奖级按现行规则，历史规则有变更。
- 2003–2012 数据来自第三方单源，未经官方二次核对。

## 数据来源与核验

| 源 | 覆盖期数 | 说明 |
|---|---|---|
| 官方 `cwl.gov.cn` | 2098 期（2013–2026） | 主源；HTTPS + 浏览器 UA/Referer，按日期区间拉取 |
| 备用 `github wangdaodao/DoubleColorBall` | 1439 期（2003–2012） | 补官方未覆盖段，**仅单源、未经官方复核** |

**2026-12-07 实测**：全量 3537 期（2003001–2026140）全部 VALID；
2013–2026 重叠的 2097 期，官方与备用源逐字段**完全一致**（0 差异）。
2003–2012 数据仅来自备用源，质量报告 `local_dataset.single_source_years` 会逐日标注。

## 目录

```
config/          settings / feature / model 配置
data/            raw(原始响应) / processed(draws.parquet) / features / backtest
src/data/        sources(适配器) collector parser validator timeline
src/statistics/  probability frequency omission structure cooccurrence
                 exact_distribution monte_carlo
src/features/    builder fast_panel
src/models/      random frequency multi_window bayesian xgboost + registry
src/prediction/  combination_generator service reconcile
src/backtest/    metrics benchmark evaluator walk_forward significance
src/persistence/ parquet_store sqlite
src/reporting.py maintenance.py ui/
pages/           1_数据中心 .. 5_模型实验室
scripts/         init_data update_data run_backtest generate_prediction run_daily
tests/           规则/数据/概率/统计/模型/泄漏/回测/页面/自动化
artifacts/       reports(日志/报告) backups(数据备份) models experiments
```

## 数据质量报告

运行后见 `data/processed/data_quality_report.json`：有效期数、异常、冲突、疑似缺期清单。
原始响应存档于 `data/raw/<source>/<date>/`，供审计。

## 测试与验收

`python -m pytest` 覆盖：规则与理论概率、数据校验与幂等、统计正确性（含与解析公式
交叉校验）、防未来数据泄漏、模型接口与基线、回测与显著性方法、组合生成、预测快照不可
覆盖、开奖核对与奖级、页面冒烟。详见 `artifacts/reports/acceptance_report.md`。
