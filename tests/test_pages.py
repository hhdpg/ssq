"""页面冒烟测试（文档 §12.5）：所有页面能正常启动、不崩溃、空数据有提示。

用 Streamlit AppTest 在无浏览器环境下渲染各页面首屏。
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from src.config import get_settings

ROOT = get_settings().root
PAGES = [
    "app.py",
    "pages/1_数据中心.py",
    "pages/2_概率统计.py",
    "pages/3_预测中心.py",
    "pages/4_回测中心.py",
    "pages/5_模型实验室.py",
]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=180).run()
    assert not at.exception, f"{page} raised: {[e.value for e in at.exception]}"


def test_home_shows_latest_issue():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    metrics = {m.label: m.value for m in at.metric}
    assert "最新有效期号" in metrics
    # 有真实数据时应显示期号
    assert metrics["最新有效期号"] not in ("", None)


def test_prediction_page_requires_data_gracefully():
    # 页面在无数据时应给出提示而非崩溃（这里只验证渲染期不异常）
    at = AppTest.from_file(str(ROOT / "pages/3_预测中心.py"), default_timeout=180).run()
    assert not at.exception
