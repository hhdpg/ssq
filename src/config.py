"""配置加载：读取 YAML，解析项目内相对路径，暴露单例 get_settings()。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"


def _load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings:
    """轻量配置包装：按块访问，并把相对路径解析为项目内绝对路径。"""

    def __init__(self, raw: dict[str, Any]):
        self.raw = raw

    def block(self, name: str) -> dict[str, Any]:
        return self.raw.get(name, {})

    def path(self, key: str) -> Path:
        """读取 paths.<key>，若为相对路径则拼接 PROJECT_ROOT。"""
        value = self.block("paths")[key]
        p = Path(value)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def root(self) -> Path:
        return PROJECT_ROOT


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(_load_yaml("settings.yaml"))


@lru_cache(maxsize=1)
def get_feature_config() -> dict[str, Any]:
    return _load_yaml("feature_config.yaml")


@lru_cache(maxsize=1)
def get_model_config() -> dict[str, Any]:
    return _load_yaml("model_config.yaml")


def ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
