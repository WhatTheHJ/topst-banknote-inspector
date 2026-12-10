"""설정 로딩."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from common.paths import CONFIG_DIR, resolve

SPLITS = ("train", "val", "test")


@dataclass
class Config:
    raw: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def input_dir(self) -> Path:
        return resolve(self.raw["input"]["dir"])

    @property
    def output_dir(self) -> Path:
        return resolve(self.raw["output"]["dir"])

    @property
    def review_dir(self) -> Path:
        return resolve(self.raw["output"]["review_dir"])

    @property
    def backgrounds_dir(self) -> Path | None:
        p = self.raw["scene"].get("backgrounds_dir")
        return resolve(p) if p else None

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])


def load_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path) if path else CONFIG_DIR / "damage.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    split = raw["split"]
    if set(split) != set(SPLITS) or abs(sum(split.values()) - 1.0) > 1e-6:
        raise ValueError(f"split 은 train/val/test 비율 합 1 이어야 함: {split}")
    if not raw["damages"]:
        raise ValueError("damages 가 비어 있음")
    return Config(raw=raw)
