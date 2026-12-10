"""설정 로딩."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

from common.paths import CONFIG_DIR, resolve


@dataclass(frozen=True)
class NoteSpec:
    denomination: int
    width_mm: float
    height_mm: float

    def template_size(self, px_per_mm: float) -> tuple[int, int]:
        return round(self.width_mm * px_per_mm), round(self.height_mm * px_per_mm)


@dataclass(frozen=True)
class SourceSpec:
    name: str                                         # 샘플 이름 접두어 (예: km1)
    source: str                                       # 메타데이터 source 필드
    path: Path
    splits: tuple[str, ...]
    classes: dict[int, tuple[int, Optional[str]]]     # YOLO 클래스 → (권종, 면 또는 None)
    stretched: bool = False                           # 비율 무시 리사이즈 → 가로세로비 검사 생략


@dataclass
class Config:
    raw: dict[str, Any]
    notes: dict[int, NoteSpec]
    sources: list[SourceSpec]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def px_per_mm(self) -> float:
        return float(self.raw["template"]["px_per_mm"])

    @property
    def output_dir(self) -> Path:
        return resolve(self.raw["output"]["dir"])

    @property
    def review_dir(self) -> Path:
        return resolve(self.raw["output"]["review_dir"])

    @property
    def references_dir(self) -> Path:
        return resolve(self.raw["references_dir"])

    def source(self, name: str) -> SourceSpec:
        for s in self.sources:
            if s.name == name:
                return s
        raise KeyError(f"알 수 없는 소스: {name}")


def _parse_sources(raw: list[dict[str, Any]], notes: dict[int, NoteSpec]) -> list[SourceSpec]:
    out = []
    for s in raw:
        classes = {}
        for cls, (denom, side) in s["classes"].items():
            if int(denom) not in notes:
                raise ValueError(f"{s['name']}: 권종 {denom} 이 denominations.yaml 에 없음")
            if side not in (None, "F", "B"):
                raise ValueError(f"{s['name']}: 면은 F/B/null 만 가능 ({side})")
            classes[int(cls)] = (int(denom), side)
        out.append(SourceSpec(s["name"], s["source"], resolve(s["path"]), tuple(s["splits"]), classes,
                              bool(s.get("stretched", False))))
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise ValueError(f"소스 name 중복: {names}")
    return out


def load_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path) if path else CONFIG_DIR / "normalize.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    denom_raw = yaml.safe_load((CONFIG_DIR / "denominations.yaml").read_text(encoding="utf-8"))
    notes = {int(d): NoteSpec(int(d), float(v["width_mm"]), float(v["height_mm"])) for d, v in denom_raw.items()}
    return Config(raw=raw, notes=notes, sources=_parse_sources(raw["sources"], notes))
