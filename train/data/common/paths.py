"""프로젝트 경로 관리. 설정 파일의 상대 경로는 프로젝트 루트(TOPST Project) 기준으로 해석한다."""
from __future__ import annotations

from pathlib import Path

PREPROCESSING_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PREPROCESSING_ROOT.parent
CONFIG_DIR = PREPROCESSING_ROOT / "configs"


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
