"""프로젝트 경로 관리. 설정 파일의 상대 경로는 train/ 기준으로 해석한다 (예: data/raw/... → train/data/raw/...)."""
from __future__ import annotations

from pathlib import Path

PREPROCESS_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PREPROCESS_ROOT.parent
CONFIG_DIR = PREPROCESS_ROOT / "configs"


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
