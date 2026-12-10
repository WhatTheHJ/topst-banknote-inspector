"""손상 샘플 라벨 스키마. labels/{split}.jsonl 한 줄 = 샘플 하나."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


def verdict_of(area_ratio: float, full_min: float, half_min: float) -> str:
    if area_ratio >= full_min:
        return "full"
    if area_ratio >= half_min:
        return "half"
    return "void"


@dataclass
class Label:
    sample_id: str
    split: str                          # train / val / test
    denomination: int
    side: str                           # F / B
    area_ratio: float                   # 잔존 면적비 (%, 소수 둘째 자리). 템플릿 좌표계 마스크로 계산
    verdict: str                        # full / half / void
    damage_type: str                    # tear / burn / none (IF-03 과 같은 값)
    damage_subtype: str                 # 분석용 세부 유형 (corner_torn, burn_edge, ...)
    target_ratio: Optional[float]       # 생성 목표 면적비 (손상 없음이면 null)
    image_path: str                     # damaged/ 기준 상대 경로
    mask_path: str                      # 남은 지폐 영역 (255), 장면 좌표계
    note_quad: list[list[float]]        # 원래 지폐 네 모서리 (템플릿 TL,TR,BR,BL 순서) 장면 좌표
    base_sample_id: str                 # 원본 정규화 템플릿
    base_dataset: str
    seed: list[int]
    damage_params: dict[str, Any] = field(default_factory=dict)
    scene_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
