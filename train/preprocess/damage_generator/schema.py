"""손상 샘플 라벨 스키마. labels/{split}.jsonl 한 줄 = 샘플 하나."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

CLASS_NAMES_8: list[str] = [
    "1000_F",
    "1000_B",
    "5000_F",
    "5000_B",
    "10000_F",
    "10000_B",
    "50000_F",
    "50000_B",
]
CLASS_INDEX_8: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES_8)}


def class_id_and_name(denomination: int, side: str) -> tuple[int, str]:
    """IF-06 고정 8클래스 순서에 따른 (class_id, class_name) 을 반환한다."""
    name = f"{int(denomination)}_{side}"
    if name not in CLASS_INDEX_8:
        raise ValueError(f"알 수 없는 지폐 클래스: {name}")
    return CLASS_INDEX_8[name], name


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
    side: str                           # F / B / N (negative)
    area_ratio: float                   # 잔존 면적비 (%, 소수 둘째 자리). 템플릿 좌표계 마스크로 계산
    verdict: str                        # full / half / void / none (negative)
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
    class_id: int = -1
    class_name: str = ""
    bbox_xyxy: list[int] = field(default_factory=list)
    bbox_xywhn: list[float] = field(default_factory=list)
    yolo_label_path: Optional[str] = None
    is_negative: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
