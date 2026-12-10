"""메타데이터 스키마."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class Quality:
    # 1차 (변환 전)
    blur_var: float
    brightness_mean: float
    clipped_ratio: float
    # 2차 (변환 후)
    src_px_per_mm: float = float("nan")          # 가로/세로 중 낮은 쪽
    resolution_ratio: float = float("nan")       # src_px_per_mm / 목표 px_per_mm
    aspect_error: float = float("nan")
    straightness: float = float("nan")
    fill_ratio: float = float("nan")
    # 방향 정렬 / 내용 일치도 (기준 템플릿이 있을 때만)
    orientation_score: Optional[float] = None    # 무늬 셀 NCC 평균
    orientation_margin: Optional[float] = None   # 1등과 2등 후보의 점수 차
    content_min_cell: Optional[float] = None     # 무늬 셀 NCC 최솟값
    # 화질/색 (템플릿 기준, 마스크 영역)
    sharpness: float = float("nan")              # 라플라시안 분산
    contrast: float = float("nan")               # 밝기 98백분위 - 2백분위
    color_shift: Optional[float] = None          # 기준 템플릿과 Lab a*b* 평균 차이


@dataclass
class SampleMeta:
    sample_id: str
    dataset: str                # 소스 짧은 이름 (km1, org, md, md2)
    source: str
    source_file: str            # 데이터셋 안의 파일명 (증강 해시 포함)
    original_file: str          # 증강 전 원본 파일명
    split: str
    md5: str
    box_index: int
    denomination: int
    side: str                   # "F" | "B" | "unknown"
    side_source: str            # "reference" | "label" | "filename" | "none"
    label_side: Optional[str]   # 라벨 클래스에 들어 있던 면 (없으면 None)
    background: Optional[str]   # 파일명의 촬영 배경 (DESK/HAND/STUFF)
    capture_angle: Optional[int]  # 파일명의 촬영 각도 (0/90/180/270)
    original_index: Optional[int]  # 파일명의 원본 번호
    orientation_status: str     # "verified" | "unverified"
    rotated_180: bool
    mirrored: bool              # 증강 반전(좌우/상하) 복원 여부
    corners_xy: list[list[float]]   # 원본 이미지 좌표 TL, TR, BR, BL (방향 정렬 전 기준)
    corner_method: str
    template_size: list[int]    # [W, H]
    px_per_mm: float
    template_path: str
    mask_path: str
    metadata_path: str
    quality: Quality
    status: str = "clean"       # clean | quarantine (화질/색 불량으로 따로 보관)
    quarantine_reason: Optional[str] = None
    review: str = "pending"     # pending | approved | rejected
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Reject:
    source_file: str
    box_index: Optional[int]
    stage: str                  # dedup | decode | box | pre_filter | detect | orientation | post_filter | near_duplicate
    reason: str
    denomination: Optional[int] = None
    metrics: dict[str, Any] = field(default_factory=dict)
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
