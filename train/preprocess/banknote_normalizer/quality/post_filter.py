"""[8] 2차 품질 필터 (변환 후): 해상도 비율, 가로세로비, 평평함(테두리 직선성), 채움 비율,
내용 일치도(기준 템플릿과 셀 단위 비교 - 기준 템플릿이 있을 때만).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import cv2
import numpy as np

from ..schema import Quality


def check(q: Quality, cfg: dict[str, Any], check_aspect: bool = True) -> Optional[str]:
    if not q.resolution_ratio >= cfg["min_resolution_ratio"]:
        return "low_resolution"
    if check_aspect and not q.aspect_error <= cfg["max_aspect_error"]:
        return "bad_aspect"            # 잘린 지폐, 검출 실패
    if math.isnan(q.straightness) or q.straightness > cfg["max_straightness"]:
        return "not_flat"              # 접힘/휨/구겨짐
    if not q.fill_ratio >= cfg["min_fill_ratio"]:
        return "low_fill"              # 손가락 가림, 이미지 밖으로 나감, 분할 실패
    if q.orientation_score is not None:
        if q.orientation_score < cfg["min_content_score"]:
            return "content_mismatch"  # 다른 지폐/심한 오염/검출 실패
        if q.content_min_cell < cfg["min_content_cell"]:
            return "content_partial"   # 일부 잘림/가림/모퉁이 오검출
    return None


def measure_appearance(template: np.ndarray, mask: np.ndarray,
                       ref_lab_ab: Optional[np.ndarray]) -> tuple[float, float, Optional[float]]:
    """(선명도, 대비, 색 차이) - 지폐 마스크 영역에서 측정."""
    m = mask > 0
    gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F)[m].var())
    p2, p98 = np.percentile(gray[m], [2, 98])
    color = None
    if ref_lab_ab is not None:
        ab = cv2.cvtColor(template, cv2.COLOR_BGR2LAB)[..., 1:][m].astype(np.float32).mean(axis=0)
        color = float(np.linalg.norm(ab - ref_lab_ab))
    return sharp, float(p98 - p2), color


def check_appearance(q: Quality, cfg: dict[str, Any]) -> Optional[str]:
    """화질/색 불량 판정. 지폐 자체는 온전하므로 버리지 않고 quarantine 으로 따로 보관한다.

    수집 환경(조명, 화이트밸런스, 카메라)이 일정치 않아 생기는 색조 변화·흐림·뿌옇게 바램.
    """
    if q.color_shift is not None and q.color_shift > cfg["max_color_shift"]:
        return "color_cast"
    if q.sharpness < cfg["min_sharpness"]:
        return "soft"
    if q.contrast < cfg["min_contrast"]:
        return "low_contrast"
    return None
