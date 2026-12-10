"""[6] 투시 변환으로 정면 펴기 + 권종별 표준 크기(px_per_mm)로 해상도 통일."""
from __future__ import annotations

import cv2
import numpy as np


def warp_note(img: np.ndarray, fg_full: np.ndarray, corners: np.ndarray,
              size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(템플릿 BGR, 전체 면적 마스크 0/255).

    마스크 = 분할된 지폐 픽셀 ∧ 원본 이미지 안쪽(이미지 밖으로 나간 부분은 0).
    """
    W, H = size
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    template = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    seg = cv2.warpPerspective(fg_full, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    valid = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, (W, H),
                                flags=cv2.INTER_NEAREST, borderValue=0)
    mask = cv2.bitwise_and(seg, valid)
    return template, mask
