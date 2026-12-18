"""지폐가 아닌 사각형 물체(종이·영수증·카드·노트·스마트폰 등) 하드 네거티브 및 배경 방해물 생성."""
from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np


def _make_blank_paper(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    w = int(rng.integers(180, 420))
    h = int(rng.integers(100, 260))
    # 흰색·크림색 외에 지폐 색감(청·황·녹·주황)의 색지/포스트잇도 포함해 색 편향 제거
    palettes = [
        (235, 235, 235),
        (220, 232, 240),
        (205, 212, 218),
        (215, 195, 160),  # 연청색 종이
        (175, 210, 185),  # 연녹색 종이
        (170, 215, 238),  # 연노랑/포스트잇
        (175, 190, 225),  # 연주황 종이
    ]
    b0, g0, r0 = palettes[int(rng.integers(0, len(palettes)))]
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = b0 + rng.uniform(-12, 12)
    img[:, :, 1] = g0 + rng.uniform(-12, 12)
    img[:, :, 2] = r0 + rng.uniform(-12, 12)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fold = 8.0 * np.sin(xx * rng.uniform(0.01, 0.03) + yy * rng.uniform(0.01, 0.03))
    noise = rng.normal(0.0, 3.0, size=(h, w, 1)).astype(np.float32)
    img = np.clip(img + fold[:, :, None] + noise, 0, 255).astype(np.uint8)
    mask = np.full((h, w), 255, dtype=np.uint8)

    # 30% 확률로 찢기거나 접힌 종이 조각 형태
    if rng.random() < 0.30:
        x_cut = int(rng.uniform(0.35 * w, 0.85 * w))
        ys = np.arange(h, dtype=np.float32)
        xs = x_cut + 8.0 * np.sin(ys * 0.08 + float(rng.uniform(0, 6.28)))
        for y in range(h):
            xc = int(np.clip(xs[y], 1, w - 1))
            if rng.random() < 0.5:
                mask[y, xc:] = 0
                img[y, xc:] = 0
            else:
                mask[y, :xc] = 0
                img[y, :xc] = 0
    return img, mask, "blank_paper"


def _make_receipt_doc(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    w = int(rng.integers(150, 300))
    h = int(rng.integers(220, 420))
    base = float(rng.uniform(222, 248))
    img = np.full((h, w, 3), base, dtype=np.uint8)
    # 상단 로고/제목 블록
    cv2.rectangle(img, (int(0.15 * w), 14), (int(0.85 * w), 36), (55, 55, 55), -1)
    y = 52
    while y < h - 38:
        line_h = int(rng.integers(4, 9))
        x1 = int(rng.uniform(0.08 * w, 0.18 * w))
        x2 = int(rng.uniform(0.45 * w, 0.92 * w))
        shade = int(rng.integers(40, 105))
        cv2.rectangle(img, (x1, y), (x2, y + line_h), (shade, shade, shade), -1)
        y += line_h + int(rng.integers(6, 14))
    # 하단 바코드 형태 세로줄
    if rng.random() < 0.65:
        bx = int(0.18 * w)
        while bx < int(0.82 * w):
            bw = int(rng.integers(1, 4))
            cv2.rectangle(img, (bx, h - 30), (bx + bw, h - 10), (35, 35, 35), -1)
            bx += bw + int(rng.integers(2, 5))
    mask = np.full((h, w), 255, dtype=np.uint8)
    return img, mask, "receipt_doc"


def _make_card(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    w = int(rng.integers(220, 340))
    h = int(round(w / 1.586))  # 신용카드 비율
    bg_cols = [
        (45, 55, 85),
        (195, 195, 200),
        (35, 95, 165),
        (45, 45, 48),
        (150, 115, 70),
        (185, 225, 240),
    ]
    col = bg_cols[int(rng.integers(0, len(bg_cols)))]
    img = np.full((h, w, 3), col, dtype=np.uint8)
    # 상단 띠 또는 마그네틱 띠
    stripe_col = (int(rng.integers(20, 220)), int(rng.integers(20, 220)), int(rng.integers(20, 220)))
    cv2.rectangle(img, (0, int(0.14 * h)), (w, int(0.30 * h)), stripe_col, -1)
    # IC 칩
    cv2.rectangle(img, (int(0.12 * w), int(0.38 * h)), (int(0.27 * w), int(0.56 * h)), (90, 190, 220), -1)
    # 카드 번호 / 글자 줄
    for row_y in (0.65, 0.78):
        y0 = int(row_y * h)
        cv2.rectangle(img, (int(0.12 * w), y0), (int(0.84 * w), y0 + 8), (225, 225, 225), -1)
    # 둥근 모서리 마스크
    mask = np.zeros((h, w), dtype=np.uint8)
    r = max(8, min(w, h) // 10)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    img[mask == 0] = 0
    return img, mask, "card"


def _make_device_or_book(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    w = int(rng.integers(190, 360))
    h = int(rng.integers(140, 320))
    dark_tones = [(28, 30, 34), (50, 55, 65), (85, 72, 62), (40, 75, 55), (65, 45, 95)]
    col = dark_tones[int(rng.integers(0, len(dark_tones)))]
    img = np.full((h, w, 3), col, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    glare = 22.0 * np.exp(-((xx / w - rng.uniform(0.2, 0.8)) ** 2 + (yy / h - rng.uniform(0.2, 0.8)) ** 2) * 4.0)
    img = np.clip(img + glare[:, :, None], 0, 255).astype(np.uint8)
    # 안쪽 화면/표지 프레임
    pad = int(rng.integers(8, 18))
    inner_col = (int(np.clip(col[0] + 28, 0, 255)), int(np.clip(col[1] + 28, 0, 255)), int(np.clip(col[2] + 28, 0, 255)))
    cv2.rectangle(img, (pad, pad), (w - pad, h - pad), inner_col, 2)
    mask = np.full((h, w), 255, dtype=np.uint8)
    return img, mask, "device_book"


def _make_patterned_rect(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    w = int(rng.integers(180, 380))
    h = int(rng.integers(100, 240))
    c1 = np.array([rng.uniform(70, 220), rng.uniform(70, 220), rng.uniform(70, 220)], dtype=np.uint8)
    c2 = np.array([rng.uniform(70, 220), rng.uniform(70, 220), rng.uniform(70, 220)], dtype=np.uint8)
    img = np.full((h, w, 3), c1, dtype=np.uint8)
    step = int(rng.integers(16, 36))
    if rng.random() < 0.5:
        for x in range(0, w, step * 2):
            img[:, x : x + step] = c2
    else:
        for y in range(0, h, step):
            for x in range(0, w, step):
                if ((x // step) + (y // step)) % 2 == 0:
                    img[y : y + step, x : x + step] = c2
    mask = np.full((h, w), 255, dtype=np.uint8)
    return img, mask, "patterned_rect"


def generate_negative_object(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, str]:
    kind = str(rng.choice(["blank_paper", "receipt_doc", "card", "device_book", "patterned_rect"], p=[0.30, 0.22, 0.20, 0.16, 0.12]))
    if kind == "blank_paper":
        return _make_blank_paper(rng)
    if kind == "receipt_doc":
        return _make_receipt_doc(rng)
    if kind == "card":
        return _make_card(rng)
    if kind == "device_book":
        return _make_device_or_book(rng)
    return _make_patterned_rect(rng)


def _boxes_overlap(a: Sequence[float], b: Sequence[float], margin: int = 12) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 + margin <= bx1 or bx2 + margin <= ax1 or ay2 + margin <= by1 or by2 + margin <= ay1)


def place_negative_object(
    canvas_bgr: np.ndarray,
    obj_bgr: np.ndarray,
    obj_mask: np.ndarray,
    rng: np.random.Generator,
    avoid_bbox: Sequence[int] | None = None,
    scale_range: tuple[float, float] = (0.20, 0.58),
) -> np.ndarray | None:
    """비지폐 사각형 물체를 캔버스에 배치한다. avoid_bbox 가 있으면 겹치지 않는 위치만 허용."""
    h_can, w_can = canvas_bgr.shape[:2]
    h_obj, w_obj = obj_mask.shape[:2]
    margin = 8

    for _ in range(12):
        target_w = float(rng.uniform(*scale_range)) * w_can
        scale = target_w / max(w_obj, 1)
        ang = np.deg2rad(float(rng.uniform(-180.0, 180.0)))
        cx_s, cy_s = w_obj * 0.5, h_obj * 0.5
        ca, sa = np.cos(ang) * scale, np.sin(ang) * scale
        M_aff = np.array(
            [
                [ca, -sa, -cx_s * ca + cy_s * sa],
                [sa, ca, -cx_s * sa - cy_s * ca],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        src = np.array([[0, 0], [w_obj, 0], [w_obj, h_obj], [0, h_obj]], dtype=np.float32)
        dst = cv2.perspectiveTransform(src.reshape(1, -1, 2), M_aff)[0]
        bw = max(float(dst[:, 0].max() - dst[:, 0].min()), 1.0)
        bh = max(float(dst[:, 1].max() - dst[:, 1].min()), 1.0)
        dst += np.hstack(
            [
                rng.uniform(-0.06 * bw, 0.06 * bw, size=(4, 1)).astype(np.float32),
                rng.uniform(-0.06 * bh, 0.06 * bh, size=(4, 1)).astype(np.float32),
            ]
        )

        cur_w = float(dst[:, 0].max() - dst[:, 0].min())
        cur_h = float(dst[:, 1].max() - dst[:, 1].min())
        fit = min((w_can - 2 * margin) / max(cur_w, 1.0), (h_can - 2 * margin) / max(cur_h, 1.0), 1.0)
        if fit < 1.0:
            dst *= fit * 0.94

        min_x, max_x = float(dst[:, 0].min()), float(dst[:, 0].max())
        min_y, max_y = float(dst[:, 1].min()), float(dst[:, 1].max())
        tx = float(rng.uniform(min(margin - min_x, w_can - margin - max_x), max(margin - min_x, w_can - margin - max_x)))
        ty = float(rng.uniform(min(margin - min_y, h_can - margin - max_y), max(margin - min_y, h_can - margin - max_y)))
        dst[:, 0] += tx
        dst[:, 1] += ty

        cand_box = [
            float(dst[:, 0].min()),
            float(dst[:, 1].min()),
            float(dst[:, 0].max()),
            float(dst[:, 1].max()),
        ]
        if avoid_bbox is not None and _boxes_overlap(cand_box, avoid_bbox, margin=12):
            continue

        M = cv2.getPerspectiveTransform(src, dst)
        w_img = cv2.warpPerspective(obj_bgr, M, (w_can, h_can), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        w_msk = cv2.warpPerspective(obj_mask, M, (w_can, h_can), flags=cv2.INTER_NEAREST, borderValue=0)

        comp = canvas_bgr.astype(np.float32)
        if rng.random() < 0.75:
            sx = int(rng.integers(2, 8)) * int(rng.choice([-1, 1]))
            sy = int(rng.integers(3, 9))
            sh_msk = cv2.warpAffine(w_msk, np.float32([[1, 0, sx], [0, 1, sy]]), (w_can, h_can), flags=cv2.INTER_NEAREST)
            sh_a = cv2.GaussianBlur(sh_msk.astype(np.float32) / 255.0, (11, 11), 0)
            comp *= 1.0 - float(rng.uniform(0.20, 0.38)) * sh_a[:, :, None]

        alpha = cv2.GaussianBlur(w_msk.astype(np.float32) / 255.0, (3, 3), 0.6)
        alpha = np.where(w_msk > 127, np.maximum(alpha, 0.85), alpha * 0.4)
        comp = comp * (1.0 - alpha[:, :, None]) + w_img.astype(np.float32) * alpha[:, :, None]
        return np.clip(comp, 0, 255).astype(np.uint8)

    return None


def compose_hard_negative_scene(
    bg_img: np.ndarray,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[str]]:
    """지폐가 전혀 없는 하드 네거티브(빈 배경 또는 비지폐 사각형 물체 1~3개) 장면을 생성한다."""
    neg_cfg = cfg.get("negatives") or {}
    empty_prob = float(neg_cfg.get("empty_bg_prob", 0.20))
    max_objs = max(1, int(neg_cfg.get("max_objects", 3)))
    photo_cfg = cfg.get("photometric") or {}
    cam_cfg = cfg.get("camera") or {}

    out = bg_img.copy()
    used: list[str] = []
    if rng.random() < empty_prob:
        used.append("empty_bg")
    else:
        n_objs = int(rng.integers(1, max_objs + 1))
        for _ in range(n_objs):
            obj_bgr, obj_msk, kind = generate_negative_object(rng)
            placed = place_negative_object(out, obj_bgr, obj_msk, rng, avoid_bbox=None)
            if placed is not None:
                out = placed
                used.append(kind)
        if not used:
            used.append("empty_bg")

    comp = out.astype(np.float32)
    blur_prob = float(photo_cfg.get("blur_prob", 0.25 if cam_cfg else 0.25))
    if rng.random() < blur_prob:
        if "blur_sigma" in cam_cfg:
            lo_b, hi_b = cam_cfg["blur_sigma"]
            sigma = float(rng.uniform(max(0.4, float(lo_b)), max(0.5, float(hi_b))))
            comp = cv2.GaussianBlur(comp, (0, 0), sigma)
        else:
            k = int(rng.choice([3, 5]))
            comp = cv2.GaussianBlur(comp, (k, k), float(rng.uniform(0.5, 1.1)))

    noise_prob = float(photo_cfg.get("noise_prob", 0.30))
    if rng.random() < noise_prob:
        lo_n, hi_n = cam_cfg.get("noise_sigma", (2.0, 7.0))
        sigma = float(rng.uniform(float(lo_n), float(hi_n)))
        comp += rng.normal(0.0, sigma, size=comp.shape).astype(np.float32)
    return np.clip(comp, 0, 255).astype(np.uint8), used


def add_distractors_around_bill(
    canvas_bgr: np.ndarray,
    bill_bbox: Sequence[int],
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[str]]:
    """지폐 이미지 주변의 빈 영역에 겹치지 않는 비지폐 사각형 방해물을 추가한다."""
    neg_cfg = cfg.get("negatives") or {}
    prob = float(neg_cfg.get("distractor_prob", 0.35))
    if rng.random() >= prob:
        return canvas_bgr, []

    out = canvas_bgr
    added: list[str] = []
    n_try = int(rng.integers(1, 3))
    for _ in range(n_try):
        obj_bgr, obj_msk, kind = generate_negative_object(rng)
        placed = place_negative_object(
            out,
            obj_bgr,
            obj_msk,
            rng,
            avoid_bbox=bill_bbox,
            scale_range=(0.16, 0.38),
        )
        if placed is not None:
            out = placed
            added.append(kind)
    return out, added
