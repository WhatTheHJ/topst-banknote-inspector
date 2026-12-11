"""장면 합성: 배경 위에 손상 지폐를 원근 변환해 얹고, 웹캠 화질로 열화한다.

마스크(정답)는 기하 변환만 받고 조명·노이즈 열화는 받지 않는다.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from common.image_io import read_image

from .noise import fbm2d

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_backgrounds(d: Optional[Path]) -> list[Path]:
    if d is None or not d.is_dir():
        return []
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def _u(rng: np.random.Generator, lohi) -> float:
    return float(rng.uniform(*lohi))


def procedural_background(W: int, H: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(0, 130), rng.integers(40, 220)]]])
    base = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)
    img = np.broadcast_to(base, (H, W, 3)).astype(np.float32)
    img *= (1.0 + 0.15 * fbm2d(H, W, rng, base_cells=3, octaves=3))[..., None]
    kind = "plain"
    if rng.random() < 0.3:                                    # 나뭇결
        kind = "wood"
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        ang = rng.uniform(0, np.pi)
        t = xx * np.cos(ang) + yy * np.sin(ang)
        warp = 25.0 * fbm2d(H, W, rng, base_cells=4, octaves=3)
        stripes = np.sin((t + warp) / rng.uniform(3, 9))
        img *= (1.0 + rng.uniform(0.05, 0.15) * stripes)[..., None]
    img += rng.uniform(2, 8) * fbm2d(H, W, rng, base_cells=120, octaves=2)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8), kind


def photo_background(path: Path, W: int, H: int, rng: np.random.Generator) -> np.ndarray:
    img = read_image(path)
    if img is None:
        raise IOError(f"배경 읽기 실패: {path}")
    h, w = img.shape[:2]
    scale = rng.uniform(0.6, 1.0)                              # 일부만 잘라서 확대
    cw, ch = int(min(w, h * W / H) * scale), int(min(h, w * H / W) * scale)
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    crop = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    if rng.random() < 0.5:
        crop = crop[::-1]
    return np.ascontiguousarray(crop)


def _note_quad(w: int, h: int, W: int, H: int, rng: np.random.Generator,
               scfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    margin = float(scfg["margin_px"])
    frac = _u(rng, scfg["note_width_frac"])
    rot = _u(rng, scfg["rotation_deg"]) + (180.0 if rng.random() < float(scfg["flip180_prob"]) else 0.0)
    jitter = rng.uniform(-1, 1, (4, 2))
    for _ in range(20):
        s = frac * W / w
        rect = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) * s
        rect += jitter * float(scfg["perspective"]) * h * s
        a = np.deg2rad(rot)
        R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        quad = rect @ R.T
        bw = quad[:, 0].max() - quad[:, 0].min()
        bh = quad[:, 1].max() - quad[:, 1].min()
        if bw <= W - 2 * margin and bh <= H - 2 * margin:
            break
        frac *= 0.93
    cx = rng.uniform(margin - quad[:, 0].min(), W - margin - quad[:, 0].max())
    cy = rng.uniform(margin - quad[:, 1].min(), H - margin - quad[:, 1].max())
    quad = quad + np.float32([cx, cy])
    return quad.astype(np.float32), {"note_width_frac": round(frac, 3), "rotation_deg": round(rot, 1)}


def _camera(img: np.ndarray, rng: np.random.Generator, ccfg: dict[str, Any]) -> tuple[np.ndarray, dict]:
    H, W = img.shape[:2]
    out = img.astype(np.float32)
    lo, hi = ccfg["light_gradient"]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    ramp = ((xx - W / 2) * np.cos(ang) + (yy - H / 2) * np.sin(ang)) / max(W, H)
    light = 0.5 + ramp + 0.5 * fbm2d(H, W, rng, base_cells=2, octaves=2)
    light = lo + (hi - lo) * np.clip(light, 0, 1)
    out *= light[..., None]
    gains = rng.uniform(*ccfg["wb_gain"], 3).astype(np.float32)
    out *= gains
    contrast, bright = _u(rng, ccfg["contrast"]), _u(rng, ccfg["brightness"])
    out = (out - 128.0) * contrast + 128.0 + bright
    out = np.clip(out, 0, 255)
    sigma = _u(rng, ccfg["blur_sigma"])
    if sigma > 0.3:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    motion = rng.random() < float(ccfg["motion_blur_prob"])
    if motion:
        k = int(rng.integers(3, 8))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
        ker = cv2.warpAffine(ker, M, (k, k))
        out = cv2.filter2D(out, -1, ker / max(ker.sum(), 1e-6))
    noise = _u(rng, ccfg["noise_sigma"])
    out += rng.normal(0, noise, out.shape).astype(np.float32)
    params = {"contrast": round(contrast, 3), "brightness": round(bright, 1), "blur_sigma": round(sigma, 2),
              "motion_blur": motion, "noise_sigma": round(noise, 2), "wb_gain": [round(float(g), 3) for g in gains]}
    return np.clip(out, 0, 255).astype(np.uint8), params


def render_scene(flat: np.ndarray, remaining: np.ndarray, rng: np.random.Generator,
                 scfg: dict[str, Any], ccfg: dict[str, Any],
                 backgrounds: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """→ (장면 BGR, 남은 지폐 마스크 uint8 0/255, 지폐 네 모서리 (4,2), 파라미터)."""
    W, H = scfg["size"]
    if backgrounds and rng.random() < float(scfg["photo_background_prob"]):
        bg_path = backgrounds[int(rng.integers(len(backgrounds)))]
        bg, bg_kind = photo_background(bg_path, W, H, rng), f"photo:{bg_path.name}"
    else:
        bg, bg_kind = procedural_background(W, H, rng)

    h, w = remaining.shape
    quad, params = _note_quad(w, h, W, H, rng, scfg)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, quad)
    a_flat = remaining.astype(np.float32)
    premul = flat.astype(np.float32) * a_flat[..., None]       # 경계에 배경 색이 번지지 않도록
    warped = cv2.warpPerspective(premul, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    alpha = cv2.warpPerspective(a_flat, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)

    out = bg.astype(np.float32)
    shadow = rng.random() < float(scfg["shadow_prob"])
    if shadow:
        dx, dy = rng.uniform(-8, 8, 2)
        T = np.float32([[1, 0, dx], [0, 1, dy]])
        sh = cv2.warpAffine(alpha, T, (W, H))
        sh = cv2.GaussianBlur(sh, (0, 0), rng.uniform(2, 7)) * rng.uniform(0.2, 0.5)
        out *= (1 - sh)[..., None]
    out = out * (1 - alpha[..., None]) + warped
    img, cam = _camera(np.clip(out, 0, 255).astype(np.uint8), rng, ccfg)

    mask = np.where(alpha >= 0.5, 255, 0).astype(np.uint8)
    params.update({"background": bg_kind, "shadow": shadow, **cam})
    return img, mask, quad, params


def render_real(photo: np.ndarray, corners_xy, rng: np.random.Generator, scfg: dict[str, Any],
                ccfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """실제 촬영 사진(손상 없음) → 640x480 장면. 지폐 네 모서리로 마스크를 만든다.

    화면을 채우도록 확대하되 지폐가 잘리지 않게 하고, 모자라는 가장자리는 반사로 채운다.
    """
    W, H = scfg["size"]
    margin = float(scfg["margin_px"])
    quad = np.asarray(corners_xy, np.float32)
    h, w = photo.shape[:2]
    rot = rng.uniform(-8, 8) + (180.0 if rng.random() < float(scfg["flip180_prob"]) else 0.0)
    a = np.deg2rad(rot)
    R1 = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = quad.mean(axis=0)
    r = (quad - c) @ R1.T                                     # 회전 후 외곽 크기로 축척 상한을 정함
    bw = r[:, 0].max() - r[:, 0].min()
    bh = r[:, 1].max() - r[:, 1].min()
    cover = max(W / w, H / h)
    fit = min((W - 2 * margin) / max(bw, 1.0), (H - 2 * margin) / max(bh, 1.0))
    s = min(cover * rng.uniform(1.0, 1.2), fit * 0.999)
    R = R1 * s
    q = (quad - c) @ R.T
    tx = rng.uniform(margin - q[:, 0].min(), W - margin - q[:, 0].max())
    ty = rng.uniform(margin - q[:, 1].min(), H - margin - q[:, 1].max())
    A = np.hstack([R, (np.float32([tx, ty]) - R @ c)[:, None]]).astype(np.float32)
    scene = cv2.warpAffine(photo, A, (W, H), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
    q = (quad @ A[:, :2].T + A[:, 2]).astype(np.float32)
    mask = cv2.fillPoly(np.zeros((H, W), np.uint8), [np.int32(np.round(q))], 255)
    img, cam = _camera(scene, rng, ccfg)
    params = {"background": "real_photo", "scale": round(float(s), 3), "rotation_deg": round(float(rot), 1), **cam}
    return img, mask, q, params
