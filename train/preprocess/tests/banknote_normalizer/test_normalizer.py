import io

import cv2
import numpy as np
import pytest
from PIL import Image

from banknote_normalizer.geometry import corners, detector, warp
from banknote_normalizer.geometry.orientation import Reference, ReferenceBank, apply_variant
from banknote_normalizer.ingest.dedup import Deduplicator
from banknote_normalizer.ingest.loader import Box, parse_filename, parse_labels
from banknote_normalizer.quality import pre_filter
from common.image_io import load_srgb8


def _note(w=544, h=272, seed=0):
    """비대칭 무늬가 있는 가짜 지폐 (방향 판별이 가능하도록)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (200, 220, 180), np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img, (x, y), int(rng.integers(5, 30)), tuple(int(v) for v in rng.integers(0, 150, 3)), -1)
    cv2.putText(img, "1000", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (40, 40, 120), 6)
    return img


def _scene(note, quad, size=(800, 600)):
    W, H = size
    bg = np.full((H, W, 3), (60, 90, 120), np.uint8)
    h, w = note.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), np.float32(quad))
    warped = cv2.warpPerspective(note, M, (W, H))
    m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
    bg[m > 0] = warped[m > 0]
    return bg


def test_parse_filename():
    fi = parse_filename("10000_B_DESK_0_101_jpg.rf.5a045893480a4b7cead36bdb669e0209.jpg")
    assert (fi.denomination, fi.side, fi.background) == (10000, "B", "DESK")
    assert fi.original_file == "10000_B_DESK_0_101.jpg"
    assert (fi.capture_angle, fi.index) == (0, 101)
    assert parse_filename("10_1138_1_jpg.rf.ab12.jpg").side is None


def test_parse_labels_box_and_polygon():
    boxes = parse_labels("6 0.5 0.5 0.2 0.1\n4 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3\n")
    assert boxes[0] == Box(6, 0.5, 0.5, 0.2, 0.1)
    assert boxes[1].cls == 4 and boxes[1].w == pytest.approx(0.2)
    assert boxes[1].polygon == [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)]
    assert boxes[0].polygon is None


def test_dedup():
    d = Deduplicator()
    assert d.check(b"abc", "a")[1] is None
    assert d.check(b"abc", "b")[1] == "a"


def test_exif_rotation_and_16bit():
    im = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # 90도 회전
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    out = load_srgb8(buf.getvalue())
    assert out.shape == (40, 20, 3) and out.dtype == np.uint8

    buf = io.BytesIO()
    Image.fromarray(np.full((8, 8), 65535, np.uint16)).save(buf, "PNG")
    out = load_srgb8(buf.getvalue())
    assert out.dtype == np.uint8 and out.shape == (8, 8, 3) and out.min() == 255


def test_order_corners_puts_long_edge_on_top():
    pts = np.float32([[100, 100], [500, 100], [500, 300], [100, 300]])[[2, 0, 3, 1]]
    o = corners.order_corners(pts)
    assert np.allclose(o, [[100, 100], [500, 100], [500, 300], [100, 300]])


def test_detect_and_warp_recovers_note():
    note = _note()
    quad = [[180, 140], [600, 170], [590, 390], [160, 360]]
    scene = _scene(note, quad)
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    xyxy = (min(xs), min(ys), max(xs), max(ys))

    crop = detector.crop_box(scene, xyxy, 0.15)
    fg = detector.segment(crop, 400, 4)
    q = corners.find_quad(fg, crop.offset)
    assert q is not None
    assert np.max(np.linalg.norm(q.corners - np.float32(quad), axis=1)) < 6
    assert q.straightness < 0.01

    fg_full = np.zeros(scene.shape[:2], np.uint8)
    ox, oy = crop.offset
    fg_full[oy:oy + fg.shape[0], ox:ox + fg.shape[1]] = fg
    tpl, mask = warp.warp_note(scene, fg_full, q.corners, (544, 272))
    assert tpl.shape == (272, 544, 3)
    assert (mask > 0).mean() > 0.97
    ref = Reference.from_image(note)
    assert ref.cell_scores(tpl).mean() > 0.8


@pytest.mark.parametrize("variant", ["identity", "rot180", "hflip", "vflip"])
def test_orientation_recovers_variant(tmp_path, variant):
    front, back = _note(seed=1), _note(seed=2)
    cv2.imwrite(str(tmp_path / "1000_F.png"), front)
    cv2.imwrite(str(tmp_path / "1000_B.png"), back)
    bank = ReferenceBank(tmp_path)
    res = bank.match(apply_variant(back, variant), 1000)
    assert res.side == "B" and res.variant == variant and res.margin > 0.1


def test_pre_filter_rejects_blur_and_border():
    cfg = {"border_margin_px": 3, "min_box_short_side_px": 60, "blur_min_var": 60.0,
           "brightness_min": 50, "brightness_max": 225, "clipped_max_ratio": 0.2}
    scene = _scene(_note(), [[100, 100], [644, 100], [644, 372], [100, 372]])
    box = (90, 90, 654, 382)
    assert pre_filter.check(pre_filter.measure(scene, box), box, scene.shape, cfg) is None
    blurred = cv2.GaussianBlur(scene, (51, 51), 20)
    assert pre_filter.check(pre_filter.measure(blurred, box), box, scene.shape, cfg) == "blurry"
    edge = (0, 90, 654, 382)
    assert pre_filter.check(pre_filter.measure(scene, edge), edge, scene.shape, cfg) == "touches_border"


def test_sample_id_keeps_original_index():
    from banknote_normalizer.export.writer import make_sample_id, rel_paths
    sid = make_sample_id("km1", "10000_B_DESK_0_101.jpg", "5a045893480a4b7c", 2)
    assert sid == "km1_10000_B_DESK_0_101_5a045893_b2"
    t, m, j = rel_paths(sid, 10000, "B", quarantine=True)
    assert t == f"quarantine/templates/10000/B/{sid}.png" and j == f"quarantine/metadata/{sid}.json"


def test_appearance_flags_color_blur_haze():
    from banknote_normalizer.quality import post_filter
    from banknote_normalizer.schema import Quality
    cfg = {"max_color_shift": 15.0, "min_sharpness": 80.0, "min_contrast": 90.0}
    note = _note()
    mask = np.full(note.shape[:2], 255, np.uint8)
    ref = Reference.from_image(note)

    def flag(img):
        q = Quality(0, 0, 0)
        q.sharpness, q.contrast, q.color_shift = post_filter.measure_appearance(img, mask, ref.lab_ab)
        return post_filter.check_appearance(q, cfg)

    assert flag(note) is None
    blue = np.clip(note.astype(int) + (60, 0, -60), 0, 255).astype(np.uint8)
    assert flag(blue) == "color_cast"
    assert flag(cv2.GaussianBlur(note, (0, 0), 4)) == "soft"
    hazy = (note.astype(np.float32) * 0.3 + 170).astype(np.uint8)
    assert flag(hazy) == "low_contrast"


def test_near_duplicate_separates_same_photo_from_other_photo(tmp_path):
    from banknote_normalizer.quality.near_duplicate import residual
    design = _note(seed=5)
    ref = Reference.from_image(design)
    rng = np.random.default_rng(0)

    def photo(seed):  # 같은 도안 + 사진마다 다른 조명/얼룩
        r = np.random.default_rng(seed)
        light = cv2.resize(r.uniform(0.6, 1.2, (3, 6)).astype(np.float32), (544, 272))[..., None]
        img = design.astype(np.float32) * light
        for _ in range(6):
            cv2.circle(img, (int(r.integers(0, 544)), int(r.integers(0, 272))), 25, (90, 90, 90), -1)
        return np.clip(img, 0, 255).astype(np.uint8)

    a = photo(1)
    a2 = np.clip(cv2.GaussianBlur(a, (3, 3), 0).astype(int) + rng.integers(-4, 5, a.shape), 0, 255).astype(np.uint8)
    b = photo(2)
    same = residual(a, ref.desc) @ residual(a2, ref.desc)
    other = residual(a, ref.desc) @ residual(b, ref.desc)
    assert same > 0.9 and other < 0.5
