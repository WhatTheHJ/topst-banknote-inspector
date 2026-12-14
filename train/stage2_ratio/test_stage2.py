"""2단계 모듈 단위 테스트 (python stage2_ratio/test_stage2.py 또는 pytest로 실행)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

TRAIN_ROOT = Path(__file__).resolve().parents[1]
if str(TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAIN_ROOT))

from stage2_ratio.dataset import (
    crop_and_letterbox,
    extract_bbox_xyxy,
    load_manifest_split,
    preprocess_rgb_to_tensor,
)
from stage2_ratio.model import BanknoteRatioNet, refund_decision


def test_crop_and_letterbox_preserves_aspect_and_shape() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # 200x100 영역을 빨강(BGR: 0,0,255)으로 칠함
    img[150:250, 200:400] = (0, 0, 255)
    roi = crop_and_letterbox(img, [200, 150, 400, 250], img_size=256, pad_ratio=0.0)

    assert roi.shape == (256, 256, 3)
    assert roi.dtype == np.uint8
    # 상단/하단 패딩은 회색(114, 114, 114)
    assert tuple(roi[0, 0]) == (114, 114, 114)
    assert tuple(roi[255, 255]) == (114, 114, 114)
    # 중앙 영역은 RGB 빨강(255, 0, 0)
    assert tuple(roi[128, 128]) == (255, 0, 0)

    t = preprocess_rgb_to_tensor(roi)
    assert t.shape == (3, 256, 256)
    assert t.dtype == torch.float32


def test_banknote_ratio_net_forward() -> None:
    x = torch.randn(2, 3, 256, 256)
    for backbone in ("resnet18", "mobilenet_v2"):
        model = BanknoteRatioNet(backbone=backbone, pretrained=False)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 4)
        ratios = out[:, 0]
        assert torch.all((ratios >= 0.0) & (ratios <= 1.0))


def test_refund_decision_thresholds() -> None:
    assert refund_decision(10000, 0.75) == ("full", 10000)
    assert refund_decision(10000, 0.7499) == ("half", 5000)
    assert refund_decision(10000, 0.40) == ("half", 5000)
    assert refund_decision(10000, 0.3999) == ("void", 0)
    assert refund_decision(50000, 0.50) == ("half", 25000)


def test_load_manifest_filters_negatives_and_normalizes_legacy() -> None:
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "manifest.jsonl"
        rows = [
            {"sample_id": "pos_1", "split": "train", "denomination": 10000, "side": "F",
             "remaining_ratio": 0.30, "refund_grade": "invalid", "is_negative": False},
            {"sample_id": "neg_1", "split": "train", "denomination": 0, "is_negative": True},
        ]
        mp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        loaded = load_manifest_split(mp, "train")
        assert [r["sample_id"] for r in loaded] == ["pos_1"]
        assert loaded[0]["refund_grade"] == "void"
        assert loaded[0]["remaining_ratio"] == 0.30


def test_load_split_jsonl_format_and_note_quad_fallback() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        lbl_dir = root / "labels"
        lbl_dir.mkdir(parents=True)
        rows = [
            {
                "sample_id": "1000_F_train_00000",
                "split": "train",
                "denomination": 1000,
                "side": "F",
                "area_ratio": 38.5,
                "verdict": "void",
                "note_quad": [[10, 20], [210, 20], [210, 120], [10, 120]],
                "is_negative": False,
            },
            {
                "sample_id": "neg_train_00000",
                "split": "train",
                "denomination": 0,
                "side": "N",
                "area_ratio": 0.0,
                "verdict": "none",
                "is_negative": True,
            },
        ]
        (lbl_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        loaded = load_manifest_split(root, "train")
        assert len(loaded) == 1
        assert loaded[0]["sample_id"] == "1000_F_train_00000"
        assert abs(loaded[0]["remaining_ratio"] - 0.385) < 1e-6
        assert loaded[0]["refund_grade"] == "void"
        assert loaded[0]["class_name"] == "1000_F"
        assert loaded[0]["class_id"] == 0
        assert extract_bbox_xyxy(loaded[0]) == [10.0, 20.0, 210.0, 120.0]


if __name__ == "__main__":
    test_crop_and_letterbox_preserves_aspect_and_shape()
    test_banknote_ratio_net_forward()
    test_refund_decision_thresholds()
    test_load_manifest_filters_negatives_and_normalizes_legacy()
    test_load_split_jsonl_format_and_note_quad_fallback()
    print("ALL STAGE 2 UNIT TESTS PASSED")
