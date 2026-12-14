"""원본 Roboflow zip에서 지폐가 없는 실물 배경(동전/빈 책상 등) 이미지를 추출해 합성 배경으로 활용."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

PREPROCESS_ROOT = Path(__file__).resolve().parent
if str(PREPROCESS_ROOT) not in sys.path:
    sys.path.insert(0, str(PREPROCESS_ROOT))

from banknote_normalizer.config import load_config
from common.image_io import load_srgb8
from common.paths import resolve


def _save_jpg(path: Path, img_bgr: np.ndarray, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise IOError(f"JPG 인코딩 실패: {path}")
    path.write_bytes(buf.tobytes())


def extract(
    normalize_cfg_path: Path | None = None,
    out_dir: Path | None = None,
    max_images: int = 200,
    min_side: int = 320,
) -> dict[str, int]:
    cfg = load_config(normalize_cfg_path)
    target_dir = out_dir or resolve("data/backgrounds")
    target_dir.mkdir(parents=True, exist_ok=True)

    seen_md5: set[str] = set()
    saved = 0
    scanned = 0
    by_source: dict[str, int] = {}

    for src in cfg.sources:
        if saved >= max_images:
            break
        zip_path = src.path
        if not zip_path.exists():
            alt = resolve("data/raw") / zip_path.name
            if alt.exists():
                zip_path = alt
            else:
                continue

        banknote_cls = set(src.classes.keys())
        src_saved = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            for split in src.splits:
                if saved >= max_images:
                    break
                prefix = f"{split}/images/"
                img_entries = sorted(n for n in names if n.startswith(prefix) and not n.endswith("/"))
                for img_name in img_entries:
                    if saved >= max_images:
                        break
                    scanned += 1
                    stem = Path(img_name).stem
                    lbl_name = f"{split}/labels/{stem}.txt"
                    is_bg = True
                    if lbl_name in names:
                        txt = zf.read(lbl_name).decode("utf-8", errors="ignore").strip()
                        for line in txt.splitlines():
                            parts = line.strip().split()
                            if not parts:
                                continue
                            try:
                                cid = int(parts[0])
                            except ValueError:
                                continue
                            if cid in banknote_cls:
                                is_bg = False
                                break
                    if not is_bg:
                        continue

                    raw_bytes = zf.read(img_name)
                    md5 = hashlib.md5(raw_bytes).hexdigest()
                    if md5 in seen_md5:
                        continue
                    seen_md5.add(md5)

                    try:
                        img = load_srgb8(raw_bytes)
                    except Exception:
                        continue
                    h, w = img.shape[:2]
                    if min(h, w) < min_side:
                        continue

                    out_path = target_dir / f"{src.name}_{split}_{md5[:10]}.jpg"
                    _save_jpg(out_path, img, quality=92)
                    saved += 1
                    src_saved += 1
        by_source[src.name] = src_saved

    summary = {"scanned": scanned, "saved": saved, "by_source": by_source}
    (target_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="지폐 없는 실물 배경 이미지 추출")
    ap.add_argument("--config", type=Path, help="normalize.yaml 경로")
    ap.add_argument("--out-dir", type=Path, help="출력 폴더 (기본 train/data/backgrounds)")
    ap.add_argument("--max-images", type=int, default=200)
    ap.add_argument("--min-side", type=int, default=320)
    args = ap.parse_args(argv)

    summary = extract(args.config, args.out_dir, max_images=args.max_images, min_side=args.min_side)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n활용 방법: train/preprocess/configs/damage.yaml 의")
    print("  scene.backgrounds_dir: data/backgrounds")
    print("설정을 유지한 채 damage_generator run 을 실행하면 추출된 실물 배경이 함께 사용됩니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
