"""[10] 저장: 템플릿 이미지, 전체 면적 마스크, 메타데이터(JSON) + 매니페스트/탈락 기록."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from common.image_io import save_png

SUBDIRS = ("templates", "masks", "metadata", "quarantine")
QUARANTINE_DIR = "quarantine"
MANIFEST = "manifest.jsonl"
QUARANTINE_MANIFEST = "quarantine.jsonl"
REJECTS = "rejects.jsonl"
SUMMARY = "summary.json"


def _clean(o: Any) -> Any:
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return _clean(o.item())
    return o


def dumps(o: Any) -> str:
    return json.dumps(_clean(o), ensure_ascii=False)


def make_sample_id(dataset: str, original_file: str, md5: str, box_index: int) -> str:
    """{데이터셋}_{원본 파일 이름(인덱스 번호 포함)}_{MD5 앞 8자리}_b{박스 번호}

    예: km1 의 10000_B_DESK_0_101.jpg 증강 사본 → km1_10000_B_DESK_0_101_5a045893_b0
    데이터셋끼리 원본 이름이 겹치므로 데이터셋 표시를 앞에 둔다.
    """
    stem = original_file.rsplit(".", 1)[0]
    return f"{dataset}_{stem}_{md5[:8]}_b{box_index}"


def rel_paths(sample_id: str, denom: int, side: str, quarantine: bool = False) -> tuple[str, str, str]:
    root = f"{QUARANTINE_DIR}/" if quarantine else ""
    return (f"{root}templates/{denom}/{side}/{sample_id}.png",
            f"{root}masks/{denom}/{side}/{sample_id}.png",
            f"{root}metadata/{sample_id}.json")


def write_metadata(out_dir: Path, meta: dict[str, Any]) -> None:
    p = out_dir / meta["metadata_path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_clean(meta), ensure_ascii=False, indent=2), encoding="utf-8")


def save_sample(out_dir: Path, meta: dict[str, Any], template: np.ndarray, mask: np.ndarray) -> None:
    save_png(out_dir / meta["template_path"], template)
    save_png(out_dir / meta["mask_path"], mask)
    write_metadata(out_dir, meta)


def prepare_output(out_dir: Path, overwrite: bool) -> None:
    if (out_dir / MANIFEST).exists() and not overwrite:
        raise FileExistsError(f"{out_dir} 에 이전 결과가 있습니다. 덮어쓰려면 --overwrite")
    for d in SUBDIRS:
        if (out_dir / d).exists():
            shutil.rmtree(out_dir / d)
    for f in (MANIFEST, QUARANTINE_MANIFEST, REJECTS, SUMMARY):
        (out_dir / f).unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(dumps(r) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
