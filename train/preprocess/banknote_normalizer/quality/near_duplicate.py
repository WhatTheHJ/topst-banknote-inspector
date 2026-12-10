"""[8.5] 같은 사진 중복 제거.

여러 데이터셋이 같은 원본 사진을 서로 다른 해상도/증강으로 담고 있고, 한 데이터셋 안에도
같은 원본의 증강 사본(회전/반전/기울임)이 있다. 해상도가 달라 MD5로는 안 걸리므로
정규화된 템플릿끼리 비교한다.

1) 후보: 권종·면이 같고 "사진 키"가 같은 샘플
   사진 키 = 파일명 규칙(권종_면_배경_각도_번호)이 있으면 그 문자열 (데이터셋 무관),
            없으면 데이터셋+원본 파일 이름
2) 확인: 기준 템플릿 성분을 뺀 잔차의 NCC. 같은 지폐 도안이라도 다른 사진이면 조명·주름·오염이
   달라 잔차가 서로 다르고, 같은 사진이면 잔차가 거의 같다.
3) 같은 사진 묶음에서 가장 좋은 샘플 하나만 남긴다 (clean 우선 → 내용 일치도 → 해상도).
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from common.image_io import read_image

from ..geometry.orientation import ReferenceBank, descriptor

_NOTE_KEY = re.compile(r"^\d+_[FB]_[A-Z]+_\d+_\d+$")


def photo_key(meta: dict) -> str:
    stem = meta["original_file"].rsplit(".", 1)[0]
    return stem if _NOTE_KEY.match(stem) else f"{meta['dataset']}:{stem}"


def residual(template: np.ndarray, ref_desc: Optional[np.ndarray]) -> np.ndarray:
    d = descriptor(template)
    if ref_desc is not None:
        d = d - (d @ ref_desc) / (ref_desc @ ref_desc) * ref_desc
    d = d - d.mean()
    return d / (np.linalg.norm(d) + 1e-9)


def _rank(meta: dict) -> tuple:
    q = meta["quality"]
    return (meta["status"] == "clean", q.get("orientation_score") or 0.0, q.get("resolution_ratio") or 0.0)


def resolve(metas: list[dict], out_dir: Path, bank: ReferenceBank,
            min_similarity: float) -> tuple[list[dict], list[tuple[dict, dict, float]]]:
    """(남길 샘플, [(버릴 샘플, 남긴 대표, 유사도)])."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for m in metas:
        groups[(m["denomination"], m["side"], photo_key(m))].append(m)

    keep, drop = [], []
    for (denom, side, _), ms in groups.items():
        if len(ms) == 1:
            keep.append(ms[0])
            continue
        ref = bank.get(denom, side)
        ref_desc = ref.desc if ref is not None else None
        vecs = [residual(read_image(out_dir / m["template_path"]), ref_desc) for m in ms]
        n = len(ms)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        sims = np.array([[float(vecs[i] @ vecs[j]) for j in range(n)] for i in range(n)])
        for i in range(n):
            for j in range(i + 1, n):
                if sims[i, j] >= min_similarity:
                    parent[find(i)] = find(j)
        clusters: dict[int, list[int]] = defaultdict(list)
        for i in range(n):
            clusters[find(i)].append(i)
        for idx in clusters.values():
            best = max(idx, key=lambda i: _rank(ms[i]))
            ms[best].setdefault("extra", {})["near_duplicates"] = len(idx) - 1
            keep.append(ms[best])
            for i in idx:
                if i != best:
                    drop.append((ms[i], ms[best], float(sims[i, best])))
    return keep, drop
