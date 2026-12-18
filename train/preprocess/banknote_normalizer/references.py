"""방향 정렬용 기준 템플릿 만들기 (사람이 최종 선택).

build-refs: 권종×면 그룹마다 "단일 지폐 이미지"(파일명의 권종/면을 믿을 수 있음)에서
            1~6단계를 통과한 샘플을 모아, 서로 맞춰(4가지 방향 후보) 중앙값 합성한 뒤
            4가지 방향 후보를 번호 붙여 한 장의 시트로 저장한다.
set-ref:    사람이 시트를 보고 글자가 바로 읽히는 후보 번호를 고르면 references/{권종}_{면}.png 로 저장.
"""
from __future__ import annotations

import logging
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from common.image_io import read_image, save_png

from .config import Config
from .geometry.orientation import VARIANTS, apply_variant, descriptor, ncc
from .ingest.dedup import Deduplicator
from .ingest.loader import iter_dataset
from .pipeline import extract_notes

log = logging.getLogger(__name__)
VARIANT_NAMES = list(VARIANTS)


def _candidates_dir(cfg: Config) -> Path:
    return cfg.references_dir / "_candidates"


def build_refs(cfg: Config) -> None:
    per_group = int(cfg["references"]["samples_per_group"])
    groups: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
    dedup = Deduplicator()
    items = [it for spec in cfg.sources
             for it in iter_dataset(spec.path, list(spec.splits), source=spec.name) if len(it.boxes) == 1]
    random.Random(0).shuffle(items)

    for it in items:
        mapped = cfg.source(it.source).classes.get(it.boxes[0].cls)
        if mapped is None:
            continue
        denom, label_side = mapped
        fi = it.filename_info
        if fi.denomination is not None and fi.denomination != denom:
            continue  # 라벨과 파일명이 다르면 신뢰 불가
        side = label_side or fi.side
        if side is None or (label_side and fi.side and label_side != fi.side):
            continue
        key = (denom, side)
        if len(groups[key]) >= per_group:
            continue
        _, dup = dedup.check(it.data, f"{it.source}:{it.name}")
        if dup:
            continue
        for res in extract_notes(it, cfg, bank=None, write=False):
            if hasattr(res, "template"):
                groups[key].append(res.template)
        if len(groups) == len(cfg.notes) * 2 and all(len(v) >= per_group for v in groups.values()):
            break

    out = _candidates_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    for (denom, side), temps in sorted(groups.items()):
        if len(temps) < 5:
            log.warning("%s_%s: 샘플 부족(%d) - 건너뜀", denom, side, len(temps))
            continue
        consensus = _consensus(temps)
        save_png(out / f"{denom}_{side}_consensus.png", consensus)
        save_png(out / f"{denom}_{side}_sheet.png", _sheet(consensus))
        log.info("%s_%s: %d개 샘플로 합성 → %s", denom, side, len(temps), out / f"{denom}_{side}_sheet.png")
    log.info("시트를 보고 글자가 똑바로 읽히는 번호를 골라 set-ref 로 등록하세요.")


def _consensus(temps: list[np.ndarray]) -> np.ndarray:
    descs = [{v: descriptor(apply_variant(t, v)) for v in VARIANT_NAMES} for t in temps]
    # 씨앗: 다른 샘플들과 (가장 잘 맞는 방향 기준) 평균 유사도가 가장 높은 샘플
    n = len(temps)
    sim = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                sim[i, j] = max(ncc(descs[i]["identity"], descs[j][v]) for v in VARIANT_NAMES)
    seed = int(np.argmax(sim.sum(axis=1)))
    aligned = []
    for j in range(n):
        v = max(VARIANT_NAMES, key=lambda v: ncc(descs[seed]["identity"], descs[j][v]))
        if ncc(descs[seed]["identity"], descs[j][v]) > 0.2:
            aligned.append(apply_variant(temps[j], v))
    return np.median(np.stack(aligned), axis=0).astype(np.uint8)


def _sheet(img: np.ndarray) -> np.ndarray:
    tiles = []
    for i, v in enumerate(VARIANT_NAMES):
        t = apply_variant(img, v).copy()
        cv2.rectangle(t, (0, 0), (210, 44), (0, 0, 0), cv2.FILLED)
        cv2.putText(t, f"{i}: {v}", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        tiles.append(t)
    pad = np.full((img.shape[0], 12, 3), 255, np.uint8)
    top = np.hstack([tiles[0], pad, tiles[1]])
    bot = np.hstack([tiles[2], pad, tiles[3]])
    return np.vstack([top, np.full((12, top.shape[1], 3), 255, np.uint8), bot])


def set_ref(cfg: Config, denom: int, side: str, variant: str) -> Path:
    v = VARIANT_NAMES[int(variant)] if variant.isdigit() else variant
    src = _candidates_dir(cfg) / f"{denom}_{side}_consensus.png"
    img = read_image(src)
    if img is None:
        raise FileNotFoundError(f"{src} 없음 - 먼저 build-refs 를 실행하세요")
    dst = cfg.references_dir / f"{denom}_{side}.png"
    save_png(dst, apply_variant(img, v))
    log.info("기준 템플릿 저장: %s (%s)", dst, v)
    return dst
