"""지폐 정규화 파이프라인.

  [1] 중복 제거        ingest/dedup.py         (메인 프로세스)
  [2][3] 디코딩        ingest/loader.py        EXIF 회전, sRGB 8비트
  [4] 1차 품질 필터    quality/pre_filter.py
  [5] 영역/모퉁이      geometry/detector.py, geometry/corners.py
  [6] 펴기+해상도      geometry/warp.py
  [7] 방향 정렬        geometry/orientation.py
  [8] 2차 품질 필터    quality/post_filter.py  (형상 불량 탈락, 화질/색 불량 quarantine)
  [8.5] 같은 사진 제거 quality/near_duplicate.py (데이터셋 간 + 증강 사본)
  [9] 사람 검수        review/sampler.py       (별도 명령: review, apply-review)
  [10] 저장            export/writer.py
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import time
from collections import Counter
from dataclasses import dataclass
from typing import Iterator, Optional, Union

import cv2
import numpy as np

from .config import Config, SourceSpec
from .export import writer
from .geometry import corners as corners_mod
from .geometry import detector, warp
from .geometry.orientation import ReferenceBank, apply_variant
from .ingest.dedup import Deduplicator, md5_hex
from .ingest.loader import RawItem, decode, iter_dataset
from .quality import near_duplicate, post_filter, pre_filter
from .schema import Quality, Reject, SampleMeta

log = logging.getLogger(__name__)


@dataclass
class ProcessedNote:
    meta: dict
    template: np.ndarray
    mask: np.ndarray


Result = Union[ProcessedNote, Reject]


def extract_notes(item: RawItem, cfg: Config, bank: Optional[ReferenceBank],
                  write: bool = True, md5: Optional[str] = None) -> list[Result]:
    """이미지 한 장 → 지폐(박스)별 결과. 단계 [2]~[8], write=True면 [10]까지."""
    spec: SourceSpec = cfg.source(item.source)
    md5 = md5 or md5_hex(item.data)
    fi = item.filename_info
    try:
        img = decode(item.data)
    except Exception as e:  # noqa: BLE001 - 손상 파일 등
        return [Reject(item.name, None, "decode", f"decode_error: {e}", source=spec.name)]

    results: list[Result] = []
    single = len(item.boxes) == 1

    for bi, box in enumerate(item.boxes):
        mapped = spec.classes.get(box.cls)
        if mapped is None:
            results.append(Reject(item.name, bi, "box", "not_banknote", metrics={"class": box.cls},
                                  source=spec.name))
            continue
        note, label_side = cfg.notes[mapped[0]], mapped[1]
        rej = lambda stage, reason, **m: Reject(item.name, bi, stage, reason, note.denomination, m,  # noqa: E731
                                                source=spec.name)

        xyxy = box.to_pixels(img.shape[1], img.shape[0])
        if xyxy[2] - xyxy[0] < 4 or xyxy[3] - xyxy[1] < 4:
            results.append(rej("box", "degenerate_box"))
            continue

        # [4] 1차 품질 필터
        pm = pre_filter.measure(img, xyxy)
        reason = pre_filter.check(pm, xyxy, img.shape, cfg["pre_filter"])
        if reason:
            results.append(rej("pre_filter", reason, **pm.__dict__))
            continue

        # [5] 영역 + 네 모퉁이
        #   다각형(세그멘테이션) 라벨이 있으면 그대로 지폐 마스크로 쓰고, 박스 라벨이면 GrabCut 으로 분할
        fg_full = np.zeros(img.shape[:2], np.uint8)
        poly = box.polygon_pixels(img.shape[1], img.shape[0])
        if poly is not None:
            cv2.fillPoly(fg_full, [poly], 255)
            quad = corners_mod.find_quad(fg_full)
            seg_method = "label_polygon"
        else:
            crop = detector.crop_box(img, xyxy, cfg["detect"]["crop_margin"])
            fg = detector.segment(crop, cfg["detect"]["work_size"], cfg["detect"]["grabcut_iters"])
            quad = corners_mod.find_quad(fg, crop.offset)
            ox, oy = crop.offset
            fg_full[oy:oy + fg.shape[0], ox:ox + fg.shape[1]] = fg
            seg_method = "grabcut"
        if quad is None:
            results.append(rej("detect", "no_contour"))
            continue

        # [6] 정면 펴기 + 해상도 통일
        size = note.template_size(cfg.px_per_mm)
        template, mask = warp.warp_note(img, fg_full, quad.corners, size)

        e = quad.edge_lengths
        # 기울어 찍혀 한쪽 방향만 눌린 경우도 잡도록 가로/세로 중 낮은 해상도를 쓴다
        src_ppm = float(min((e[0] + e[2]) / 2 / note.width_mm, (e[1] + e[3]) / 2 / note.height_mm))
        expected_aspect = note.width_mm / note.height_mm
        q = Quality(
            blur_var=pm.blur_var, brightness_mean=pm.brightness_mean, clipped_ratio=pm.clipped_ratio,
            src_px_per_mm=src_ppm, resolution_ratio=src_ppm / cfg.px_per_mm,
            aspect_error=abs(quad.aspect / expected_aspect - 1.0),
            straightness=quad.straightness, fill_ratio=float(np.mean(mask > 0)),
        )

        # [7] 방향 정렬
        ocfg = cfg["orientation"]
        # 기대하는 면: 라벨 클래스에 면이 있으면 그것, 아니면 단일 지폐 이미지의 파일명 F/B
        fn_side = fi.side if (single and fi.denomination == note.denomination) else None
        expected_side, expected_src = (label_side, "label") if label_side else (fn_side, "filename")
        variant, status = "identity", "unverified"
        side, side_source = (expected_side, expected_src) if expected_side else ("unknown", "none")
        ores = bank.match(template, note.denomination) if bank else None
        if ores is not None:
            q.orientation_score, q.orientation_margin = ores.score, ores.margin
            q.content_min_cell = ores.min_cell
            if ores.margin < ocfg["min_margin"] and ocfg["reject_uncertain"]:
                results.append(rej("orientation", "uncertain", **q.__dict__))
                continue
            if expected_side and ores.side != expected_side and ocfg["reject_side_conflict"]:
                results.append(rej("orientation", "side_conflict", expected_side=expected_side,
                                   expected_from=expected_src, matched_side=ores.side, **q.__dict__))
                continue
            variant, status, side, side_source = ores.variant, "verified", ores.side, "reference"
            template, mask = apply_variant(template, variant), apply_variant(mask, variant)
        elif ocfg["reject_unverified"]:
            results.append(rej("orientation", "no_reference", **q.__dict__))
            continue

        # [8] 2차 품질 필터 - 형상 불량은 탈락, 화질/색 불량은 quarantine 으로 따로 보관
        reason = post_filter.check(q, cfg["post_filter"], check_aspect=not spec.stretched)
        if reason:
            results.append(rej("post_filter", reason, **q.__dict__))
            continue
        ref = bank.get(note.denomination, side) if (bank and status == "verified") else None
        q.sharpness, q.contrast, q.color_shift = post_filter.measure_appearance(
            template, mask, ref.lab_ab if ref else None)
        qreason = post_filter.check_appearance(q, cfg["appearance_filter"])

        sid = writer.make_sample_id(spec.name, fi.original_file, md5, bi)
        tpath, mpath, jpath = writer.rel_paths(sid, note.denomination, side, quarantine=qreason is not None)
        meta = SampleMeta(
            sample_id=sid, dataset=spec.name, source=spec.source, source_file=item.name,
            original_file=fi.original_file, split=item.split, md5=md5, box_index=bi,
            denomination=note.denomination, side=side, side_source=side_source,
            label_side=label_side, background=fi.background, capture_angle=fi.capture_angle,
            original_index=fi.index, orientation_status=status,
            rotated_180=variant == "rot180", mirrored=variant in ("hflip", "vflip"),
            corners_xy=quad.corners.round(2).tolist(), corner_method=f"{seg_method}:{quad.method}",
            template_size=list(size), px_per_mm=cfg.px_per_mm,
            template_path=tpath, mask_path=mpath, metadata_path=jpath, quality=q,
            status="quarantine" if qreason else "clean", quarantine_reason=qreason,
            extra={"orientation_variant": variant, "n_boxes_in_image": len(item.boxes)},
        ).to_dict()

        # [10] 저장
        if write:
            writer.save_sample(cfg.output_dir, meta, template, mask)
        results.append(ProcessedNote(meta, template, mask))
    return results


# ---------------------------------------------------------------- 병렬 실행
_W: dict = {}


def _init_worker(cfg: Config) -> None:
    import cv2
    cv2.setNumThreads(1)
    _W["cfg"] = cfg
    _W["bank"] = ReferenceBank(cfg.references_dir)


def _work(args: tuple[RawItem, str]) -> list[dict]:
    item, md5 = args
    out = []
    for r in extract_notes(item, _W["cfg"], _W["bank"], write=True, md5=md5):
        out.append({"ok": r.meta} if isinstance(r, ProcessedNote) else {"reject": r.to_dict()})
    return out


def _fraction_filter(fraction: Optional[float]):
    if not fraction or fraction >= 1:
        return None
    # 원본 이름 해시 기반: 실행할 때마다, 그리고 데이터셋끼리도 같은 원본이 함께 뽑힌다
    from .ingest.loader import parse_filename
    return lambda name: int(md5_hex(parse_filename(name).stem.encode())[:8], 16) / 0xFFFFFFFF < fraction


def run(cfg: Config, workers: int = 0, limit: Optional[int] = None, overwrite: bool = False,
        fraction: Optional[float] = None, sources: Optional[list[str]] = None) -> dict:
    out_dir = cfg.output_dir
    specs = [cfg.source(n) for n in sources] if sources else cfg.sources
    writer.prepare_output(out_dir, overwrite)
    bank = ReferenceBank(cfg.references_dir)
    missing = [d for d in cfg.notes if not bank.has(d)]
    if missing:
        log.warning("기준 템플릿 없음: %s → 방향 정렬 미검증(unverified)으로 저장. "
                    "build-refs / set-ref 로 만든 뒤 다시 실행하세요.", missing)

    dedup = Deduplicator()
    rejects: list[dict] = []
    stats = Counter()

    def tasks() -> Iterator[tuple[RawItem, str]]:
        n = 0
        for spec in specs:
            log.info("소스 %s: %s", spec.name, spec.path.name)
            for item in iter_dataset(spec.path, list(spec.splits), _fraction_filter(fraction), spec.name):
                if limit is not None and n >= limit:
                    return
                n += 1
                stats["images"] += 1
                stats[f"images:{spec.name}"] += 1
                md5, first = dedup.check(item.data, f"{spec.name}:{item.name}")  # [1]
                if first:
                    rejects.append(Reject(item.name, None, "dedup", f"duplicate_of:{first}",
                                          source=spec.name).to_dict())
                    stats["duplicates"] += 1
                    continue
                yield item, md5

    workers = workers or max(1, mp.cpu_count() - 1)
    t0 = time.time()
    results_ok: list[dict] = []
    if workers == 1:
        _init_worker(cfg)
        results = map(_work, tasks())
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(cfg,))
        results = pool.imap_unordered(_work, tasks(), chunksize=4)
    try:
        for i, res in enumerate(results, 1):
            for r in res:
                if "ok" in r:
                    results_ok.append(r["ok"])
                else:
                    rejects.append(r["reject"])
            if i % 1000 == 0:
                log.info("%d장 처리, 저장 %d, %.1fs", i, len(results_ok), time.time() - t0)
    finally:
        if pool:
            pool.close()
            pool.join()

    # [8.5] 같은 사진 중복 제거
    ndcfg = cfg["near_duplicate"]
    if ndcfg["enabled"]:
        results_ok, dropped = near_duplicate.resolve(results_ok, out_dir, bank, float(ndcfg["min_similarity"]))
        for m, rep, sim in dropped:
            for key in ("template_path", "mask_path", "metadata_path"):
                (out_dir / m[key]).unlink(missing_ok=True)
            rejects.append(Reject(m["source_file"], m["box_index"], "near_duplicate",
                                  f"same_photo_as:{rep['sample_id']}", m["denomination"],
                                  {"similarity": round(sim, 4)}, source=m["dataset"]).to_dict())
        log.info("같은 사진 중복 %d개 제거", len(dropped))
        for m in results_ok:  # 대표 샘플의 메타데이터에 중복 수 반영
            if m.get("extra", {}).get("near_duplicates"):
                writer.write_metadata(out_dir, m)

    saved = sorted((m for m in results_ok if m["status"] == "clean"), key=lambda m: m["sample_id"])
    quarantined = sorted((m for m in results_ok if m["status"] != "clean"), key=lambda m: m["sample_id"])
    writer.write_jsonl(out_dir / writer.MANIFEST, saved)
    writer.write_jsonl(out_dir / writer.QUARANTINE_MANIFEST, quarantined)
    writer.write_jsonl(out_dir / writer.REJECTS, rejects)
    summary = _summarize(stats, saved, quarantined, rejects, time.time() - t0)
    (out_dir / writer.SUMMARY).write_text(writer.dumps(summary), encoding="utf-8")
    return summary


def _summarize(stats: Counter, saved: list[dict], quarantined: list[dict], rejects: list[dict],
               elapsed: float) -> dict:
    by_reason = Counter(f"{r['stage']}:{r['reason'].split(':')[0]}" for r in rejects)
    notes_seen = len(saved) + len(quarantined) + sum(v for k, v in by_reason.items()
                                  if not k.startswith(("dedup", "box:not_banknote", "decode", "near_duplicate")))
    return {
        "images": stats["images"],
        "images_by_dataset": {k.split(":", 1)[1]: v for k, v in stats.items() if k.startswith("images:")},
        "saved_by_dataset": dict(sorted(Counter(m["dataset"] for m in saved).items())),
        "quarantined_by_dataset": dict(sorted(Counter(m["dataset"] for m in quarantined).items())),
        "duplicates": stats["duplicates"],
        "banknote_boxes": notes_seen,
        "saved": len(saved),
        "quarantined": len(quarantined),
        "quarantine_by_reason": dict(Counter(m["quarantine_reason"] for m in quarantined).most_common()),
        "pass_rate": round(len(saved) / notes_seen, 4) if notes_seen else None,
        "rejects_by_reason": dict(by_reason.most_common()),
        "saved_by_group": dict(sorted(Counter(f"{m['denomination']}_{m['side']}" for m in saved).items())),
        "orientation_status": dict(Counter(m["orientation_status"] for m in saved)),
        "elapsed_sec": round(elapsed, 1),
    }
