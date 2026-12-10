"""CLI 진입점 (train/preprocess 폴더에서 실행).

  python -m banknote_normalizer build-refs                     # 기준 템플릿 후보 시트 생성
  python -m banknote_normalizer set-ref 10000 F 0              # 시트 보고 방향 후보 선택
  python -m banknote_normalizer run [--limit N | --fraction F] [--workers N] [--overwrite]
  python -m banknote_normalizer review [--per-group N]
  python -m banknote_normalizer apply-review <review.csv>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common.logging_utils import setup_logging

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="banknote_normalizer", description="지폐 데이터 정규화")
    ap.add_argument("--config", help="설정 파일 (기본 configs/normalize.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="정규화 실행 (단계 1~8, 10)")
    p.add_argument("--workers", type=int, default=0, help="프로세스 수 (0 = CPU-1)")
    p.add_argument("--limit", type=int, help="앞에서부터 N장만 처리 (시험용)")
    p.add_argument("--fraction", type=float, help="전체에서 고르게 이 비율만 처리 (예: 0.1, 시험용)")
    p.add_argument("--overwrite", action="store_true", help="기존 결과 삭제 후 다시 생성")
    p.add_argument("--sources", help="처리할 소스 이름 (쉼표 구분, 기본 전체. 예: km1,md)")

    sub.add_parser("build-refs", help="방향 정렬 기준 템플릿 후보 생성")
    p = sub.add_parser("set-ref", help="기준 템플릿 등록")
    p.add_argument("denomination", type=int)
    p.add_argument("side", choices=["F", "B"])
    p.add_argument("variant", help="시트 번호(0~3) 또는 identity/rot180/hflip/vflip")

    p = sub.add_parser("review", help="사람 검수용 샘플 시트 생성 (단계 9)")
    p.add_argument("--per-group", type=int)
    p = sub.add_parser("apply-review", help="검수 결과 반영")
    p.add_argument("csv", type=Path)

    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)

    if args.cmd == "run":
        from .pipeline import run
        summary = run(cfg, workers=args.workers, limit=args.limit, overwrite=args.overwrite,
                      fraction=args.fraction,
                      sources=args.sources.split(",") if args.sources else None)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.cmd == "build-refs":
        from .references import build_refs
        build_refs(cfg)
    elif args.cmd == "set-ref":
        from .references import set_ref
        set_ref(cfg, args.denomination, args.side, args.variant)
    elif args.cmd == "review":
        from .review.sampler import make_review
        make_review(cfg, args.per_group)
    elif args.cmd == "apply-review":
        from .review.sampler import apply_review
        apply_review(cfg, args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
