"""CLI 진입점 (train/preprocess 폴더에서 실행).

  python -m damage_generator run [--fraction F] [--workers N] [--overwrite]
  python -m damage_generator preview [--split train] [--n 24]
"""
from __future__ import annotations

import argparse
import json
import sys

from common.logging_utils import setup_logging

from .config import SPLITS, load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="damage_generator", description="손상 지폐 데이터 생성")
    ap.add_argument("--config", help="설정 파일 (기본 configs/damage.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="손상 데이터 생성")
    p.add_argument("--workers", type=int, default=0, help="프로세스 수 (0 = CPU-1)")
    p.add_argument("--fraction", type=float, default=1.0, help="생성 개수 비율 (예: 0.02, 시험용)")
    p.add_argument("--overwrite", action="store_true", help="기존 결과 삭제 후 다시 생성")

    p = sub.add_parser("preview", help="검수용 미리보기 시트 생성")
    p.add_argument("--split", choices=SPLITS, default="train")
    p.add_argument("--n", type=int, default=24)

    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)

    if args.cmd == "run":
        from .pipeline import run
        summary = run(cfg, workers=args.workers, fraction=args.fraction, overwrite=args.overwrite)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.cmd == "preview":
        from .pipeline import preview
        print(preview(cfg, args.split, args.n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
