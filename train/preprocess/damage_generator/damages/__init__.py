"""손상 유형 레지스트리. damage.yaml 의 damages 키 이름으로 찾는다."""
from __future__ import annotations

from typing import Any

from .base import Damage, DamageShape
from .burn import Burn
from .corner import Corner
from .cut import Cut
from .decay import Decay
from .tear import Tear

REGISTRY: dict[str, type[Damage]] = {c.name: c for c in (Tear, Burn, Cut, Corner, Decay)}


def build_damages(cfg: dict[str, Any], aging_cfg: dict[str, Any] | None = None) -> list[Damage]:
    out = []
    for name, dcfg in cfg.items():
        if name not in REGISTRY:
            raise KeyError(f"알 수 없는 손상 유형: {name} (가능: {sorted(REGISTRY)})")
        if float(dcfg.get("weight", 0)) > 0:
            d = REGISTRY[name](dcfg)
            if hasattr(d, "aging_cfg"):
                if aging_cfg is None:
                    raise ValueError(f"{name}: aging 설정 필요")
                d.aging_cfg = aging_cfg
            out.append(d)
    if not out:
        raise ValueError("weight > 0 인 손상 유형이 없음")
    return out


__all__ = ["Damage", "DamageShape", "REGISTRY", "build_damages"]
