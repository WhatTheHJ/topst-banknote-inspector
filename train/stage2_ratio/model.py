"""2단계 잔존 비율 회귀 + 환불 등급 보조 분류 모델 (TOPST AI-G ONNX 호환)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def _build_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    try:
        if name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            in_feat = net.fc.in_features
            net.fc = nn.Identity()
            return net, in_feat
        if name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            net = models.resnet34(weights=weights)
            in_feat = net.fc.in_features
            net.fc = nn.Identity()
            return net, in_feat
        if name == "mobilenet_v2":
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            net = models.mobilenet_v2(weights=weights)
            in_feat = net.last_channel
            net.classifier = nn.Identity()
            return net, in_feat
    except Exception as exc:
        if pretrained:
            raise RuntimeError(
                f"사전학습 가중치({name}) 로드 실패: {exc}\n"
                "오프라인 환경이라면 --no-pretrained 옵션으로 테스트하세요."
            ) from exc
        raise
    raise ValueError(f"지원하지 않는 backbone: {name} (resnet18 | resnet34 | mobilenet_v2)")


class BanknoteRatioNet(nn.Module):
    """단일 출력 텐서 (B, 4) = [sigmoid(ratio), logit_void, logit_half, logit_full] 반환."""

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.encoder, in_features = _build_backbone(backbone, pretrained=pretrained)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        raw = self.head(feat)
        ratio = torch.sigmoid(raw[:, 0:1])
        grade_logits = raw[:, 1:4]
        return torch.cat([ratio, grade_logits], dim=1)


def refund_decision(
    denomination: int,
    remaining_ratio: float,
    full_min: float = 0.75,
    half_min: float = 0.40,
) -> tuple[str, int]:
    """한국은행 손상화폐 교환 기준에 따른 환불 등급(full/half/void)과 환불 금액(원)을 반환한다."""
    if remaining_ratio >= full_min:
        return "full", int(denomination)
    if remaining_ratio >= half_min:
        return "half", int(denomination) // 2
    return "void", 0
