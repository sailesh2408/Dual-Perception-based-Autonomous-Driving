"""Hydra-MDP style multi-head scorer.

A shared image backbone (ResNet-34 by default, CLIP ViT-L for Phase 4) feeds
four independent heads. Each head outputs one score per vocabulary prototype:

    forward(image) -> (B, num_heads, K)   with values in (0, 1)

Head order matches config.HEAD_NAMES = (imitation, collision, drivable, comfort).
"""
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms

from config import K, HEAD_NAMES

CLIP_MODEL_ID = "openai/clip-vit-large-patch14"


def build_backbone(name):
    """Return (module, feature_dim). module maps image tensor -> (B, feature_dim)."""
    if name == "clip":
        from transformers import CLIPVisionModel

        class ClipBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.clip = CLIPVisionModel.from_pretrained(CLIP_MODEL_ID)

            def forward(self, x):
                return self.clip(pixel_values=x).pooler_output

        return ClipBackbone(), 1024

    # default: ResNet-34
    net = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.DEFAULT)
    feat_dim = net.fc.in_features  # 512
    net.fc = nn.Identity()
    return net, feat_dim


def build_transform(name):
    if name == "clip":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                  std=[0.26862954, 0.26130258, 0.27577711]),
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


class SafetyHeads(nn.Module):
    def __init__(self, k=K, num_heads=len(HEAD_NAMES), backbone="resnet34"):
        super().__init__()
        self.backbone_name = backbone
        self.k = k
        self.num_heads = num_heads
        self.backbone, feat_dim = build_backbone(backbone)
        self.heads = nn.ModuleList([nn.Linear(feat_dim, k) for _ in range(num_heads)])

    def forward(self, x):
        feats = self.backbone(x)                      # (B, feat_dim)
        outs = [torch.sigmoid(head(feats)) for head in self.heads]
        return torch.stack(outs, dim=1)               # (B, num_heads, K)
