"""Phase 2 - train the multi-head scorer.

Reads ``labels.npz`` (per-sample, per-prototype sub-scores) + the sample images
collected by ``data_collector.py`` and trains ``SafetyHeads`` to regress those
soft scores. Saves ``scorer.pt`` (state dict + backbone name + K).

Usage:
    python train_scorer.py --epochs 10 --batch-size 32
    python train_scorer.py --backbone clip          # Phase 4
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from config import SCORER_PATH, BASE_DIR, USE_CLIP_BACKBONE
from modules.safety_heads import SafetyHeads, build_transform

LABELS_PATH = os.path.join(BASE_DIR, "labels.npz")


class ScorerDataset(Dataset):
    def __init__(self, labels_path, transform):
        data = np.load(labels_path, allow_pickle=True)
        self.scores = data["scores"].astype(np.float32)   # (S, 4, K)
        self.files = [str(f) for f in data["files"]]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with np.load(self.files[i]) as d:
            bgr = d["image"]
        rgb = Image.fromarray(bgr[:, :, ::-1])
        img = self.transform(rgb)
        return img, torch.from_numpy(self.scores[i])


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = "clip" if (args.backbone == "clip" or USE_CLIP_BACKBONE) else "resnet34"

    transform = build_transform(backbone)
    ds = ScorerDataset(args.labels, transform)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.workers, pin_memory=(device == "cuda"))
    print(f"[train] {len(ds)} samples, backbone={backbone}, device={device}")

    model = SafetyHeads(k=ds.scores.shape[2], num_heads=ds.scores.shape[1],
                        backbone=backbone).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for imgs, targets in dl:
            imgs, targets = imgs.to(device), targets.to(device)
            opt.zero_grad()
            pred = model(imgs)                 # (B, 4, K)
            loss = criterion(pred, targets)
            loss.backward()
            opt.step()
            total += loss.item() * imgs.size(0)
        print(f"[train] epoch {epoch + 1}/{args.epochs}  loss={total / len(ds):.4f}")

    torch.save({
        "state_dict": model.state_dict(),
        "backbone": backbone,
        "k": ds.scores.shape[2],
        "num_heads": ds.scores.shape[1],
    }, args.out)
    print(f"[train] saved -> {args.out}")


def parse_args():
    p = argparse.ArgumentParser(description="Train the multi-head trajectory scorer")
    p.add_argument("--labels", default=LABELS_PATH)
    p.add_argument("--out", default=SCORER_PATH)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--backbone", choices=["resnet34", "clip"], default="resnet34")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
