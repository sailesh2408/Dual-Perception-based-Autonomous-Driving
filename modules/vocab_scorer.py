"""Runtime wrapper around the trained multi-head scorer.

Loads ``scorer.pt`` and turns a camera frame into the four per-prototype score
arrays the planner consumes (same keys as the analytic path), so swapping
analytic <-> learned scoring is just a config flag.
"""
import numpy as np
import torch
from PIL import Image

from config import SCORER_PATH, HEAD_NAMES
from modules.safety_heads import SafetyHeads, build_transform


class VocabScorer:
    def __init__(self, scorer_path=SCORER_PATH):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(scorer_path, map_location=self.device)
        self.backbone = ckpt.get("backbone", "resnet34")
        self.model = SafetyHeads(
            k=ckpt["k"], num_heads=ckpt["num_heads"], backbone=self.backbone)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.transform = build_transform(self.backbone)
        print(f"[scorer] loaded {scorer_path} (backbone={self.backbone}, K={ckpt['k']})")

    @torch.no_grad()
    def score(self, image):
        """image: RGB numpy (H, W, 3) or PIL.Image -> dict[name] -> (K,) np.float64."""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        x = self.transform(image).unsqueeze(0).to(self.device)
        pred = self.model(x)[0].cpu().numpy().astype(np.float64)  # (num_heads, K)
        return {name: pred[i] for i, name in enumerate(HEAD_NAMES)}
