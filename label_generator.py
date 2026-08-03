"""Phase 2 - offline label generation.

For every collected sample and every vocabulary prototype, computes the four
ground-truth sub-scores the multi-head scorer will be trained to predict:

  * imitation - exp(-ADE) against the logged human future,
  * collision - distance to the per-step actor snapshots,
  * drivable  - CARLA map lane membership (with --use-map) or a human-future
                corridor proxy (default, fully offline),
  * comfort   - static per-prototype kinematic smoothness.

Writes ``labels.npz`` with:
  * scores : (S, 4, K) float32, head order = config.HEAD_NAMES
  * files  : (S,) sample file paths (aligned with scores)

Usage:
    python label_generator.py
    python label_generator.py --use-map        # query the live CARLA map
"""
import argparse
import glob
import os

import numpy as np

from config import (
    DATA_DIR, VOCAB_PATH, BASE_DIR, N_POINTS, HEAD_NAMES, SCORE_EPS,
)
from modules.scoring import (
    collision_score, comfort_score, imitation_score, drivable_corridor_score,
)

LABELS_PATH = os.path.join(BASE_DIR, "labels.npz")


def collision_scores(vocab, actor_snaps):
    """vocab (K, N, 2), actor_snaps (N, MAX_ACTORS, 2) -> (K,) collision scores."""
    k = vocab.shape[0]
    min_d = np.full(k, np.inf)
    for t in range(N_POINTS):
        actors_t = actor_snaps[t]                      # (M, 2) with NaNs
        valid = actors_t[~np.isnan(actors_t).any(axis=1)]
        if len(valid) == 0:
            continue
        proto_t = vocab[:, t, :]                        # (K, 2)
        dx = proto_t[:, None, 0] - valid[None, :, 0]
        dy = proto_t[:, None, 1] - valid[None, :, 1]
        d = np.sqrt(dx * dx + dy * dy).min(axis=1)      # (K,)
        min_d = np.minimum(min_d, d)
    return np.array([
        1.0 if not np.isfinite(md) else collision_score(float(md)) for md in min_d
    ], dtype=np.float32)


def imitation_scores(vocab, future):
    return np.array([imitation_score(vocab[i], future) for i in range(vocab.shape[0])],
                    dtype=np.float32)


def comfort_scores(vocab):
    return np.array([comfort_score(vocab[i]) for i in range(vocab.shape[0])],
                    dtype=np.float32)


def drivable_scores_proxy(vocab, future):
    return np.array([drivable_corridor_score(vocab[i], future) for i in range(vocab.shape[0])],
                    dtype=np.float32)


def drivable_scores_map(vocab, ego_world, carla_map, carla_mod):
    import math
    ex, ey, eyaw = float(ego_world[0]), float(ego_world[1]), float(ego_world[2])
    cos_y, sin_y = math.cos(eyaw), math.sin(eyaw)
    k = vocab.shape[0]
    out = np.empty(k, dtype=np.float32)
    for i in range(k):
        on, n = 0, 0
        for idx in range(0, N_POINTS, 2):
            fwd, right = vocab[i, idx]
            wx = ex + fwd * cos_y - right * sin_y
            wy = ey + fwd * sin_y + right * cos_y
            wp = carla_map.get_waypoint(
                carla_mod.Location(x=float(wx), y=float(wy), z=0.0),
                project_to_road=False,
                lane_type=carla_mod.LaneType.Driving,
            )
            on += 1 if wp is not None else 0
            n += 1
        out[i] = float(np.clip(on / max(n, 1), SCORE_EPS, 1.0))
    return out


def main():
    parser = argparse.ArgumentParser(description="Generate scorer training labels")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--vocab", default=VOCAB_PATH)
    parser.add_argument("--out", default=LABELS_PATH)
    parser.add_argument("--use-map", action="store_true",
                        help="query the live CARLA map for drivable labels")
    args = parser.parse_args()

    vocab = np.load(args.vocab).astype(np.float64)  # (K, N, 2)
    files = sorted(glob.glob(os.path.join(args.data_dir, "sample_*.npz")))
    if not files:
        raise FileNotFoundError(f"No samples in {args.data_dir}")

    carla_map = carla_mod = None
    if args.use_map:
        import carla as carla_mod  # noqa: F811
        client = carla_mod.Client("localhost", 2000)
        client.set_timeout(20.0)
        carla_map = client.get_world().get_map()
        print("[labels] using live CARLA map for drivable labels")

    head_idx = {name: i for i, name in enumerate(HEAD_NAMES)}
    all_scores = np.empty((len(files), 4, vocab.shape[0]), dtype=np.float32)

    for s, f in enumerate(files):
        with np.load(f) as d:
            future = d["future"].astype(np.float64)
            actor_snaps = d["actor_snaps"].astype(np.float64)
            ego_world = d["ego_world"] if "ego_world" in d else None

        all_scores[s, head_idx["imitation"]] = imitation_scores(vocab, future)
        all_scores[s, head_idx["collision"]] = collision_scores(vocab, actor_snaps)
        all_scores[s, head_idx["comfort"]] = comfort_scores(vocab)
        if args.use_map and ego_world is not None:
            all_scores[s, head_idx["drivable"]] = drivable_scores_map(
                vocab, ego_world, carla_map, carla_mod)
        else:
            all_scores[s, head_idx["drivable"]] = drivable_scores_proxy(vocab, future)

        if (s + 1) % 500 == 0:
            print(f"[labels] {s + 1}/{len(files)} samples labeled")

    np.savez_compressed(args.out, scores=all_scores, files=np.array(files))
    print(f"[labels] saved {all_scores.shape} -> {args.out}")


if __name__ == "__main__":
    main()
