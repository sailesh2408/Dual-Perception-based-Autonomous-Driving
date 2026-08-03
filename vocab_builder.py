"""Phase 1 - vocabulary construction.

Loads every ``future`` trajectory collected by ``data_collector.py``, flattens
each to a (N_POINTS*2,) vector and runs K-means to find ``K`` prototype
trajectories (the "planning vocabulary", Hydra-MDP). The K cluster centers are
reshaped back to (K, N_POINTS, 2) ego-frame paths and saved to ``vocab.npy``.

Usage:
    python vocab_builder.py            # uses K / paths from config.py
    python vocab_builder.py --k 64
"""
import argparse
import glob
import os

import numpy as np
from sklearn.cluster import KMeans

from config import DATA_DIR, VOCAB_PATH, K, N_POINTS


def load_futures(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "sample_*.npz")))
    if not files:
        raise FileNotFoundError(
            f"No samples found in {data_dir}. Run data_collector.py first."
        )
    futures = []
    for f in files:
        with np.load(f) as d:
            fut = d["future"]
            if fut.shape == (N_POINTS, 2):
                futures.append(fut.astype(np.float32))
    arr = np.stack(futures, axis=0)  # (S, N, 2)
    print(f"[vocab] loaded {arr.shape[0]} trajectories from {len(files)} files")
    return arr


def build_vocab(futures, k):
    s = futures.shape[0]
    flat = futures.reshape(s, -1)  # (S, N*2)
    km = KMeans(n_clusters=k, n_init=10, random_state=0)
    km.fit(flat)
    centers = km.cluster_centers_.reshape(k, N_POINTS, 2).astype(np.float32)
    # Sort prototypes by reach (endpoint forward distance) for stable indexing.
    order = np.argsort(centers[:, -1, 0])
    centers = centers[order]
    return centers


def parse_args():
    p = argparse.ArgumentParser(description="Build trajectory vocabulary via K-means")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--out", default=VOCAB_PATH)
    p.add_argument("--k", type=int, default=K)
    return p.parse_args()


def main():
    args = parse_args()
    futures = load_futures(args.data_dir)
    vocab = build_vocab(futures, args.k)
    np.save(args.out, vocab)
    print(f"[vocab] saved {vocab.shape} prototypes -> {args.out}")
    print(f"[vocab] forward reach range: "
          f"{vocab[:, -1, 0].min():.1f}..{vocab[:, -1, 0].max():.1f} m")


if __name__ == "__main__":
    main()
