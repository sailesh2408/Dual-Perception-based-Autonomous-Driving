"""Canonical sub-score formulas shared by the analytic planner and the offline
label generator, so the learned scorer is trained on the same definitions the
analytic planner uses.

All scores live in (0, 1]; higher = better.
"""
import numpy as np

from config import COLLISION_THRESHOLD, SCORE_EPS, DT

SAFE_DISTANCE = 6.0    # m: beyond this an actor no longer affects collision
LAT_ACCEL_MAX = 4.0    # m/s^2: comfort reference
TAU_IMITATION = 2.0    # m: average displacement error scale
LANE_HALF = 2.0        # m: corridor half-width for the drivable proxy


def collision_score(min_dist):
    if min_dist <= COLLISION_THRESHOLD:
        return SCORE_EPS
    frac = (min_dist - COLLISION_THRESHOLD) / (SAFE_DISTANCE - COLLISION_THRESHOLD)
    return float(np.clip(frac, SCORE_EPS, 1.0))


def comfort_score(path_ego, dt=DT):
    seg = np.diff(np.asarray(path_ego, dtype=np.float64), axis=0)
    ds = np.linalg.norm(seg, axis=1)
    speed = ds / dt
    headings = np.arctan2(seg[:, 1], seg[:, 0])
    dheading = np.diff(headings)
    dheading = (dheading + np.pi) % (2 * np.pi) - np.pi
    ds_mid = np.maximum(ds[1:], 1e-3)
    curvature = np.abs(dheading) / ds_mid
    lat_accel = (speed[1:] ** 2) * curvature
    cost = float(np.mean(lat_accel)) if len(lat_accel) else 0.0
    return float(np.clip(1.0 - cost / LAT_ACCEL_MAX, SCORE_EPS, 1.0))


def imitation_score(path_ego, human_future):
    """exp(-ADE / tau): average displacement error from the logged human path."""
    p = np.asarray(path_ego, dtype=np.float64)
    h = np.asarray(human_future, dtype=np.float64)
    ade = float(np.mean(np.linalg.norm(p - h, axis=1)))
    return float(np.clip(np.exp(-ade / TAU_IMITATION), SCORE_EPS, 1.0))


def drivable_corridor_score(path_ego, human_future):
    """Offline proxy when the CARLA map is unavailable: fraction of prototype
    points whose lateral distance to the nearest human-future point stays inside
    a lane half-width corridor."""
    p = np.asarray(path_ego, dtype=np.float64)
    h = np.asarray(human_future, dtype=np.float64)
    inside = 0
    for pt in p:
        d = np.min(np.linalg.norm(h - pt, axis=1))
        inside += 1 if d <= LANE_HALF else 0
    return float(np.clip(inside / len(p), SCORE_EPS, 1.0))
