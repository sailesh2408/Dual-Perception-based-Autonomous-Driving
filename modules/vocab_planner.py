"""Vocabulary planner.

Replaces analytic Frenet sampling with a fixed vocabulary of K prototype
trajectories (built offline by ``vocab_builder.py``). At every tick the planner
scores all K prototypes with four sub-scores (imitation, collision, drivable,
comfort), assembles them into a Hydra-MDP cost, and returns the best path plus
the TOP_N candidates (for the adapter + VLM).

Two scoring modes (config.USE_LEARNED_SCORER):
  * analytic (Phase 1) - scores derived from the CARLA world / map / route.
  * learned  (Phase 2) - scores predicted by the ResNet multi-head scorer.

Public API:
    planner = VocabPlanner(world)
    best_path, candidates = planner.plan(ego_transform, ego_speed,
                                         route_locations, image=None)
"""
import math

import numpy as np
import carla

from config import (
    VOCAB_PATH, TOP_N, ACTOR_RADIUS, SCORE_EPS,
    W_IMITATION, W_COLLISION, W_DRIVABLE, W_COMFORT, N_POINTS,
    USE_LEARNED_SCORER,
)
from modules.geometry import ego_path_to_world, world_to_ego
from modules.scoring import collision_score, comfort_score

ROUTE_MAX_DEV = 4.0       # m: lateral deviation from route that drives S_im to ~0


class VocabPlanner:
    def __init__(self, world, vocab_path=VOCAB_PATH):
        self.world = world
        self.map = world.get_map() if world is not None else None
        self.vocab = np.load(vocab_path).astype(np.float64)  # (K, N, 2)
        self.k = self.vocab.shape[0]
        self._comfort = self._precompute_comfort()  # (K,) static per prototype
        self._scorer = None  # lazily created for learned mode

    # ------------------------------------------------------------------ #
    # Public
    # ------------------------------------------------------------------ #
    def plan(self, ego_transform, ego_speed, route_locations=None, image=None):
        if USE_LEARNED_SCORER and image is not None:
            scores = self._learned_scores(image)
        else:
            scores = self._analytic_scores(ego_transform, ego_speed, route_locations)

        cost = -(
            W_IMITATION * np.log(scores["imitation"] + SCORE_EPS)
            + W_COLLISION * np.log(scores["collision"] + SCORE_EPS)
            + W_DRIVABLE * np.log(scores["drivable"] + SCORE_EPS)
            + W_COMFORT * np.log(scores["comfort"] + SCORE_EPS)
        )

        order = np.argsort(cost)  # ascending: best first
        candidates = []
        for rank, proto_idx in enumerate(order[:TOP_N]):
            candidates.append({
                "index": rank + 1,                    # 1-based label for VLM/overlay
                "proto_idx": int(proto_idx),
                "path_ego": self.vocab[proto_idx].astype(np.float32),
                "cost": float(cost[proto_idx]),
                "scores": {
                    "imitation": float(scores["imitation"][proto_idx]),
                    "collision": float(scores["collision"][proto_idx]),
                    "drivable": float(scores["drivable"][proto_idx]),
                    "comfort": float(scores["comfort"][proto_idx]),
                },
            })
        best_path = candidates[0]["path_ego"]
        return best_path, candidates

    # ------------------------------------------------------------------ #
    # Analytic scoring (Phase 1)
    # ------------------------------------------------------------------ #
    def _analytic_scores(self, ego_transform, ego_speed, route_locations):
        ego_xy = (ego_transform.location.x, ego_transform.location.y)
        ego_yaw = math.radians(ego_transform.rotation.yaw)
        ego_z = ego_transform.location.z

        actors_xy = self._nearby_actors(ego_transform.location)
        route_ego = self._route_to_ego(route_locations, ego_xy, ego_yaw)

        collision = np.empty(self.k)
        drivable = np.empty(self.k)
        imitation = np.empty(self.k)

        for i in range(self.k):
            world_path = ego_path_to_world(self.vocab[i], ego_xy, ego_yaw)
            collision[i] = self._collision_score(world_path, actors_xy)
            drivable[i] = self._drivable_score(world_path, ego_z)
            imitation[i] = self._route_score(self.vocab[i], route_ego)

        return {
            "imitation": imitation,
            "collision": collision,
            "drivable": drivable,
            "comfort": self._comfort,
        }

    def _nearby_actors(self, ego_loc):
        if self.world is None:
            return np.zeros((0, 2))
        out = []
        for actor in self.world.get_actors():
            tid = actor.type_id
            if not (tid.startswith("vehicle.") or tid.startswith("walker.")):
                continue
            loc = actor.get_location()
            d = math.hypot(loc.x - ego_loc.x, loc.y - ego_loc.y)
            if 0.5 < d <= ACTOR_RADIUS:
                out.append((loc.x, loc.y))
        return np.asarray(out) if out else np.zeros((0, 2))

    @staticmethod
    def _collision_score(world_path, actors_xy):
        if len(actors_xy) == 0:
            return 1.0
        # min distance from any path point to any actor
        dx = world_path[:, None, 0] - actors_xy[None, :, 0]
        dy = world_path[:, None, 1] - actors_xy[None, :, 1]
        min_d = float(np.sqrt(dx * dx + dy * dy).min())
        return collision_score(min_d)

    def _drivable_score(self, world_path, ego_z):
        if self.map is None:
            return 1.0
        on_road = 0
        n = 0
        for idx in range(0, N_POINTS, 2):  # subsample for speed
            p = world_path[idx]
            wp = self.map.get_waypoint(
                carla.Location(x=float(p[0]), y=float(p[1]), z=ego_z),
                project_to_road=False,
                lane_type=carla.LaneType.Driving,
            )
            on_road += 1 if wp is not None else 0
            n += 1
        return float(np.clip(on_road / max(n, 1), SCORE_EPS, 1.0))

    @staticmethod
    def _route_to_ego(route_locations, ego_xy, ego_yaw):
        if not route_locations:
            return None
        pts = np.array(
            [world_to_ego((loc.x, loc.y), ego_xy, ego_yaw) for loc in route_locations],
            dtype=np.float64,
        )
        # keep only the segment ahead of the ego
        ahead = pts[pts[:, 0] > -2.0]
        return ahead if len(ahead) >= 2 else pts

    @staticmethod
    def _route_score(path_ego, route_ego):
        if route_ego is None or len(route_ego) < 2:
            return 1.0
        endpoint = path_ego[-1]
        d = np.hypot(route_ego[:, 0] - endpoint[0], route_ego[:, 1] - endpoint[1])
        lateral_dev = float(d.min())
        return float(np.clip(1.0 - lateral_dev / ROUTE_MAX_DEV, SCORE_EPS, 1.0))

    def _precompute_comfort(self):
        comfort = np.empty(self.k)
        for i in range(self.k):
            comfort[i] = comfort_score(self.vocab[i])
        return comfort

    # ------------------------------------------------------------------ #
    # Learned scoring (Phase 2)
    # ------------------------------------------------------------------ #
    def _learned_scores(self, image):
        if self._scorer is None:
            from modules.vocab_scorer import VocabScorer
            self._scorer = VocabScorer()
        return self._scorer.score(image)
