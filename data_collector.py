"""Phase 1 - data collection.

Drives CARLA's built-in TrafficManager autopilot (the "expert") and records, at
0.5 s keyframes:

  * the front camera RGB frame,
  * ego pose / speed,
  * the *future* ego trajectory (next N_POINTS keyframes) expressed in the
    keyframe's ego frame  -> used to build the vocabulary and the imitation
    target,
  * per-future-step snapshots of nearby actor positions (ego frame)  -> used to
    compute collision labels in Phase 2,
  * the future is only written once N_POINTS subsequent keyframes exist.

Each sample is written to ``data/sample_XXXXXXX.npz``.

Usage:
    python data_collector.py --samples 20000 --num-vehicles 60
"""
import argparse
import os
import math
import random
import queue
import collections

import numpy as np

import carla

from config import (
    DATA_DIR, FIXED_DELTA, TICKS_PER_WAYPOINT, N_POINTS, ACTOR_RADIUS,
    IMG_W, IMG_H, CAM_FOV, CAM_X, CAM_Z,
)
from modules.geometry import world_to_ego

MAX_ACTORS = 32  # per-step actor snapshot cap (padded with NaN)


def _carla_image_to_bgr(img):
    arr = np.frombuffer(img.raw_data, dtype=np.uint8)
    arr = arr.reshape((img.height, img.width, 4))[:, :, :3]
    return arr.copy()


def _speed(vehicle):
    v = vehicle.get_velocity()
    return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


def _nearby_actor_positions(world, ego_loc):
    out = []
    for actor in world.get_actors():
        tid = actor.type_id
        if not (tid.startswith("vehicle.") or tid.startswith("walker.")):
            continue
        loc = actor.get_location()
        d = math.hypot(loc.x - ego_loc.x, loc.y - ego_loc.y)
        if 0.5 < d <= ACTOR_RADIUS:  # >0.5 skips the ego itself
            out.append((loc.x, loc.y))
    return np.asarray(out, dtype=np.float64) if out else np.zeros((0, 2))


def collect(args):
    os.makedirs(DATA_DIR, exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()

    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = FIXED_DELTA
    world.apply_settings(settings)

    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)

    bp_lib = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()

    # --- ego ---
    ego_bp = bp_lib.find("vehicle.tesla.model3")
    ego_bp.set_attribute("role_name", "ego_vehicle")
    ego = world.spawn_actor(ego_bp, spawn_points[0])
    ego.set_autopilot(True, tm.get_port())

    # --- ambient traffic (gives the collector interesting interactions) ---
    traffic = []
    vehicle_bps = list(bp_lib.filter("vehicle.*"))
    for sp in spawn_points[1:1 + args.num_vehicles]:
        bp = random.choice(vehicle_bps)
        npc = world.try_spawn_actor(bp, sp)
        if npc is not None:
            npc.set_autopilot(True, tm.get_port())
            traffic.append(npc)
    print(f"[collector] spawned ego + {len(traffic)} traffic vehicles")

    # --- camera (must match main_agent.py / config.py) ---
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(IMG_W))
    cam_bp.set_attribute("image_size_y", str(IMG_H))
    cam_bp.set_attribute("fov", str(CAM_FOV))
    camera = world.spawn_actor(
        cam_bp,
        carla.Transform(carla.Location(x=CAM_X, z=CAM_Z)),
        attach_to=ego,
    )
    image_queue = queue.Queue()
    camera.listen(image_queue.put)

    # warm up the traffic manager + camera
    for _ in range(20):
        world.tick()
        try:
            image_queue.get(timeout=2.0)
        except queue.Empty:
            pass

    # pending keyframes waiting for their future to materialise
    pending = collections.deque()
    tick = 0
    saved = 0

    try:
        while saved < args.samples:
            world.tick()
            tick += 1

            try:
                img = image_queue.get(timeout=2.0)
            except queue.Empty:
                continue

            if tick % TICKS_PER_WAYPOINT != 0:
                continue

            # ---- new keyframe ----
            tf = ego.get_transform()
            ego_xy = (tf.location.x, tf.location.y)
            ego_yaw = math.radians(tf.rotation.yaw)
            keyframe = {
                "ego_xy": ego_xy,
                "ego_yaw": ego_yaw,
                "speed": _speed(ego),
                "image": _carla_image_to_bgr(img),
                "actors_world": _nearby_actor_positions(world, tf.location),
            }
            pending.append(keyframe)

            # ---- can we finalise the oldest keyframe? ----
            # We need the anchor + N_POINTS future keyframes.
            if len(pending) < N_POINTS + 1:
                continue

            anchor = pending.popleft()
            futures = list(pending)[:N_POINTS]

            a_xy = anchor["ego_xy"]
            a_yaw = anchor["ego_yaw"]

            # future ego trajectory in the anchor ego frame
            future_ego = np.array(
                [world_to_ego(kf["ego_xy"], a_xy, a_yaw) for kf in futures],
                dtype=np.float32,
            )  # (N, 2)

            # per-step actor snapshots in the anchor ego frame, padded to MAX_ACTORS
            actor_snaps = np.full((N_POINTS, MAX_ACTORS, 2), np.nan, dtype=np.float32)
            for t, kf in enumerate(futures):
                aw = kf["actors_world"]
                for j in range(min(len(aw), MAX_ACTORS)):
                    actor_snaps[t, j] = world_to_ego(aw[j], a_xy, a_yaw)

            path = os.path.join(DATA_DIR, f"sample_{saved:07d}.npz")
            np.savez_compressed(
                path,
                image=anchor["image"],          # (H, W, 3) BGR uint8
                future=future_ego,              # (N, 2) ego frame
                speed=np.float32(anchor["speed"]),
                actor_snaps=actor_snaps,        # (N, MAX_ACTORS, 2) ego frame, NaN-padded
                ego_world=np.array([a_xy[0], a_xy[1], a_yaw], dtype=np.float64),  # x, y, yaw(rad)
            )
            saved += 1
            if saved % 200 == 0:
                print(f"[collector] saved {saved}/{args.samples} samples")
    finally:
        print("[collector] shutting down...")
        try:
            camera.stop()
        except RuntimeError:
            pass
        for actor in [camera, ego, *traffic]:
            try:
                actor.destroy()
            except RuntimeError:
                pass
        tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        print(f"[collector] done. {saved} samples in {DATA_DIR}")


def parse_args():
    p = argparse.ArgumentParser(description="Collect CARLA autopilot trajectory data")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--samples", type=int, default=20000,
                   help="number of trajectory samples to save")
    p.add_argument("--num-vehicles", type=int, default=60,
                   help="ambient traffic vehicles")
    return p.parse_args()


if __name__ == "__main__":
    collect(parse_args())
