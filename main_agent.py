"""Main inference loop for the VLM vocabulary-planner agent.

Pipeline per tick:
    camera + ego state + route
        -> VocabPlanner.plan()            (K=64 prototypes -> top-5 candidates)
        -> TrajectoryAdapter.overlay()    (numbered colour paths on the frame)
        -> Qwen3-VL (async worker thread)  (candidate_pick / OVERRIDE / risk)
        -> StanleyPIDController.run()      (follow the chosen path)
        -> carla.VehicleControl

The VLM runs off the critical path in a worker thread, so the sim never stalls
waiting on inference. Because the decision is therefore always *late*, it carries
a frame stamp and expires (see DECISION_TTL_FRAMES): a stale verdict is never
latched, it decays back to the analytic planner.

Unlike the old build, the car is driven by our controller (NOT TrafficManager).
TrafficManager autopilot is only used by data_collector.py.
"""
import math
import os
import queue
import random
import threading
import traceback

import carla
import cv2
import numpy as np
from PIL import Image

from config import (
    FIXED_DELTA, VLM_EVERY, IMG_W, IMG_H, CAM_FOV, CAM_X, CAM_Z,
    RISK_BRAKE_THRESHOLD, USE_LEARNED_SCORER, T_HORIZON, TARGET_SPEED,
    VOCAB_PATH, SCORER_PATH,
)
from modules.geometry import world_to_ego
from modules.vocab_planner import VocabPlanner
from modules.trajectory_adapter import TrajectoryAdapter
from modules.controller import StanleyPIDController
from modules.qwen3_module import VLM_Brain

WINDOW = "VLM Vocabulary Planner"

# A VLM verdict older than this many sim frames is discarded. Inference is slow
# and unbounded; without an expiry a hung/dead worker would latch its last
# answer forever (a stale STOP freezes the car, a stale "clear" drives it into a
# hazard that appeared afterwards).
DECISION_TTL_FRAMES = VLM_EVERY * 5

# Used at startup and whenever the VLM verdict has expired: defer to the
# analytic planner, whose collision/drivable scores still run every frame.
NEUTRAL_DECISION = {"risk_score": 0, "candidate_pick": 1,
                    "override": "NONE", "reason": "planner only (no VLM verdict)"}

SETTLE_TICKS = 20         # physics warmup ticks before attaching the camera
ROUTE_MIN_POINTS = 20     # retrace once the remaining route drops below this
ROUTE_RETRACE_COOLDOWN = 20   # frames; stops GRP thrashing on short routes
DEST_MIN_DISTANCE = 50.0  # m: don't pick a destination on top of the ego


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def safe_destroy(actor):
    try:
        if actor is not None:
            actor.destroy()
    except RuntimeError:
        pass


def as_int(value, default=0):
    """Coerce a VLM-supplied field to int without ever raising."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def ego_speed(vehicle):
    v = vehicle.get_velocity()
    return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


def preflight():
    """Fail early, with an actionable message, on missing build artifacts."""
    if not os.path.exists(VOCAB_PATH):
        raise SystemExit(
            f"[main] missing vocabulary: {VOCAB_PATH}\n"
            "       Build it first:\n"
            "         python data_collector.py     # collect ego futures\n"
            "         python vocab_builder.py      # K-means -> vocab.npy"
        )
    if USE_LEARNED_SCORER and not os.path.exists(SCORER_PATH):
        raise SystemExit(
            f"[main] USE_LEARNED_SCORER=True but {SCORER_PATH} is missing.\n"
            "       Run `python train_scorer.py`, or set USE_LEARNED_SCORER=False."
        )


def get_route_planner(carla_map):
    try:
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        return GlobalRoutePlanner(carla_map, 2.0)
    except Exception as e:  # agents package not on PYTHONPATH
        print(f"[main] GlobalRoutePlanner unavailable ({e}); using lane-follow fallback")
        return None


def trace_route(grp, carla_map, start_loc, end_loc):
    if grp is not None:
        try:
            route = grp.trace_route(start_loc, end_loc)
            return [wp.transform.location for wp, _ in route]
        except Exception as e:
            print(f"[main] trace_route failed ({e}); using lane-follow fallback")
    locs = []
    wp = carla_map.get_waypoint(start_loc)
    for _ in range(300):
        nxt = wp.next(2.0)
        if not nxt:
            break
        wp = nxt[0]
        locs.append(wp.transform.location)
    return locs


def spawn_ego(world, ego_bp, spawn_points):
    """Try spawn points in order so the ego gets a valid forward route."""
    if not spawn_points:
        raise SystemExit("[main] map has no spawn points")
    for sp in spawn_points:
        vehicle = world.try_spawn_actor(ego_bp, sp)
        if vehicle is not None:
            return vehicle
    raise SystemExit("[main] could not spawn ego vehicle; every spawn point is blocked")


def pick_destination(spawn_points, ego_location):
    """A spawn point far enough away to be worth routing to."""
    far = [sp for sp in spawn_points
           if sp.location.distance(ego_location) > DEST_MIN_DISTANCE]
    return random.choice(far or spawn_points).location


def advance_route(route_locations, ego_transform):
    """Drop route points the ego has already passed."""
    ego_xy = (ego_transform.location.x, ego_transform.location.y)
    ego_yaw = math.radians(ego_transform.rotation.yaw)
    while route_locations:
        fwd, _ = world_to_ego(
            (route_locations[0].x, route_locations[0].y), ego_xy, ego_yaw)
        if fwd < 0.0:
            route_locations.pop(0)
        else:
            break
    return route_locations


def grab_frame(image_queue, frame_id, timeout=2.0):
    """Return the sensor image for ``frame_id``, discarding anything older.

    In synchronous mode the sensor is expected to produce exactly one image per
    tick, but a single dropped or duplicated frame would otherwise offset the
    queue permanently and we would plan on a stale image forever.
    """
    while True:
        try:
            img = image_queue.get(timeout=timeout)
        except queue.Empty:
            return None
        if img.frame >= frame_id:
            return img


def draw_hud(image, decision, selected_index, target_speed, cur_speed, stale):
    risk = max(0, min(10, as_int(decision.get("risk_score"), 0)))
    cv2.rectangle(image, (20, 20), (320, 60), (50, 50, 50), -1)
    cv2.rectangle(image, (20, 20), (20 + 30 * risk, 60), (0, 0, 255), -1)
    cv2.putText(image, f"RISK {risk}/10", (25, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(image, f"PICK #{selected_index}", (25, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(image, f"v {cur_speed:.1f} -> {target_speed:.1f} m/s", (25, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if stale:
        cv2.putText(image, "VLM STALE", (25, 148),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    reason = str(decision.get("reason", ""))[:60]
    cv2.putText(image, reason, (20, image.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def pick_candidate(decision, candidates):
    """Return (selected_path, selected_index, force_brake)."""
    if not candidates:
        return None, 0, True

    fallback = candidates[0]
    if str(decision.get("override", "")).upper() == "STOP":
        return fallback["path_ego"], fallback["index"], True
    if as_int(decision.get("risk_score"), 0) >= RISK_BRAKE_THRESHOLD:
        return fallback["path_ego"], fallback["index"], True

    pick = decision.get("candidate_pick")
    if pick is not None:
        pick = as_int(pick, -1)
        for c in candidates:
            if c["index"] == pick:
                return c["path_ego"], pick, False
    # default: planner's best
    return fallback["path_ego"], fallback["index"], False


def window_closed():
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return False


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    preflight()

    client = carla.Client("localhost", 2000)
    client.set_timeout(20.0)
    world = client.get_world()
    carla_map = world.get_map()

    original_settings = world.get_settings()
    vehicle = None
    camera = None
    vlm_thread = None

    # ---- ASYNC VLM STATE ----
    # `decision` is written by the worker and read by the sim loop, so it lives
    # behind a lock together with the frame it was requested on (for expiry).
    vlm_lock = threading.Lock()
    vlm_state = {"decision": dict(NEUTRAL_DECISION), "frame": -DECISION_TTL_FRAMES}
    vlm_busy = threading.Event()
    shutdown = threading.Event()

    # Everything below runs inside try/finally: if setup fails (model load,
    # missing vocab, blocked spawn) we must still take the server out of
    # synchronous mode, or CARLA is left frozen for the next run.
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = FIXED_DELTA
        world.apply_settings(settings)

        bp = world.get_blueprint_library()
        spawn_points = carla_map.get_spawn_points()
        ego_bp = bp.find("vehicle.tesla.model3")
        ego_bp.set_attribute("role_name", "ego_vehicle")
        vehicle = spawn_ego(world, ego_bp, spawn_points)

        # planner / adapter / controller / brain
        planner = VocabPlanner(world)
        adapter = TrajectoryAdapter()
        controller = StanleyPIDController()
        brain = VLM_Brain()

        # ---- PHYSICS WARMUP ----
        # Let the car drop ~0.5 m onto the road, held on the brake so it does
        # not creep, before anything reads its pose.
        print("[main] settling vehicle physics to the tarmac...")
        vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
        for _ in range(SETTLE_TICKS):
            world.tick()
        vehicle.apply_control(carla.VehicleControl())

        # route (traced from the settled pose)
        grp = get_route_planner(carla_map)
        destination = pick_destination(spawn_points, vehicle.get_transform().location)
        route_locations = trace_route(
            grp, carla_map, vehicle.get_transform().location, destination)
        print(f"[main] route has {len(route_locations)} points")

        # camera (attached after the drop so it does not bounce violently)
        cam_bp = bp.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(IMG_W))
        cam_bp.set_attribute("image_size_y", str(IMG_H))
        cam_bp.set_attribute("fov", str(CAM_FOV))
        camera = world.spawn_actor(
            cam_bp, carla.Transform(carla.Location(x=CAM_X, z=CAM_Z)), attach_to=vehicle)

        image_queue = queue.Queue()
        camera.listen(image_queue.put)

        frame = 0
        last_retrace = -ROUTE_RETRACE_COOLDOWN

        def vlm_worker(img_array, req_frame):
            try:
                new_decision = brain.analyze_frame(Image.fromarray(img_array))
                if shutdown.is_set():
                    return
                with vlm_lock:
                    vlm_state["decision"] = new_decision
                    vlm_state["frame"] = req_frame
                print(f"[Qwen3-Async] frame={req_frame} "
                      f"risk={new_decision.get('risk_score')} "
                      f"pick={new_decision.get('candidate_pick')} "
                      f"override={new_decision.get('override')}")
            except Exception:
                print("[Qwen3-Async] inference error:")
                traceback.print_exc()
            finally:
                vlm_busy.clear()

        while True:
            try:
                frame_id = world.tick()
            except RuntimeError as e:
                print(f"[main] tick failed ({e}); stopping")
                break

            img = grab_frame(image_queue, frame_id)
            if img is None:
                print("[main] no camera frame within timeout; stopping")
                break

            bgr = np.frombuffer(img.raw_data, dtype=np.uint8)
            bgr = bgr.reshape((img.height, img.width, 4))[:, :, :3].copy()

            frame += 1
            ego_tf = vehicle.get_transform()
            spd = ego_speed(vehicle)

            # refresh route if we are running out of points (rate-limited: a
            # short/dead-end route would otherwise re-run the GRP every frame)
            route_locations = advance_route(route_locations, ego_tf)
            if (len(route_locations) < ROUTE_MIN_POINTS
                    and frame - last_retrace >= ROUTE_RETRACE_COOLDOWN):
                last_retrace = frame
                destination = pick_destination(spawn_points, ego_tf.location)
                route_locations = trace_route(
                    grp, carla_map, ego_tf.location, destination)

            # ---- plan ----
            # cvtColor (not a [:, :, ::-1] view): downstream PIL/torch consumers
            # need a positive-stride, contiguous buffer.
            scorer_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if USE_LEARNED_SCORER else None
            _, candidates = planner.plan(ego_tf, spd, route_locations, image=scorer_img)

            # ---- visualize ----
            overlay = adapter.overlay(bgr, candidates)

            # ---- VLM (asynchronous, off the critical path) ----
            if frame % VLM_EVERY == 0 and not vlm_busy.is_set() and not shutdown.is_set():
                vlm_busy.set()
                # snapshot before the HUD is drawn, so the VLM sees only the
                # candidate overlay it is being asked to judge
                annotated_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                vlm_thread = threading.Thread(
                    target=vlm_worker, args=(annotated_rgb, frame), daemon=True)
                vlm_thread.start()

            # ---- read the verdict once per frame, so control and HUD agree ----
            with vlm_lock:
                decision = vlm_state["decision"]
                decision_frame = vlm_state["frame"]
            stale = (frame - decision_frame) > DECISION_TTL_FRAMES
            if stale:
                decision = NEUTRAL_DECISION

            # ---- select + control ----
            sel_path, sel_idx, force_brake = pick_candidate(decision, candidates)
            if force_brake or sel_path is None:
                control = controller.hard_brake()
                target_speed = 0.0
            else:
                target_speed = min(max(float(sel_path[-1, 0]), 0.0) / T_HORIZON,
                                   TARGET_SPEED)
                control = controller.run(sel_path, spd, target_speed)
            vehicle.apply_control(control)

            # ---- HUD / display ----
            draw_hud(overlay, decision, sel_idx, target_speed, spd, stale)
            cv2.imshow(WINDOW, overlay)
            if (cv2.waitKey(1) & 0xFF) == ord("q") or window_closed():
                break

    except KeyboardInterrupt:
        print("\n[main] interrupted")
    finally:
        print("[main] safe shutdown...")
        shutdown.set()
        if vlm_thread is not None and vlm_thread.is_alive():
            print("[main] waiting for in-flight VLM inference...")
            # daemon threads are killed mid-CUDA-call at interpreter exit;
            # joining first avoids the resulting crash on teardown
            vlm_thread.join(timeout=30.0)
        if camera is not None:
            try:
                camera.stop()   # no more callbacks into a dying queue
            except RuntimeError:
                pass
        try:
            world.apply_settings(original_settings)
        except RuntimeError:
            pass
        safe_destroy(camera)
        safe_destroy(vehicle)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
