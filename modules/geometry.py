"""Coordinate-frame helpers shared by the collector, planner, adapter,
controller and label generator.

Frame conventions (CARLA is left-handed):
  * world frame : CARLA's (x, y) with yaw in degrees.
  * ego frame   : x = forward (along heading), y = right, z = up. Origin at the
                  ego vehicle, heading = +x.
  * camera frame: OpenCV style, Z = forward, X = right, Y = down.

Keeping every transform in one place guarantees the vocabulary, the on-image
overlay and the controller all agree on what "+y" means.
"""
import math
import numpy as np

from config import CAM_X, CAM_Z, camera_intrinsics


def world_to_ego(point_xy, ego_xy, ego_yaw_rad):
    """Rotate+translate a world (x, y) point into the ego frame.

    Returns (forward, right).
    """
    dx = point_xy[0] - ego_xy[0]
    dy = point_xy[1] - ego_xy[1]
    cos_y = math.cos(ego_yaw_rad)
    sin_y = math.sin(ego_yaw_rad)
    forward = dx * cos_y + dy * sin_y
    right = -dx * sin_y + dy * cos_y
    return forward, right


def ego_to_world(fwd, right, ego_xy, ego_yaw_rad):
    """Inverse of :func:`world_to_ego`. Returns world (x, y)."""
    cos_y = math.cos(ego_yaw_rad)
    sin_y = math.sin(ego_yaw_rad)
    wx = ego_xy[0] + fwd * cos_y - right * sin_y
    wy = ego_xy[1] + fwd * sin_y + right * cos_y
    return wx, wy


def ego_path_to_world(path_ego, ego_xy, ego_yaw_rad):
    """Vectorized ego-frame (N, 2) path -> world-frame (N, 2) path."""
    path_ego = np.asarray(path_ego, dtype=np.float64)
    cos_y = math.cos(ego_yaw_rad)
    sin_y = math.sin(ego_yaw_rad)
    fwd = path_ego[:, 0]
    right = path_ego[:, 1]
    wx = ego_xy[0] + fwd * cos_y - right * sin_y
    wy = ego_xy[1] + fwd * sin_y + right * cos_y
    return np.stack([wx, wy], axis=1)


def ego_point_to_image(fwd, right, focal=None, cx=None, cy=None):
    """Project a ground-plane ego-frame point (z=0) onto the image plane.

    Returns (u, v) pixel coordinates, or None if the point is behind the camera.
    """
    if focal is None:
        focal, cx, cy = camera_intrinsics()

    # Camera is mounted at (CAM_X forward, 0, CAM_Z up) relative to ego origin.
    cam_forward = fwd - CAM_X
    if cam_forward <= 1e-3:
        return None  # behind / at the camera, cannot project

    cam_right = right                 # OpenCV X (right)
    cam_down = CAM_Z                  # ground (z=0) is CAM_Z below the camera

    u = cx + focal * (cam_right / cam_forward)
    v = cy + focal * (cam_down / cam_forward)
    return u, v


def yaw_deg_to_rad(yaw_deg):
    return math.radians(yaw_deg)
