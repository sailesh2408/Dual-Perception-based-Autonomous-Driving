"""Lateral Stanley + longitudinal PID controller.

Consumes the chosen trajectory (ego frame: x forward, y right) and the current
ego speed, and produces a ``carla.VehicleControl``. Because the path is already
in the ego frame, the vehicle sits at the origin heading along +x, which keeps
the Stanley math simple.
"""
import math

import numpy as np
import carla

from config import (
    TARGET_SPEED, MAX_STEER_RAD, STANLEY_K, STANLEY_KS, FRONT_AXLE_OFFSET,
    PID_KP, PID_KI, PID_KD, FIXED_DELTA, T_HORIZON,
)


class PID:
    def __init__(self, kp, ki, kd, dt):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self._int = 0.0
        self._prev = 0.0

    def reset(self):
        self._int = 0.0
        self._prev = 0.0

    def step(self, error):
        self._int += error * self.dt
        self._int = float(np.clip(self._int, -5.0, 5.0))  # anti-windup
        deriv = (error - self._prev) / self.dt
        self._prev = error
        return self.kp * error + self.ki * self._int + self.kd * deriv


class StanleyPIDController:
    def __init__(self, dt=FIXED_DELTA):
        self.speed_pid = PID(PID_KP, PID_KI, PID_KD, dt)

    def hard_brake(self):
        self.speed_pid.reset()
        return carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0)

    def run(self, path_ego, ego_speed, target_speed=None):
        """Return a VehicleControl following ``path_ego`` (N, 2) in the ego frame."""
        path = np.asarray(path_ego, dtype=np.float64)

        # --- target speed from the prototype reach (lets short paths brake) ---
        if target_speed is None:
            reach = float(path[-1, 0])  # forward distance at horizon
            target_speed = min(max(reach, 0.0) / T_HORIZON, TARGET_SPEED)

        # --- lateral: Stanley ---
        steer = self._stanley(path, ego_speed)

        # --- longitudinal: PID ---
        if target_speed < 0.5:
            return carla.VehicleControl(throttle=0.0, brake=1.0, steer=float(steer))

        accel = self.speed_pid.step(target_speed - ego_speed)
        if accel >= 0.0:
            throttle, brake = float(np.clip(accel, 0.0, 1.0)), 0.0
        else:
            throttle, brake = 0.0, float(np.clip(-accel, 0.0, 1.0))

        return carla.VehicleControl(throttle=throttle, brake=brake, steer=float(steer))

    @staticmethod
    def _stanley(path, ego_speed):
        axle = np.array([FRONT_AXLE_OFFSET, 0.0])
        d = np.linalg.norm(path - axle, axis=1)
        idx = int(np.argmin(d))

        # path heading at the nearest point
        if idx < len(path) - 1:
            seg = path[idx + 1] - path[idx]
        else:
            seg = path[idx] - path[idx - 1]
        path_heading = math.atan2(seg[1], seg[0])  # vehicle heading is 0 in ego frame

        # signed crosstrack error: lateral (y, right-positive) of nearest point
        crosstrack = float(path[idx, 1])

        steer_angle = path_heading + math.atan2(STANLEY_K * crosstrack,
                                                STANLEY_KS + ego_speed)
        return float(np.clip(steer_angle / MAX_STEER_RAD, -1.0, 1.0))
