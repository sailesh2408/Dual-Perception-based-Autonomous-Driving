"""Shared configuration constants for the VLM vocabulary-planner pipeline.

Every module (collector, vocab builder, planner, adapter, controller, scorer)
imports from here so the trajectory horizon, camera model and file paths stay
consistent across the whole stack.
"""
import os
import math

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")          # collected shards
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")     # run artifacts / debug frames
VOCAB_PATH = os.path.join(BASE_DIR, "vocab.npy")   # K x N x 2 prototypes
SCORER_PATH = os.path.join(BASE_DIR, "scorer.pt")  # trained multi-head weights

# --------------------------------------------------------------------------- #
# Trajectory horizon
# --------------------------------------------------------------------------- #
T_HORIZON = 4.0            # seconds of future motion per trajectory
DT = 0.5                   # seconds between waypoints
N_POINTS = int(round(T_HORIZON / DT))  # 8 future waypoints

# --------------------------------------------------------------------------- #
# Vocabulary / candidate selection
# --------------------------------------------------------------------------- #
K = 64                     # number of prototype trajectories in the vocabulary
TOP_N = 5                  # candidates surfaced to the VLM / overlaid on image

# --------------------------------------------------------------------------- #
# Hydra-MDP cost weights
#   cost = -(W_IM*log S_im + W_COL*log S_col + W_DR*log S_dr + W_CF*log S_cf)
# Each S_* lives in (0, 1]; lower assembled cost = better trajectory.
# --------------------------------------------------------------------------- #
W_IMITATION = 1.0
W_COLLISION = 3.0
W_DRIVABLE = 2.0
W_COMFORT = 0.5
SCORE_EPS = 1e-3           # added before log() to avoid log(0)

# Order of heads everywhere (vocab_scorer, safety_heads, label_generator).
HEAD_NAMES = ("imitation", "collision", "drivable", "comfort")

# --------------------------------------------------------------------------- #
# Camera (must match the sensor spawned in main_agent.py)
# --------------------------------------------------------------------------- #
IMG_W = 800
IMG_H = 600
CAM_FOV = 100.0
CAM_X = 1.2                # forward offset from ego origin (meters)
CAM_Y = 0.0
CAM_Z = 1.5                # height above ego origin (meters)


def camera_intrinsics(width=IMG_W, height=IMG_H, fov=CAM_FOV):
    """Return (focal_px, cx, cy) for a CARLA pinhole RGB camera."""
    focal = width / (2.0 * math.tan(math.radians(fov) / 2.0))
    return focal, width / 2.0, height / 2.0


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
FIXED_DELTA = 0.05         # 20 Hz simulation
TICKS_PER_WAYPOINT = int(round(DT / FIXED_DELTA))  # 10 ticks == 0.5 s
VLM_EVERY = 30             # run the VLM every N frames

# --------------------------------------------------------------------------- #
# Scene / perception
# --------------------------------------------------------------------------- #
ACTOR_RADIUS = 50.0        # meters: log/consider actors within this radius
COLLISION_THRESHOLD = 2.5  # meters: closer than this counts as a collision

# --------------------------------------------------------------------------- #
# Control
# --------------------------------------------------------------------------- #
TARGET_SPEED = 8.0         # m/s default cruise speed
MAX_STEER_RAD = 1.0        # rad mapped to full CARLA steer (+/-1.0)
STANLEY_K = 1.0            # crosstrack gain
STANLEY_KS = 1.0           # softening term (avoids div-by-zero at low speed)
FRONT_AXLE_OFFSET = 1.5    # meters from ego origin to front axle
PID_KP = 0.6
PID_KI = 0.05
PID_KD = 0.1

# --------------------------------------------------------------------------- #
# Scoring mode
# --------------------------------------------------------------------------- #
USE_LEARNED_SCORER = False  # False -> analytic (Phase 1); True -> ResNet (Phase 2)
USE_CLIP_BACKBONE = False   # Phase 4: CLIP ViT-L instead of ResNet-34

# Risk threshold above which the VLM forces a hard brake.
RISK_BRAKE_THRESHOLD = 8
