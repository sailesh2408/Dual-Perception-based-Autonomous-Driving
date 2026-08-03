"""Trajectory adapter.

Projects the TOP_N candidate trajectories (ego frame) onto the camera image as
numbered, coloured polylines. This annotated frame is the artifact the VLM
reasons over - it is the whole point of the multi-candidate design: the VLM can
*see* the options and pick / reject one.
"""
import cv2
import numpy as np

from config import camera_intrinsics
from modules.geometry import ego_point_to_image

# BGR colours per candidate rank (1..5). Rank 1 (planner-best) is green.
CANDIDATE_COLORS = [
    (0, 255, 0),     # 1 - green
    (0, 200, 255),   # 2 - amber
    (255, 200, 0),   # 3 - cyan-ish
    (255, 0, 255),   # 4 - magenta
    (200, 200, 200), # 5 - grey
]


class TrajectoryAdapter:
    def __init__(self):
        self.focal, self.cx, self.cy = camera_intrinsics()

    def _project(self, path_ego, height, width):
        pts = []
        for fwd, right in path_ego:
            uv = ego_point_to_image(float(fwd), float(right), self.focal, self.cx, self.cy)
            if uv is None:
                continue
            u, v = uv
            if -width < u < 2 * width and -height < v < 2 * height:
                pts.append((int(round(u)), int(round(v))))
        return pts

    def overlay(self, image_bgr, candidates):
        """Draw candidates onto a copy of ``image_bgr`` and return it."""
        out = image_bgr.copy()
        h, w = out.shape[:2]

        # Draw worst-to-best so the best line ends up on top.
        for cand in sorted(candidates, key=lambda c: -c["index"]):
            color = CANDIDATE_COLORS[(cand["index"] - 1) % len(CANDIDATE_COLORS)]
            pts = self._project(cand["path_ego"], h, w)
            if len(pts) < 2:
                continue
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(out, a, b, color, 3, cv2.LINE_AA)
            for p in pts:
                cv2.circle(out, p, 4, color, -1, cv2.LINE_AA)
            # number label near the far end of the path
            lx, ly = pts[-1]
            cv2.putText(out, str(cand["index"]), (lx + 4, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

        self._draw_legend(out, candidates)
        return out

    @staticmethod
    def _draw_legend(image, candidates):
        h = image.shape[0]
        y0 = h - 20 - 22 * len(candidates)
        cv2.rectangle(image, (image.shape[1] - 250, y0 - 24),
                      (image.shape[1] - 10, h - 10), (40, 40, 40), -1)
        cv2.putText(image, "candidates (cost)", (image.shape[1] - 245, y0 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for i, cand in enumerate(sorted(candidates, key=lambda c: c["index"])):
            color = CANDIDATE_COLORS[(cand["index"] - 1) % len(CANDIDATE_COLORS)]
            y = y0 + 20 * i
            cv2.putText(image, f"{cand['index']}: {cand['cost']:.2f}",
                        (image.shape[1] - 245, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
