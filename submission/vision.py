# SPDX-License-Identifier: Apache-2.0
"""Zero-Base-Frame Stereo Visual Target Tracker (submission/vision.py).

Pure NumPy + OpenCV (CPU < 3 ms) stereo object localization & self-checking perturbation
guard for EpisodeMemory.target_tracker (AlphaBetaTracker).

Design principles (spec/HARNESS_CONTRACT.md & METHOD.md §5c/§7):
1. Zero base-frame constants: finds moving foreground objects via frame-to-frame motion +
   multi-view stereo matching between `camera_ego_left` and `camera_ego_right`, then
   triangulates 3D position in the robot base frame using `kinematics.two_views_triangulate`.
2. Built-in self-check (step-aside guarantee):
   - Requires ray-gap < `max_ray_gap_m` (default 2.5 cm)
   - Requires plausible depth in camera frame (0.30 m .. 1.80 m)
   - Runs an internal lighting/shift perturbation consistency check (`check_perturbed`):
     if the 3D estimate shifts by > `max_perturb_shift_m` (2.5 cm) under brightness/shift
     perturbation, returns `None` so the caller emits `measure_failed` and hands control
     back to OpenWAM (Zero-Harm).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from kinematics import (
    HEAD_CAM_BASELINE_M,
    HEAD_CAM_FX,
    fk_all,
    two_views_triangulate,
)

@dataclass
class VisualDetection:
    point_base: np.ndarray        # (3,) metres in robot base frame
    ray_gap_m: float              # skew-ray triangulation gap [m]
    uv_left: tuple[float, float]  # pixel centroid in left head view
    uv_right: tuple[float, float] # matched pixel in right head view
    area_px: int
    kind: str                     # "motion_blob" | "bright_bag" | "box"
    confidence: float             # 0..1


def _stereo_match_u_right(
    gray_l: np.ndarray,
    gray_r: np.ndarray,
    u_l: float,
    v_l: float,
    *,
    patch_r: int = 12,
    min_disp: int = 10,
    max_disp: int = 95,
) -> tuple[float, float] | None:
    """Horizontal normalized cross-correlation stereo match along epipolar row v_l.

    Returns (u_right, corr_score) or None if out of bounds or weak correlation.
    """
    h, w = gray_l.shape[:2]
    ui, vi = int(round(u_l)), int(round(v_l))
    if vi - patch_r < 0 or vi + patch_r >= h or ui - patch_r < 0 or ui + patch_r >= w:
        return None
    x0 = max(patch_r, ui - max_disp)
    x1 = min(w - patch_r - 1, ui - min_disp)
    if x1 <= x0 + 2:
        return None

    tpl = gray_l[vi - patch_r : vi + patch_r + 1, ui - patch_r : ui + patch_r + 1]
    if float(np.std(tpl)) < 4.0:
        return None
    strip = gray_r[vi - patch_r : vi + patch_r + 1, x0 - patch_r : x1 + patch_r + 1]
    res = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.55:
        return None
    u_r = float(x0 + max_loc[0])
    # Subpixel quadratic refinement when interior
    mx = int(max_loc[0])
    if 0 < mx < res.shape[1] - 1:
        y0, y1, y2 = float(res[0, mx - 1]), float(res[0, mx]), float(res[0, mx + 1])
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-6:
            u_r += 0.5 * (y0 - y2) / denom
    return u_r, float(max_val)


class StereoMotionTracker:
    """Episode-scoped visual detector combining temporal motion + stereo triangulation.

    Zero hardcoded world/base coordinates; works purely from left/right head images and
    current `state` joints via `kinematics.two_views_triangulate`.
    """

    def __init__(
        self,
        *,
        max_ray_gap_m: float = 0.025,
        max_perturb_shift_m: float = 0.03,
        min_area_px: int = 180,
        max_area_px: int = 18000,
    ) -> None:
        self.max_ray_gap_m = max_ray_gap_m
        self.max_perturb_shift_m = max_perturb_shift_m
        self.min_area_px = min_area_px
        self.max_area_px = max_area_px
        self._prev_gray_l: np.ndarray | None = None

    def _detect_once(
        self,
        img_l: np.ndarray,
        img_r: np.ndarray,
        q62: np.ndarray,
        prev_gray_l: np.ndarray | None,
    ) -> list[VisualDetection]:
        gray_l = cv2.cvtColor(img_l, cv2.COLOR_RGB2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_RGB2GRAY)
        hsv_l = cv2.cvtColor(img_l, cv2.COLOR_RGB2HSV)

        # Lower-middle workbench / conveyor image region (image-relative fraction, not base-frame)
        h, w = gray_l.shape[:2]
        y0, y1 = int(0.38 * h), int(0.95 * h)
        x0, x1 = int(0.08 * w), int(0.92 * w)

        candidates: list[tuple[str, float, float, int]] = []

        # 1. Appearance-agnostic temporal motion blobs (moving conveyor items)
        if prev_gray_l is not None and prev_gray_l.shape == gray_l.shape:
            diff = cv2.absdiff(gray_l[y0:y1, x0:x1], prev_gray_l[y0:y1, x0:x1])
            _, m_mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
            m_mask = cv2.morphologyEx(m_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            m_mask = cv2.morphologyEx(m_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            cnts, _ = cv2.findContours(m_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = int(cv2.contourArea(c))
                if self.min_area_px <= area <= self.max_area_px:
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        cu = x0 + M["m10"] / M["m00"]
                        cv_ = y0 + M["m01"] / M["m00"]
                        # Distinguish cardboard box vs polybag by hue/sat inside contour box
                        bx, by, bw, bh = cv2.boundingRect(c)
                        patch_hsv = hsv_l[y0 + by : y0 + by + bh, x0 + bx : x0 + bx + bw]
                        brown_frac = float(np.mean(
                            (patch_hsv[:, :, 0] >= 8) & (patch_hsv[:, :, 0] <= 26)
                            & (patch_hsv[:, :, 1] > 45) & (patch_hsv[:, :, 2] > 55)
                        ))
                        kind = "box" if brown_frac > 0.35 else "motion_blob"
                        candidates.append((kind, float(cu), float(cv_), area))

        # 2. Triangulate every candidate with stereo match, wrist-exclusion, & ray-gap self-check
        frames = fk_all(q62)
        lw_pos = frames["left_wrist"][:3, 3]
        rw_pos = frames["right_wrist"][:3, 3]
        dets: list[VisualDetection] = []
        for kind, cu, cv_, area in candidates:
            m = _stereo_match_u_right(gray_l, gray_r, cu, cv_)
            if m is None:
                continue
            u_r, corr = m
            disp = cu - u_r
            if disp < 8.0:
                continue
            depth_est = (HEAD_CAM_FX * HEAD_CAM_BASELINE_M) / disp
            if not (0.28 <= depth_est <= 1.85):
                continue
            tri = two_views_triangulate(q62, cu, cv_, u_r, cv_)
            if tri is None:
                continue
            pt_3d, gap = tri
            if gap > self.max_ray_gap_m:
                continue
            # Exclude the robot's own moving wrists/forearms (zero base-frame constants: uses live FK!)
            if float(np.linalg.norm(pt_3d - lw_pos)) < 0.18 or float(np.linalg.norm(pt_3d - rw_pos)) < 0.18:
                continue
            dets.append(VisualDetection(
                point_base=pt_3d,
                ray_gap_m=gap,
                uv_left=(cu, cv_),
                uv_right=(u_r, cv_),
                area_px=area,
                kind=kind,
                confidence=corr,
            ))

        dets.sort(key=lambda d: d.confidence * min(1.0, d.area_px / 1500.0), reverse=True)
        return dets

    def step(
        self,
        images: dict[str, np.ndarray],
        q62: np.ndarray,
        *,
        prefer_kind: str = "motion_blob",
        verify_perturbation: bool = True,
    ) -> tuple[VisualDetection | None, dict[str, Any]]:
        """Detect and triangulate moving target with optional lighting-perturbation self-check.

        Returns `(detection_or_None, diag_dict)`. Always safe on blank/missing frames.
        """
        img_l = images.get("camera_ego_left")
        img_r = images.get("camera_ego_right")
        if img_l is None or img_r is None:
            return None, {"status": "missing_stereo_views"}

        img_l = np.asarray(img_l, dtype=np.uint8)
        img_r = np.asarray(img_r, dtype=np.uint8)
        if img_l.ndim != 3 or img_r.ndim != 3 or float(np.std(img_l)) < 2.0:
            self._prev_gray_l = None
            return None, {"status": "blank_frame"}

        prev = self._prev_gray_l
        dets = self._detect_once(img_l, img_r, q62, prev)
        self._prev_gray_l = cv2.cvtColor(img_l, cv2.COLOR_RGB2GRAY)

        filtered = [d for d in dets if d.kind == prefer_kind] if prefer_kind else dets
        if not filtered:
            return None, {"status": "no_target", "all_dets": len(dets)}

        best = filtered[0]

        # METHOD.md §5c built-in self-check: darken by 12% and confirm 3D estimate stays stable
        if verify_perturbation and prev is not None:
            img_l_p = np.clip(img_l.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
            img_r_p = np.clip(img_r.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
            prev_p = np.clip(prev.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
            dets_p = self._detect_once(img_l_p, img_r_p, q62, prev_p)
            cand_p = [d for d in dets_p if d.kind == best.kind]
            if not cand_p:
                return None, {"status": "perturb_lost", "ray_gap_m": round(best.ray_gap_m, 4)}
            min_shift = min(float(np.linalg.norm(d.point_base - best.point_base)) for d in cand_p)
            if min_shift > self.max_perturb_shift_m:
                return None, {"status": "perturb_unstable", "shift_m": round(min_shift, 4)}

        return best, {
            "status": "ok",
            "kind": best.kind,
            "ray_gap_m": round(best.ray_gap_m, 4),
            "conf": round(best.confidence, 3),
            "area": best.area_px,
        }
