# SPDX-License-Identifier: Apache-2.0
"""Online Episode Memory & Closed-Loop Proprioceptive/Kinematic Monitor.

Turns stateless OpenWAM calls into a stateful closed-loop runtime without violating
scoring rules (reset cleanly on every new episode by wrapper.py, zero disk writes,
zero base-frame constants, <0.5 ms per call on CPU).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from kinematics import (
    IDX_LEFT_ARM,
    IDX_RIGHT_ARM,
    finger_flex_mean,
    finger_tracking_lag,
    fk_arm,
)
from vision import StereoMotionTracker, VisualDetection

@dataclass
class AlphaBetaTracker:
    """Lightweight 3D constant-velocity tracker for moving conveyor targets (L1 / M5)."""

    alpha: float = 0.55
    beta: float = 0.25
    pos: np.ndarray | None = None
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    last_t: float | None = None
    updates: int = 0

    def update(self, meas_pos: np.ndarray, t: float, max_jump_m: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
        z = np.asarray(meas_pos, dtype=np.float64)
        if self.pos is None or self.last_t is None or t <= self.last_t:
            self.pos = z.copy()
            self.vel = np.zeros(3, dtype=np.float64)
            self.last_t = float(t)
            self.updates = 1
            return self.pos.copy(), self.vel.copy()

        dt = float(t - self.last_t)
        pred = self.pos + self.vel * dt
        resid = z - pred
        if float(np.linalg.norm(z - self.pos)) > max_jump_m:
            self.pos = z.copy()
            self.vel = np.zeros(3, dtype=np.float64)
            self.last_t = float(t)
            self.updates = 1
            return self.pos.copy(), self.vel.copy()
        self.pos = pred + self.alpha * resid
        self.vel = self.vel + (self.beta / max(dt, 1e-3)) * resid
        self.last_t = float(t)
        self.updates += 1
        return self.pos.copy(), self.vel.copy()

    def predict(self, lead_s: float) -> np.ndarray | None:
        if self.pos is None:
            return None
        return self.pos + self.vel * float(lead_s)


class EpisodeMemory:
    """Per-episode runtime memory updated on every `Controller.step(obs)` call.

    All geometric quantities are measured relative to this episode's own `call 0` pose
    (`start_state`, `start_wrist_pos`) so zero base-frame constants are ever needed.
    """

    def __init__(self, history_len: int = 24) -> None:
        self.history_len = history_len
        self.start_state: np.ndarray | None = None
        self.start_wrist: dict[str, np.ndarray] = {}

        # Ring buffers of recent calls (most recent at index -1)
        self.call_n: int = -1
        self.t: float = 0.0
        self.state_hist: deque[np.ndarray] = deque(maxlen=history_len)
        # Backtrack buffer (Stanford/ETH arXiv:2610.32941): records ONLY normal base-policy
        # achieved states (never recovery steps) so retracing always lands in-distribution.
        self.backtrack_buf: deque[np.ndarray] = deque(maxlen=history_len)
        self.cmd_hist: deque[np.ndarray] = deque(maxlen=history_len)
        self.wrist_hist: dict[str, deque[np.ndarray]] = {
            "left": deque(maxlen=history_len),
            "right": deque(maxlen=history_len),
        }
        self.wrist_rot_hist: dict[str, deque[np.ndarray]] = {
            "left": deque(maxlen=history_len),
            "right": deque(maxlen=history_len),
        }
        self.flex_meas_hist: dict[str, deque[float]] = {
            "left": deque(maxlen=history_len),
            "right": deque(maxlen=history_len),
        }
        self.flex_cmd_hist: dict[str, deque[float]] = {
            "left": deque(maxlen=history_len),
            "right": deque(maxlen=history_len),
        }
        self.finger_lag_hist: dict[str, deque[float]] = {
            "left": deque(maxlen=history_len),
            "right": deque(maxlen=history_len),
        }
        # Temporal-RESETTLE / PICES (arXiv:2610.12185, 2610.19656): tracks overlap disagreement
        # max|prev_chunk[16:32, arm] - cur_chunk[0:16, arm]| across consecutive OpenWAM calls
        # with ZERO extra model calls.
        self.disagreement_hist: dict[str, deque[float]] = {
            "left": deque(maxlen=history_len),
            "right": deque(maxlen=history_len),
        }

        # Task-level stateful counters
        self.phase: str = "init"
        self.phase_enter_n: int = 0
        self.completed_cycles: int = 0
        self.retry_count: int = 0
        self.last_intervention_n: int = -999
        self.target_tracker = AlphaBetaTracker()
        self.vision_tracker = StereoMotionTracker()
        self.last_detection: VisualDetection | None = None
        self.visual_obs_count: int = 0
        self.visual_fail_count: int = 0
        self.flags: dict[str, Any] = {}

    def observe(self, state: np.ndarray, n: int, t: float) -> dict[str, Any]:
        """Ingest current measured 62-DoF state and update kinematic & proprioceptive feedback."""
        q = np.asarray(state, dtype=np.float64).reshape(-1)
        self.call_n = int(n)
        self.t = float(t)

        if self.start_state is None:
            self.start_state = q.copy()

        self.state_hist.append(q.copy())

        metrics: dict[str, Any] = {"n": self.call_n, "t": round(self.t, 3)}
        for side in ("left", "right"):
            T_w, _ = fk_arm(q, side)
            p_w = T_w[:3, 3].copy()
            R_w = T_w[:3, :3].copy()
            if side not in self.start_wrist:
                self.start_wrist[side] = p_w.copy()
            self.wrist_hist[side].append(p_w)
            self.wrist_rot_hist[side].append(R_w)

            flex_m = finger_flex_mean(q, side)
            self.flex_meas_hist[side].append(flex_m)

            # Proprioceptive contact evidence against the last executed command (row 15 = end of 16-step chunk)
            if self.cmd_hist:
                prev_cmd = self.cmd_hist[-1]
                lag = finger_tracking_lag(prev_cmd, q, side)
                flex_c = finger_flex_mean(prev_cmd, side)
            else:
                lag = 0.0
                flex_c = flex_m
            self.flex_cmd_hist[side].append(flex_c)
            self.finger_lag_hist[side].append(lag)

            # Relative wrist displacement vs start of THIS episode (zero base-frame constants)
            rel_p = p_w - self.start_wrist[side]
            metrics[f"{side}_rel_xyz"] = [round(float(v), 3) for v in rel_p]
            metrics[f"{side}_flex"] = round(flex_m, 3)
            metrics[f"{side}_lag"] = round(lag, 3)

        return metrics


    def observe_visual(
        self,
        images: dict[str, np.ndarray],
        state: np.ndarray,
        *,
        prefer_kind: str = "motion_blob",
        verify_perturbation: bool = True,
    ) -> tuple[VisualDetection | None, dict[str, Any]]:
        """Run stereo motion detection and feed verified 3D target into AlphaBetaTracker."""
        det, diag = self.vision_tracker.step(
            images,
            state,
            prefer_kind=prefer_kind,
            verify_perturbation=verify_perturbation,
        )
        if det is not None:
            self.last_detection = det
            self.visual_obs_count += 1
            pos, vel = self.target_tracker.update(det.point_base, self.t)
            diag["tracked_pos"] = [round(float(v), 3) for v in pos]
            diag["tracked_vel"] = [round(float(v), 3) for v in vel]
        else:
            self.visual_fail_count += 1
        return det, diag

    def predicted_target(self, lead_s: float = 0.533) -> np.ndarray | None:
        """Predict moving target 3D position `lead_s` seconds ahead in robot base frame."""
        if self.target_tracker.updates < 2:
            return None
        return self.target_tracker.predict(lead_s)
    def record_command(self, rows: np.ndarray, *, from_base: bool = True) -> None:
        """Store executed target and append current state to Backtrack buffer if normal base step."""
        arr = np.asarray(rows, dtype=np.float64)
        idx = min(15, arr.shape[0] - 1)
        self.cmd_hist.append(arr[idx].copy())
        if from_base and self.state_hist:
            self.backtrack_buf.append(self.state_hist[-1].copy())

    def backtrack_target(self, steps_back: int = 3) -> np.ndarray | None:
        """Return an earlier in-distribution state from the Backtrack buffer (arXiv:2610.32941)."""
        if len(self.backtrack_buf) < 2:
            return self.start_state.copy() if self.start_state is not None else None
        idx = max(0, len(self.backtrack_buf) - 1 - int(steps_back))
        return self.backtrack_buf[idx].copy()

    def update_chunk_disagreement(
        self,
        prev_chunk: np.ndarray | None,
        cur_chunk: np.ndarray,
        side: str,
    ) -> float | None:
        """Compute Temporal-RESETTLE / PICES overlap disagreement [rad] between consecutive chunks."""
        if prev_chunk is None or prev_chunk.shape[0] < 32 or cur_chunk.shape[0] < 16:
            return None
        idx = IDX_LEFT_ARM if side == "left" else IDX_RIGHT_ARM
        d = float(np.max(np.abs(prev_chunk[16:32, idx] - cur_chunk[0:16, idx])))
        self.disagreement_hist[side].append(d)
        return d

    def last_disagreement(self, side: str) -> float | None:
        h = self.disagreement_hist[side]
        return float(h[-1]) if h else None

    def is_low_disagreement(self, side: str, thresh_rad: float = 0.12) -> bool:
        """PICES confidence gate: True when consecutive chunks agree closely (safe for longer horizon)."""
        d = self.last_disagreement(side)
        return d is not None and d < thresh_rad

    def is_persistent_disagreement(self, side: str, thresh_rad: float = 0.32, streak: int = 2) -> bool:
        """RESETTLE failure gate: True when overlap disagreement exceeds `thresh_rad` for `streak` calls."""
        h = self.disagreement_hist[side]
        if len(h) < streak:
            return False
        return all(v >= thresh_rad for v in list(h)[-streak:])

    def try_pices_tail_reuse(
        self,
        state: np.ndarray,
        last_chunk: np.ndarray | None,
        side: str,
        *,
        max_arm_err: float = 0.08,
        max_disagreement: float | None = 0.14,
    ) -> np.ndarray | None:
        """PICES + PACT-VLA verified tail reuse: returns (32,62) chunk if tracking & overlap agree."""
        if last_chunk is None or last_chunk.shape[0] < 32:
            return None
        idx = IDX_LEFT_ARM if side == "left" else IDX_RIGHT_ARM
        if float(np.max(np.abs(state[idx] - last_chunk[15, idx]))) >= max_arm_err:
            return None
        if max_disagreement is not None and not self.is_low_disagreement(side, max_disagreement):
            return None
        tail = last_chunk[16:32]
        rows = np.vstack([tail, np.tile(tail[-1:], (16, 1))])
        self.record_command(rows, from_base=False)
        return rows

    def set_phase(self, new_phase: str) -> None:
        if new_phase != self.phase:
            self.phase = new_phase
            self.phase_enter_n = self.call_n

    def phase_age(self) -> int:
        return max(0, self.call_n - self.phase_enter_n)

    def wrist_displacement(self, side: str, window: int = 5) -> float:
        """Max 3D displacement of `side` wrist over the last `window` calls [m]."""
        hist = self.wrist_hist[side]
        if len(hist) < window:
            return float("inf")
        pts = np.asarray(list(hist)[-window:], dtype=np.float64)
        p0 = pts[0]
        return float(np.max(np.linalg.norm(pts - p0, axis=1)))

    def wrist_path_length(self, side: str, window: int = 5) -> float:
        """Total 3D path length of `side` wrist over the last `window` calls [m]."""
        hist = self.wrist_hist[side]
        if len(hist) < window:
            return float("inf")
        pts = np.asarray(list(hist)[-window:], dtype=np.float64)
        return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

    def arm_joint_motion(self, side: str, window: int = 5) -> float:
        """Max joint excursion on `side` arm over the last `window` calls [rad]."""
        if len(self.state_hist) < window:
            return float("inf")
        idx = IDX_LEFT_ARM if side == "left" else IDX_RIGHT_ARM
        qs = np.asarray([s[idx] for s in list(self.state_hist)[-window:]], dtype=np.float64)
        return float(np.max(np.abs(qs - qs[0])))

    def is_stalled(self, side: str, window: int = 6, max_disp_m: float = 0.015) -> bool:
        """True if `side` wrist moved less than `max_disp_m` over the last `window` calls."""
        return self.wrist_displacement(side, window) < max_disp_m

    def wrist_rel_to_start(self, side: str) -> np.ndarray:
        """Current wrist position minus call-0 wrist position [m] (episode-relative)."""
        if not self.wrist_hist[side] or side not in self.start_wrist:
            return np.zeros(3, dtype=np.float64)
        return self.wrist_hist[side][-1] - self.start_wrist[side]

    def recent_lag_mean(self, side: str, window: int = 3) -> float:
        hist = self.finger_lag_hist[side]
        if not hist:
            return 0.0
        vals = list(hist)[-window:]
        return float(np.mean(vals))

    def recent_flex_mean(self, side: str, window: int = 3) -> float:
        hist = self.flex_meas_hist[side]
        if not hist:
            return 0.0
        vals = list(hist)[-window:]
        return float(np.mean(vals))

    def can_intervene(self, *, max_retries: int = 2, cooldown_calls: int = 6) -> bool:
        if self.retry_count >= max_retries:
            return False
        if (self.call_n - self.last_intervention_n) < cooldown_calls:
            return False
        return True

    def mark_intervention(self) -> None:
        self.retry_count += 1
        self.last_intervention_n = self.call_n
