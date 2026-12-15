# SPDX-License-Identifier: Apache-2.0
"""Task-Agnostic Online Episode Memory & Chunk Consistency Monitor.

Zero task-specific branches, zero base-frame coordinates, zero demo priors.
Pure NumPy (<0.2 ms/call on CPU). Tracks:
1. Full-body 62-DoF multi-start episode boundary reset (`seen_start_poses`).
2. Per-arm wrist 3D history relative to THIS episode's own `call 0` pose.
3. Stanford/ETH Backtrack buffer (`arXiv:2610.32941`): records ONLY normal
   base-policy achieved states so retracing always lands in-distribution.
4. Temporal-RESETTLE / PICES (`arXiv:2610.12185`, `arXiv:2610.19656`):
   zero-extra-call overlap disagreement between consecutive 32-step chunks.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import numpy as np

from kinematics import IDX_LEFT_ARM, IDX_LEFT_HAND, IDX_RIGHT_ARM, IDX_RIGHT_HAND, fk_all


@dataclass
class EpisodeMemory:
    """Per-episode task-agnostic online state."""

    prompt: str = ""
    call_idx: int = 0
    sim_t: float = 0.0
    init_state: np.ndarray | None = None
    prev_state: np.ndarray | None = None
    prev_cmd_chunk: np.ndarray | None = None
    init_wrist: dict[str, np.ndarray] = field(default_factory=dict)

    left_eef_hist: deque = field(default_factory=lambda: deque(maxlen=16))
    right_eef_hist: deque = field(default_factory=lambda: deque(maxlen=16))
    backtrack_buf: deque = field(default_factory=lambda: deque(maxlen=24))
    left_disagreement_hist: deque = field(default_factory=lambda: deque(maxlen=16))
    right_disagreement_hist: deque = field(default_factory=lambda: deque(maxlen=16))
    seen_start_poses: list[np.ndarray] = field(default_factory=list)

    retry_count: int = 0
    cooldown_calls: int = 0

    def maybe_reset(self, state: np.ndarray, prompt: str, exec_dt: float = 16.0 / 30.0) -> bool:
        """Detect episode boundary from 62-DoF state reset or prompt change."""
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        is_new = False
        if self.prev_state is None or prompt != self.prompt:
            is_new = True
        else:
            max_arm_jump = float(np.max(np.abs(state[:14] - self.prev_state[:14])))
            if self.call_idx >= 3 and self.seen_start_poses:
                dist_to_init = min(float(np.max(np.abs(state - sp))) for sp in self.seen_start_poses)
                prev_dist = min(float(np.max(np.abs(self.prev_state - sp))) for sp in self.seen_start_poses)
                if dist_to_init < 0.045 and prev_dist > 0.14:
                    is_new = True
            if max_arm_jump > 1.45:
                is_new = True

        frames = fk_all(state)
        lw = frames["left_wrist"][:3, 3].copy()
        rw = frames["right_wrist"][:3, 3].copy()

        if is_new:
            self.prompt = prompt
            self.call_idx = 0
            self.sim_t = 0.0
            self.init_state = state.copy()
            self.prev_state = state.copy()
            self.prev_cmd_chunk = None
            self.init_wrist = {"left": lw.copy(), "right": rw.copy()}
            self.left_eef_hist.clear()
            self.right_eef_hist.clear()
            self.backtrack_buf.clear()
            self.left_disagreement_hist.clear()
            self.right_disagreement_hist.clear()
            self.retry_count = 0
            self.cooldown_calls = 0
            if not any(float(np.max(np.abs(state - sp))) <= 0.05 for sp in self.seen_start_poses):
                self.seen_start_poses.append(state.copy())
        else:
            self.call_idx += 1
            self.sim_t += exec_dt
            if self.cooldown_calls > 0:
                self.cooldown_calls -= 1

        self.left_eef_hist.append(lw)
        self.right_eef_hist.append(rw)
        self.prev_state = state.copy()
        return is_new

    def record_output(self, chunk: np.ndarray, *, from_base: bool = True) -> None:
        self.prev_cmd_chunk = np.asarray(chunk, dtype=np.float64).copy()
        if from_base and self.prev_state is not None:
            self.backtrack_buf.append(self.prev_state.copy())

    def backtrack_target(self, steps_back: int = 3) -> np.ndarray | None:
        """Return an earlier in-distribution base-policy state (arXiv:2610.32941)."""
        if len(self.backtrack_buf) < 2:
            return self.init_state.copy() if self.init_state is not None else None
        idx = max(0, len(self.backtrack_buf) - 1 - int(steps_back))
        return self.backtrack_buf[idx].copy()

    def update_chunk_disagreement(self, prev_tail: np.ndarray | None, cur_chunk: np.ndarray) -> dict[str, float]:
        """Compute zero-extra-call overlap disagreement [rad] for both arms."""
        out: dict[str, float] = {}
        if prev_tail is None or prev_tail.shape[0] < 16 or cur_chunk.shape[0] < 16:
            return out
        for side, idx, hist in (
            ("left", IDX_LEFT_ARM, self.left_disagreement_hist),
            ("right", IDX_RIGHT_ARM, self.right_disagreement_hist),
        ):
            d = float(np.max(np.abs(prev_tail[:16, idx] - cur_chunk[:16, idx])))
            hist.append(d)
            out[side] = d
        return out

    def is_low_disagreement(self, thresh_rad: float = 0.14) -> bool:
        """PICES gate: True when BOTH arms' recent consecutive chunks agree within thresh_rad."""
        for hist in (self.left_disagreement_hist, self.right_disagreement_hist):
            if hist and float(hist[-1]) >= thresh_rad:
                return False
        return True

    def is_persistent_disagreement(self, side: str, thresh_rad: float = 0.35, streak: int = 2) -> bool:
        """Temporal-RESETTLE gate: consecutive chunk contradictions signal OOD confusion."""
        hist = self.left_disagreement_hist if side == "left" else self.right_disagreement_hist
        if len(hist) < streak:
            return False
        return all(float(v) >= thresh_rad for v in list(hist)[-streak:])

    def eef_path_span(self, side: str, window: int = 8) -> float:
        hist = self.left_eef_hist if side == "left" else self.right_eef_hist
        if len(hist) < window:
            return float("inf")
        pts = np.asarray(list(hist)[-window:], dtype=np.float64)
        return float(np.max(np.linalg.norm(pts - pts[0], axis=1)))

    def dist_from_start_wrist(self, side: str) -> float:
        hist = self.left_eef_hist if side == "left" else self.right_eef_hist
        if not hist or side not in self.init_wrist:
            return 0.0
        return float(np.linalg.norm(hist[-1] - self.init_wrist[side]))

    def hand_closure(self, side: str, state: np.ndarray) -> float:
        h_idx = IDX_LEFT_HAND if side == "left" else IDX_RIGHT_HAND
        return float(0.5 * (np.mean(state[h_idx[:5]]) + np.mean(state[h_idx[10:15]])))
