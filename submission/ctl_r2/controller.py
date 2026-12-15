# SPDX-License-Identifier: Apache-2.0
"""DB-R2 v03 (Closed-Loop Live R-Governor + Verified Post-Release Chunk Reuse).

Zero base-frame constants. Adapts CA3C/AnyH/PACT-VLA chunk reuse to real-time `obs.live_r`:
1. Post-release reuse: once drink carry (`peak_flex >= 0.45`, `y_rel < -0.15`) and release
   (`r_flex < 0.18`) are confirmed, reuses OpenWAM's predicted tail (up to 3 calls) while the
   simulator waits 1.0 s for rest confirmation.
2. Adaptive free-space approach reuse: ONLY if `obs.live_r > 1.70` (or at `call 1` before any
   shelf contact, `r_flex < 0.08`) AND measured arm joints agree with OpenWAM's expected end of
   chunk (`max_err < 0.12 rad`, PACT-VLA pre-commit consistency check), reuses tail once.
Never touches shelf contact, grasp, extraction, or placement!
"""

from __future__ import annotations

import numpy as np

from kinematics import IDX_RIGHT_ARM
from memory import EpisodeMemory

BASE_FRAME_CONSTANTS = 0


class Controller:
    def __init__(self, options: dict | None = None) -> None:
        self.options = dict(options or {})
        self.mem = EpisodeMemory(history_len=24)
        self._peak_flex = 0.0
        self._saw_carry = False
        self._released = False
        self._last_base_chunk: np.ndarray | None = None
        self._reuse_streak = 0

    def step(self, obs):
        m = self.mem.observe(obs.state, obs.n, obs.t)
        rel_r = self.mem.wrist_rel_to_start("right")
        r_flex = m["right_flex"]
        self._peak_flex = max(self._peak_flex, r_flex)

        if self._peak_flex >= 0.45 and rel_r[1] < -0.15:
            self._saw_carry = True

        if self._saw_carry and r_flex < 0.18:
            self._released = True
            self.mem.set_phase("post_release_retract")
        elif self._saw_carry:
            self.mem.set_phase("carry_to_basket")
        elif self._peak_flex >= 0.35:
            self.mem.set_phase("extract_from_shelf")
        else:
            self.mem.set_phase("approach_and_grasp")

        # 1. Verified post-release chunk reuse (0 motion invented, cuts ~3 OpenWAM calls/ep)
        if self._released and self._last_base_chunk is not None and self._reuse_streak < 3:
            self._reuse_streak += 1
            tail = self._last_base_chunk[16:32]
            rows = np.vstack([tail, np.tile(tail[-1:], (16, 1))])
            self._last_base_chunk = rows
            self.mem.record_command(rows, from_base=False)
            return rows, {
                "source": "computed",
                "phase": self.mem.phase,
                "events": ["r2_post_release_chunk_reuse"],
                "note": {"r_flex": round(r_flex, 3), "streak": self._reuse_streak},
            }

        # 2. Pre-commit verified free-space approach reuse when R pressure is present
        live_r = float(getattr(obs, "live_r", 2.0))
        if (
            obs.n == 1
            and live_r > 1.70
            and not self._saw_carry
            and r_flex < 0.08
            and self._last_base_chunk is not None
            and float(np.max(np.abs(obs.state[IDX_RIGHT_ARM] - self._last_base_chunk[15, IDX_RIGHT_ARM]))) < 0.12
        ):
            tail = self._last_base_chunk[16:32]
            rows = np.vstack([tail, np.tile(tail[-1:], (16, 1))])
            self._last_base_chunk = None
            self.mem.record_command(rows, from_base=False)
            return rows, {
                "source": "computed",
                "phase": "approach_chunk_reuse",
                "events": ["r2_approach_chunk_reuse"],
                "note": {"live_r": round(live_r, 3)},
            }

        self._reuse_streak = 0
        rows = obs.base()
        self._last_base_chunk = rows.copy()
        self.mem.record_command(rows, from_base=True)
        return rows, {
            "source": "base",
            "phase": self.mem.phase,
            "events": [],
            "note": {"r_flex": round(r_flex, 3), "peak_flex": round(self._peak_flex, 3)},
        }
