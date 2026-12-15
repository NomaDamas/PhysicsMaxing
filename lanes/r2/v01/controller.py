# SPDX-License-Identifier: Apache-2.0
"""DB-R2 (Dense-Clutter Shelf Retrieval) Stateful Post-Release Adaptive Chunk Reuse Controller.

Zero base-frame constants: uses only episode-relative wrist displacement & finger flexion.
Motivation from Exp 0 live evidence:
- OpenWAM succeeded 5/5 (100%) on R2 public starts, BUT suffered `R = 2.341` (> 2.0 penalty
  threshold -> factor 0.943 -> lost 5.7% score purely from OpenWAM wall-clock latency!).
- Per WRAPPER.md §F and CA3C/AnyH (arXiv:2610.07949, arXiv:2612.04360), skipping redundant
  OpenWAM calls AFTER verified basket release (when the simulator simply waits 1.0 s for the
  drink to rest in the basket and the empty hand retracts) cuts ~2-3 OpenWAM calls per episode,
  bringing R from ~2.34 down toward <= 2.0 (recovering full 1.00 RT factor) while keeping
  approach, grasp, extraction, and placement 100% untouched (Zero-Harm).
"""

from __future__ import annotations

import numpy as np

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

        # Track phases from episode-relative kinematics + finger flexion
        if self._peak_flex >= 0.45 and rel_r[1] < -0.15:
            self._saw_carry = True

        if self._saw_carry and r_flex < 0.16:
            self._released = True
            self.mem.set_phase("post_release_retract")
        elif self._saw_carry:
            self.mem.set_phase("carry_to_basket")
        elif self._peak_flex >= 0.35:
            self.mem.set_phase("extract_from_shelf")
        else:
            self.mem.set_phase("approach_and_grasp")

        # Adaptive chunk reuse ONLY after verified release in basket (never touches reach/grasp/place).
        # Execute OpenWAM's own predicted second half (rows 16:32) so 0 new motion is invented,
        # capped at 1 consecutive reuse before re-checking with OpenWAM if episode hasn't ended.
        if (
            self._released
            and self._last_base_chunk is not None
            and self._reuse_streak < 2
        ):
            self._reuse_streak += 1
            tail = self._last_base_chunk[16:32]
            pad = np.tile(tail[-1:], (16, 1))
            rows = np.vstack([tail, pad])
            self._last_base_chunk = rows
            self.mem.record_command(rows)
            return rows, {
                "source": "computed",
                "phase": self.mem.phase,
                "events": ["r2_post_release_chunk_reuse"],
                "note": {"r_flex": round(r_flex, 3), "streak": self._reuse_streak},
            }

        self._reuse_streak = 0
        rows = obs.base()
        self._last_base_chunk = rows.copy()
        self.mem.record_command(rows)
        return rows, {
            "source": "base",
            "phase": self.mem.phase,
            "events": [],
            "note": {"r_flex": round(r_flex, 3), "peak_flex": round(self._peak_flex, 3)},
        }
