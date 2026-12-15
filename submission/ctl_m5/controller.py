# SPDX-License-Identifier: Apache-2.0
"""DB-M5 v04 (Backtrack arXiv:2610.32941 + Zero-Harm Bin-Stall Recovery).

Zero base-frame constants. Combines Stanford/ETH Backtrack (arXiv:2610.32941) with strict
`G = 0` stall gating (centered `disp8 < 0.019 m`, `obs.n >= 18`, `max_flex < 0.40`):
- Try 1 retraces the stalled left arm to an earlier in-distribution state from
  `EpisodeMemory.backtrack_target()` (or `call 0` ready pose when frozen from episode start),
  excluding recovery calls from the Backtrack buffer (`from_base=False`).
- Try 2 applies a bounded episode-relative lateral shoulder nudge (`+0.08 rad` from `call 0`)
  to escape persistent self-occlusion deadlocks.
- Emergency-only live R-governor (`live_r > 2.15`, `t >= 8.0`, ungrasped) guards against
  server congestion spikes without ever disturbing healthy grasps or placements.
"""

from __future__ import annotations

import numpy as np

from kinematics import IDX_LEFT_ARM, IDX_LEFT_FLEX, interpolate_joint_chunk
from memory import EpisodeMemory

BASE_FRAME_CONSTANTS = 0
_ARM_AND_FLEX = np.concatenate([IDX_LEFT_ARM, IDX_LEFT_FLEX])


class Controller:
    def __init__(self, options: dict | None = None) -> None:
        self.options = dict(options or {})
        self.mem = EpisodeMemory(history_len=24)
        self._max_flex = 0.0
        self._last_base_chunk: np.ndarray | None = None
        self._r_skip_streak = 0

    def step(self, obs):
        m = self.mem.observe(obs.state, obs.n, obs.t)
        l_flex = m["left_flex"]
        self._max_flex = max(self._max_flex, l_flex)

        if obs.n == 0 and "init_left_arm_delta_rad" in self.options:
            delta = float(self.options["init_left_arm_delta_rad"])
            q_goal = obs.state.copy()
            q_goal[IDX_LEFT_ARM[0]] += delta
            rows = interpolate_joint_chunk(obs.state, q_goal, joint_indices=IDX_LEFT_ARM, max_rad_per_call=0.25)
            self.mem.record_command(rows, from_base=False)
            return rows, {"source": "computed", "phase": "dev_alter_start", "events": ["dev_altered_start"], "note": {"delta": delta}}

        if self._max_flex >= 0.45:
            self.mem.set_phase("released" if l_flex < 0.25 else "carry_and_place")
        else:
            self.mem.set_phase("bin_pickup" if obs.n >= 4 else "approach_bin")

        disp8 = self.mem.wrist_displacement("left", 8)
        # Backtrack bin-stall recovery: strict G=0 across all clean & +-0.08 rad shifted good episodes
        if (
            obs.n >= 18
            and self._max_flex < 0.40
            and disp8 < 0.019
            and self.mem.start_state is not None
            and self.mem.can_intervene(max_retries=2, cooldown_calls=7)
        ):
            self.mem.mark_intervention()
            # Retrace to an earlier in-distribution configuration (call-0 if stalled near start, else Backtrack buffer)
            bt = self.mem.backtrack_target(10)
            anchor = self.mem.start_state if (self.mem.retry_count == 1 or bt is None) else bt
            q_goal = obs.state.copy()
            q_goal[IDX_LEFT_ARM] = anchor[IDX_LEFT_ARM]
            q_goal[IDX_LEFT_FLEX] = self.mem.start_state[IDX_LEFT_FLEX]
            if self.mem.retry_count == 2:
                q_goal[IDX_LEFT_ARM[0]] += 0.08
            rows = interpolate_joint_chunk(obs.state, q_goal, joint_indices=_ARM_AND_FLEX, max_rad_per_call=0.60)
            self.mem.record_command(rows, from_base=False)
            return rows, {
                "source": "computed",
                "phase": self.mem.phase,
                "events": ["m5_backtrack_stall_retry"],
                "note": {"retry": self.mem.retry_count, "disp8": round(disp8, 4)},
            }

        # Emergency-only live R-governor (inactive at healthy R<=2.0)
        live_r = float(getattr(obs, "live_r", 0.0))
        if (
            live_r > 2.15
            and obs.t >= 8.0
            and self._max_flex < 0.40
            and self._last_base_chunk is not None
            and self._r_skip_streak < 1
            and float(np.max(np.abs(obs.state[IDX_LEFT_ARM] - self._last_base_chunk[15, IDX_LEFT_ARM]))) < 0.08
        ):
            self._r_skip_streak += 1
            tail = self._last_base_chunk[16:32]
            rows = np.vstack([tail, np.tile(tail[-1:], (16, 1))])
            self._last_base_chunk = None
            self.mem.record_command(rows, from_base=False)
            return rows, {
                "source": "computed",
                "phase": "emergency_r_governor",
                "events": ["m5_emergency_r_reuse"],
                "note": {"live_r": round(live_r, 3)},
            }

        self._r_skip_streak = 0
        rows = obs.base()
        self._last_base_chunk = rows.copy()
        self.mem.record_command(rows, from_base=True)
        return rows, {
            "source": "base",
            "phase": self.mem.phase,
            "events": [],
            "note": {"max_flex": round(self._max_flex, 3), "disp8": round(disp8, 3) if np.isfinite(disp8) else -1.0},
        }
