# SPDX-License-Identifier: Apache-2.0
"""DB-M5 (Autoresearch-Optimized) — Zero-Harm Bin-Stall Recovery Controller.

Zero base-frame constants. Simplification + latency win from Karpathy autoresearch:
- Try 1 & Try 2 use fast C1 joint interpolation (`< 1 ms`, vs `70 ms` per-step IK loop):
  Try 1 resets the frozen high hand back to this episode's own `call 0` ready pose;
  Try 2 applies a bounded episode-relative lateral shoulder yaw offset (`+0.08 rad`) from
  `call 0` to break persistent deadlocks without expensive 32-step IK loops.
- Centered stall threshold `disp8 < 0.019 m` (good min `0.0266 m` vs fail `0.0090 m`).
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

    def step(self, obs):
        m = self.mem.observe(obs.state, obs.n, obs.t)
        l_flex = m["left_flex"]
        self._max_flex = max(self._max_flex, l_flex)

        if obs.n == 0 and "init_left_arm_delta_rad" in self.options:
            delta = float(self.options["init_left_arm_delta_rad"])
            q_goal = obs.state.copy()
            q_goal[IDX_LEFT_ARM[0]] += delta
            rows = interpolate_joint_chunk(obs.state, q_goal, joint_indices=IDX_LEFT_ARM, max_rad_per_call=0.25)
            self.mem.record_command(rows)
            return rows, {"source": "computed", "phase": "dev_alter_start", "events": ["dev_altered_start"], "note": {"delta": delta}}

        if self._max_flex >= 0.45:
            self.mem.set_phase("released" if l_flex < 0.25 else "carry_and_place")
        else:
            self.mem.set_phase("bin_pickup" if obs.n >= 4 else "approach_bin")

        disp8 = self.mem.wrist_displacement("left", 8)
        if (
            obs.n >= 16
            and self._max_flex < 0.40
            and disp8 < 0.019
            and self.mem.start_state is not None
            and self.mem.can_intervene(max_retries=2, cooldown_calls=7)
        ):
            self.mem.mark_intervention()
            self.mem.set_phase("bin_stall_retry")
            q_goal = obs.state.copy()
            q_goal[IDX_LEFT_ARM] = self.mem.start_state[IDX_LEFT_ARM]
            q_goal[IDX_LEFT_FLEX] = self.mem.start_state[IDX_LEFT_FLEX]
            if self.mem.retry_count == 2:
                q_goal[IDX_LEFT_ARM[0]] += 0.08
            rows = interpolate_joint_chunk(obs.state, q_goal, joint_indices=_ARM_AND_FLEX, max_rad_per_call=0.60)
            self.mem.record_command(rows)
            return rows, {
                "source": "computed",
                "phase": self.mem.phase,
                "events": ["m5_bin_stall_retry"],
                "note": {"retry": self.mem.retry_count, "disp8": round(disp8, 4)},
            }

        rows = obs.base()
        self.mem.record_command(rows)
        return rows, {
            "source": "base",
            "phase": self.mem.phase,
            "events": [],
            "note": {"max_flex": round(self._max_flex, 3), "disp8": round(disp8, 3) if np.isfinite(disp8) else -1.0},
        }
