# SPDX-License-Identifier: Apache-2.0
"""DB-M5 v05 — Temporal-RESETTLE (2610.12185) + Backtrack (2610.32941) + PICES (2610.19656).

Zero base-frame constants, G=0 on clean & +-0.08 rad shifted good episodes.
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
        self._last_chunk: np.ndarray | None = None
        self._r_streak = 0

    def step(self, obs):
        m = self.mem.observe(obs.state, obs.n, obs.t)
        l_flex = m["left_flex"]
        self._max_flex = max(self._max_flex, l_flex)

        if obs.n == 0 and "init_left_arm_delta_rad" in self.options:
            q_goal = obs.state.copy()
            q_goal[IDX_LEFT_ARM[0]] += float(self.options["init_left_arm_delta_rad"])
            rows = interpolate_joint_chunk(obs.state, q_goal, joint_indices=IDX_LEFT_ARM, max_rad_per_call=0.25)
            self.mem.record_command(rows, from_base=False)
            return rows, {"source": "computed", "phase": "dev_alter_start", "events": ["dev_altered_start"], "note": {}}

        if self._max_flex >= 0.45:
            self.mem.set_phase("released" if l_flex < 0.25 else "carry_and_place")
        else:
            self.mem.set_phase("bin_pickup" if obs.n >= 4 else "approach_bin")

        disp8 = self.mem.wrist_displacement("left", 8)
        # 1. Backtrack bin-stall recovery (centered threshold disp8 < 0.019 m, G=0)
        if obs.n >= 18 and self._max_flex < 0.40 and disp8 < 0.019 and self.mem.start_state is not None and self.mem.can_intervene(max_retries=2, cooldown_calls=7):
            self.mem.mark_intervention()
            self._last_chunk = None
            self.mem.set_phase("backtrack_stall_retry")
            bt = self.mem.backtrack_target(10)
            anchor = self.mem.start_state if (self.mem.retry_count == 1 or bt is None) else bt
            q_goal = obs.state.copy()
            q_goal[IDX_LEFT_ARM] = anchor[IDX_LEFT_ARM]
            q_goal[IDX_LEFT_FLEX] = self.mem.start_state[IDX_LEFT_FLEX]
            if self.mem.retry_count == 2:
                q_goal[IDX_LEFT_ARM[0]] += 0.08
            rows = interpolate_joint_chunk(obs.state, q_goal, joint_indices=_ARM_AND_FLEX, max_rad_per_call=0.60)
            self.mem.record_command(rows, from_base=False)
            return rows, {"source": "computed", "phase": self.mem.phase, "events": ["m5_backtrack_stall_retry"], "note": {"retry": self.mem.retry_count, "disp8": round(disp8, 4)}}

        # 2. PICES + Live-R emergency governor (inactive at healthy R <= 2.0)
        live_r = float(getattr(obs, "live_r", 0.0))
        if live_r > 2.15 and obs.t >= 8.0 and self._max_flex < 0.40 and self._r_streak < 1:
            reused = self.mem.try_pices_tail_reuse(obs.state, self._last_chunk, "left", max_arm_err=0.08, max_disagreement=0.14)
            if reused is not None:
                self._r_streak, self._last_chunk = 1, None
                return reused, {"source": "computed", "phase": "emergency_r_governor", "events": ["m5_emergency_r_reuse"], "note": {"live_r": round(live_r, 3)}}

        self._r_streak = 0
        rows = obs.base()
        dis = self.mem.update_chunk_disagreement(self._last_chunk, rows, "left")

        # 3. Temporal-RESETTLE persistent disagreement recovery before grasp
        if obs.n >= 14 and self._max_flex < 0.40 and self.mem.is_persistent_disagreement("left", 0.35, 2) and self.mem.can_intervene(max_retries=2, cooldown_calls=7):
            bt = self.mem.backtrack_target(3)
            if bt is not None:
                self.mem.mark_intervention()
                self._last_chunk = None
                self.mem.set_phase("resettle_backtrack")
                out = interpolate_joint_chunk(obs.state, bt, joint_indices=IDX_LEFT_ARM, max_rad_per_call=0.50)
                self.mem.record_command(out, from_base=False)
                return out, {"source": "computed", "phase": self.mem.phase, "events": ["m5_resettle_backtrack"], "note": {"dis": round(float(dis or 0.0), 3)}}

        self._last_chunk = rows.copy()
        self.mem.record_command(rows, from_base=True)
        return rows, {"source": "base", "phase": self.mem.phase, "events": [], "note": {"max_flex": round(self._max_flex, 3), "dis": round(dis, 3) if dis is not None else -1.0}}
