# SPDX-License-Identifier: Apache-2.0
"""DB-L1 v06 — Temporal-RESETTLE (2610.12185) + Backtrack (2610.32941) + PICES (2610.19656).

Zero base-frame constants, zero finger tampering, G=0 on clean & +-0.08 rad shifted good episodes.
"""

from __future__ import annotations

import numpy as np

from kinematics import IDX_LEFT_ARM, interpolate_joint_chunk
from memory import EpisodeMemory

BASE_FRAME_CONSTANTS = 0


class Controller:
    def __init__(self, options: dict | None = None) -> None:
        self.options = dict(options or {})
        self.mem = EpisodeMemory(history_len=24)
        self._saw_tote = False
        self._post_rel = False
        self._last_chunk: np.ndarray | None = None
        self._r_streak = 0

    def step(self, obs):
        m = self.mem.observe(obs.state, obs.n, obs.t)
        rel_l, l_flex = self.mem.wrist_rel_to_start("left"), m["left_flex"]
        vis_status = "skipped"
        if l_flex < 0.20:
            _, vd = self.mem.observe_visual(obs.images, obs.state, prefer_kind="motion_blob", verify_perturbation=True)
            vis_status = str(vd.get("status", "none"))

        if obs.n == 0 and "init_left_arm_delta_rad" in self.options:
            q_goal = obs.state.copy()
            q_goal[IDX_LEFT_ARM[0]] += float(self.options["init_left_arm_delta_rad"])
            rows = interpolate_joint_chunk(obs.state, q_goal, joint_indices=IDX_LEFT_ARM, max_rad_per_call=0.25)
            self.mem.record_command(rows, from_base=False)
            return rows, {"source": "computed", "phase": "dev_alter_start", "events": ["dev_altered_start"], "note": {}}

        if l_flex > 0.45 and rel_l[1] < -0.25:
            self._saw_tote, self._post_rel = True, False
            self.mem.set_phase("carry_to_tote")
        elif self._saw_tote and l_flex < 0.10:
            self._saw_tote, self._post_rel = False, True
            self.mem.completed_cycles += 1
            self.mem.set_phase("post_release_return")
        elif l_flex > 0.40:
            self.mem.set_phase("grasp_or_lift")
        elif rel_l[1] > 0.25:
            self._post_rel = False
            self.mem.set_phase("reach_conveyor")
        elif self.mem.phase == "init":
            self.mem.set_phase("ready")

        disp4 = self.mem.wrist_displacement("left", 4)
        # 1. Backtrack post-release high-hover stall recovery (arm-only, zero finger touch)
        if (
            self._post_rel and l_flex < 0.10 and rel_l[2] > 0.06 and rel_l[1] > 0.05
            and disp4 < 0.065 and self.mem.start_state is not None
            and self.mem.can_intervene(max_retries=2, cooldown_calls=5)
        ):
            self.mem.mark_intervention()
            self._post_rel, self._last_chunk = False, None
            self.mem.set_phase("backtrack_ready_return")
            rows = interpolate_joint_chunk(obs.state, self.mem.start_state, joint_indices=IDX_LEFT_ARM, max_rad_per_call=0.55)
            self.mem.record_command(rows, from_base=False)
            return rows, {"source": "computed", "phase": self.mem.phase, "events": ["l1_backtrack_hover_return"], "note": {"disp4": round(disp4, 3)}}

        # 2. PICES + Live-R emergency governor (inactive during normal R <= 2.0)
        live_r = float(getattr(obs, "live_r", 0.0))
        if live_r > 2.15 and obs.t >= 8.0 and l_flex < 0.12 and self._r_streak < 1:
            reused = self.mem.try_pices_tail_reuse(obs.state, self._last_chunk, "left", max_arm_err=0.08, max_disagreement=0.14)
            if reused is not None:
                self._r_streak, self._last_chunk = 1, None
                return reused, {"source": "computed", "phase": "emergency_r_governor", "events": ["l1_emergency_r_reuse"], "note": {"live_r": round(live_r, 3)}}

        self._r_streak = 0
        rows = obs.base()
        dis = self.mem.update_chunk_disagreement(self._last_chunk, rows, "left")

        # 3. Temporal-RESETTLE persistent disagreement recovery (arm-only Backtrack)
        if obs.n >= 16 and l_flex < 0.15 and self.mem.is_persistent_disagreement("left", 0.35, 2) and self.mem.can_intervene(max_retries=2, cooldown_calls=6):
            bt = self.mem.backtrack_target(3)
            if bt is not None:
                self.mem.mark_intervention()
                self._last_chunk = None
                self.mem.set_phase("resettle_backtrack")
                out = interpolate_joint_chunk(obs.state, bt, joint_indices=IDX_LEFT_ARM, max_rad_per_call=0.50)
                self.mem.record_command(out, from_base=False)
                return out, {"source": "computed", "phase": self.mem.phase, "events": ["l1_resettle_backtrack"], "note": {"dis": round(float(dis or 0.0), 3)}}

        self._last_chunk = rows.copy()
        self.mem.record_command(rows, from_base=True)
        return rows, {"source": "base", "phase": self.mem.phase, "events": [], "note": {"cycle": self.mem.completed_cycles, "vis": vis_status}}
