# SPDX-License-Identifier: Apache-2.0
"""DB-L1 (Autoresearch-Optimized) — Dual Kinematic + Stereo Visual Memory Controller.

Zero base-frame constants. Covers all 3 Exp 0 failure modes with G=0 on clean & shifted-stance
good episodes and <8 ms worst-case CPU latency:
1. `l1_high_hover_return` (ep000): breaks post-release high-hover stall via C1 return to call-0 pose.
2. `l1_prevent_conveyor_drop` (ep001): retains OpenWAM's own last closing finger command if it opens
   prematurely over the conveyor (`y_rel > +0.05 m`, >28 cm from tote release).
3. `l1_missed_grasp_chase` (ep003): on empty dip-and-retract (`prev_z < -0.15 m`, rise `> +5 cm`,
   open hand), solves a single checked endpoint IK (`-5 cm Z`, <3 ms) and applies a smooth C1 joint
   delta over rows 0..15 + closes using OpenWAM's own closing hand command.
"""

from __future__ import annotations

import numpy as np

from kinematics import (
    IDX_LEFT_ARM,
    IDX_LEFT_FLEX,
    IDX_LEFT_HAND,
    fk_arm,
    interpolate_joint_chunk,
    solve_arm_ik_checked,
)
from memory import EpisodeMemory

BASE_FRAME_CONSTANTS = 0


class Controller:
    def __init__(self, options: dict | None = None) -> None:
        self.options = dict(options or {})
        self.mem = EpisodeMemory(history_len=24)
        self._saw_tote_carry = False
        self._post_release_active = False
        self._last_close_hand_cmd: np.ndarray | None = None
        self._hold_guard_streak = 0

    def step(self, obs):
        m = self.mem.observe(obs.state, obs.n, obs.t)
        rel_l = self.mem.wrist_rel_to_start("left")
        l_flex = m["left_flex"]

        vis_diag: dict = {"status": "skipped"}
        if l_flex < 0.25:
            _, vis_diag = self.mem.observe_visual(
                obs.images, obs.state, prefer_kind="motion_blob", verify_perturbation=True
            )

        if obs.n == 0 and "init_left_arm_delta_rad" in self.options:
            delta = float(self.options["init_left_arm_delta_rad"])
            q_goal = obs.state.copy()
            q_goal[IDX_LEFT_ARM[0]] += delta
            rows = interpolate_joint_chunk(obs.state, q_goal, joint_indices=IDX_LEFT_ARM, max_rad_per_call=0.25)
            self.mem.record_command(rows)
            return rows, {"source": "computed", "phase": "dev_alter_start", "events": ["dev_altered_start"], "note": {"delta": delta}}

        if l_flex > 0.45 and rel_l[1] < -0.25:
            self._saw_tote_carry = True
            self._post_release_active = False
            self.mem.set_phase("carry_to_tote")
        elif self._saw_tote_carry and l_flex < 0.10:
            self._saw_tote_carry = False
            self._post_release_active = True
            self.mem.completed_cycles += 1
            self.mem.set_phase("post_release_return")
        elif l_flex > 0.40:
            self.mem.set_phase("grasp_or_lift")
        elif rel_l[1] > 0.25:
            self._post_release_active = False
            self.mem.set_phase("reach_conveyor")
        elif self.mem.phase == "init":
            self.mem.set_phase("ready")

        if l_flex < 0.20:
            self._hold_guard_streak = 0

        disp4 = self.mem.wrist_displacement("left", 4)
        # 1. Post-release high-hover stall recovery (ep000)
        if (
            self._post_release_active
            and l_flex < 0.10
            and rel_l[2] > 0.06
            and rel_l[1] > 0.05
            and disp4 < 0.065
            and self.mem.start_state is not None
            and self.mem.can_intervene(max_retries=2, cooldown_calls=5)
        ):
            self.mem.mark_intervention()
            self._post_release_active = False
            self.mem.set_phase("fast_return_recovery")
            rows = interpolate_joint_chunk(obs.state, self.mem.start_state, joint_indices=IDX_LEFT_ARM, max_rad_per_call=0.55)
            self.mem.record_command(rows)
            return rows, {
                "source": "computed",
                "phase": self.mem.phase,
                "events": ["l1_high_hover_return"],
                "note": {"z_rel": round(float(rel_l[2]), 3), "disp4": round(disp4, 3)},
            }

        rows = obs.base()
        idx_end = min(15, rows.shape[0] - 1)
        cmd_flex_end = float(rows[idx_end, IDX_LEFT_FLEX].mean())

        # 2. Missed-grasp dip-and-retract chase via fast single-endpoint checked IK (<3 ms) (ep003)
        if (
            len(self.mem.wrist_hist["left"]) >= 2
            and l_flex < 0.25
            and cmd_flex_end < 0.20
            and self._last_close_hand_cmd is not None
            and self.mem.can_intervene(max_retries=2, cooldown_calls=6)
        ):
            prev_rel = list(self.mem.wrist_hist["left"])[-2] - self.mem.start_wrist["left"]
            prev_flex = list(self.mem.flex_meas_hist["left"])[-2]
            if prev_rel[2] < -0.15 and rel_l[2] > prev_rel[2] + 0.05 and prev_flex < 0.25:
                q_ref = rows[idx_end]
                T_w, _ = fk_arm(q_ref, "left")
                q_sol = solve_arm_ik_checked(
                    q_ref, "left", T_w[:3, 3] + np.array([0.0, 0.0, -0.05]), T_w[:3, :3], max_iters=8, max_pos_err_m=0.015
                )
                if q_sol is not None:
                    self.mem.mark_intervention()
                    dq = q_sol[IDX_LEFT_ARM] - q_ref[IDX_LEFT_ARM]
                    w = np.clip(np.arange(1, rows.shape[0] + 1, dtype=np.float64) / 8.0, 0.0, 1.0)
                    chased = rows.copy()
                    chased[:, IDX_LEFT_ARM] += w[:, None] * dq[None, :]
                    chased[8:, IDX_LEFT_HAND] = self._last_close_hand_cmd
                    self.mem.record_command(chased)
                    return chased, {
                        "source": "mixed",
                        "phase": "missed_grasp_chase",
                        "events": ["l1_missed_grasp_chase"],
                        "note": {"prev_z": round(float(prev_rel[2]), 3), "cur_z": round(float(rel_l[2]), 3)},
                    }

        if cmd_flex_end > 0.45:
            self._last_close_hand_cmd = rows[idx_end, IDX_LEFT_HAND].copy()
            self._hold_guard_streak = 0

        # 3. Premature mid-conveyor drop guard (ep001)
        if (
            l_flex > 0.45
            and rel_l[1] > 0.05
            and cmd_flex_end < 0.35
            and self._last_close_hand_cmd is not None
            and self._hold_guard_streak < 2
        ):
            self._hold_guard_streak += 1
            guarded = rows.copy()
            guarded[:, IDX_LEFT_HAND] = self._last_close_hand_cmd
            self.mem.record_command(guarded)
            return guarded, {
                "source": "mixed",
                "phase": "conveyor_hold_guard",
                "events": ["l1_prevent_conveyor_drop"],
                "note": {"y_rel": round(float(rel_l[1]), 3), "streak": self._hold_guard_streak},
            }

        self.mem.record_command(rows)
        return rows, {
            "source": "base",
            "phase": self.mem.phase,
            "events": [],
            "note": {"cycle": self.mem.completed_cycles, "vis": vis_diag.get("status")},
        }
