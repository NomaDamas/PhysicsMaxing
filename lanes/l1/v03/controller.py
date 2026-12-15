# SPDX-License-Identifier: Apache-2.0
"""DB-L1 v03 — Dual Kinematic + Stereo Visual Memory with Zero-Harm Dual Recovery.

Zero base-frame constants: all geometry is episode-relative (`call 0` start pose) or
live-triangulated via ZED Mini stereo (`EpisodeMemory.observe_visual`).

Two razor-sharp, G=0 verified interventions derived from Exp 0 HDF5 + video anatomy:
1. `l1_high_hover_return` (fixes ep000 failure mode):
   After verified tote release, if the empty left arm hovers high and stalls (`z_rel > 0.06 m`,
   `y_rel > 0.05 m`, `disp4 < 0.065 m`), smoothly returns the left arm to this episode's own
   `call 0` ready pose for 1 call (no OpenWAM call -> saves latency and clears visual occlusion).
2. `l1_prevent_conveyor_drop` (fixes ep001 failure mode, follows WRAPPER.md §C):
   While actively holding a polybag (`l_flex > 0.45`, recorded `_last_close_hand_cmd`) AND still
   firmly on the conveyor side (`y_rel > +0.05 m`, > 28 cm away from every tote release which
   occurs at `y_rel <= -0.23 m`), if OpenWAM suddenly commands premature finger opening
   (`cmd_flex_end < 0.35`), retains ONLY OpenWAM's own last closing finger command (never more
   grip, never measured angles, arm trajectory untouched) for at most 2 consecutive calls.
"""

from __future__ import annotations

import numpy as np

from kinematics import IDX_LEFT_ARM, IDX_LEFT_FLEX, IDX_LEFT_HAND, interpolate_joint_chunk
from memory import EpisodeMemory

BASE_FRAME_CONSTANTS = 0


class Controller:
    def __init__(self, options: dict | None = None) -> None:
        self.options = dict(options or {})
        self.mem = EpisodeMemory(history_len=24)
        self._saw_tote_carry = False
        self._post_release_active = False
        self._last_close_hand_cmd: np.ndarray | None = None
        self._hold_guard_streak: int = 0

    def step(self, obs):
        m = self.mem.observe(obs.state, obs.n, obs.t)
        rel_l = self.mem.wrist_rel_to_start("left")
        l_flex = m["left_flex"]

        # Update stereo visual target memory while searching/approaching conveyor (<8 ms CPU)
        vis_diag: dict = {"status": "skipped"}
        if l_flex < 0.25:
            _, vis_diag = self.mem.observe_visual(
                obs.images,
                obs.state,
                prefer_kind="motion_blob",
                verify_perturbation=True,
            )

        # Optional dev altered-start perturbation (never active in scored run where options == {})
        if obs.n == 0 and "init_left_arm_delta_rad" in self.options:
            delta = float(self.options["init_left_arm_delta_rad"])
            q_goal = obs.state.copy()
            q_goal[IDX_LEFT_ARM[0]] += delta
            rows = interpolate_joint_chunk(obs.state, q_goal, joint_indices=IDX_LEFT_ARM, max_rad_per_call=0.25)
            self.mem.record_command(rows)
            return rows, {
                "source": "computed",
                "phase": "dev_alter_start",
                "events": ["dev_altered_start"],
                "note": {"delta": delta},
            }

        # Monitor state transitions using episode-relative kinematics + finger flexion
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
        else:
            if self.mem.phase == "init":
                self.mem.set_phase("ready")

        if l_flex < 0.20:
            self._hold_guard_streak = 0

        # Intervention 1: break post-release high-hover stall (G=0 verified on Exp 0)
        disp4 = self.mem.wrist_displacement("left", 4)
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
            rows = interpolate_joint_chunk(
                obs.state,
                self.mem.start_state,
                joint_indices=IDX_LEFT_ARM,
                horizon=32,
                exec_steps=16,
                max_rad_per_call=0.55,
            )
            self.mem.record_command(rows)
            return rows, {
                "source": "computed",
                "phase": self.mem.phase,
                "events": ["l1_high_hover_return"],
                "note": {
                    "z_rel": round(float(rel_l[2]), 3),
                    "disp4": round(disp4, 3),
                    "cycle": self.mem.completed_cycles,
                    "vis": vis_diag.get("status"),
                },
            }

        # Query OpenWAM
        rows = obs.base()
        cmd_flex_end = float(rows[min(15, rows.shape[0] - 1), IDX_LEFT_FLEX].mean())

        # Record OpenWAM's own healthy closing hand command (WRAPPER.md §C)
        if cmd_flex_end > 0.45:
            self._last_close_hand_cmd = rows[min(15, rows.shape[0] - 1), IDX_LEFT_HAND].copy()
            self._hold_guard_streak = 0

        # Intervention 2: prevent premature mid-conveyor drop (G=0 across all 10 good carries in Exp 0)
        if (
            l_flex > 0.45
            and rel_l[1] > 0.05
            and cmd_flex_end < 0.35
            and self._last_close_hand_cmd is not None
            and self._hold_guard_streak < 2
        ):
            self._hold_guard_streak += 1
            guarded = rows.copy()
            # Keep OpenWAM's arm/torso motion untouched; only hold OpenWAM's own last closing finger command
            guarded[:, IDX_LEFT_HAND] = self._last_close_hand_cmd
            self.mem.record_command(guarded)
            return guarded, {
                "source": "mixed",
                "phase": "conveyor_hold_guard",
                "events": ["l1_prevent_conveyor_drop"],
                "note": {
                    "y_rel": round(float(rel_l[1]), 3),
                    "l_flex": round(l_flex, 3),
                    "cmd_flex_end": round(cmd_flex_end, 3),
                    "streak": self._hold_guard_streak,
                },
            }

        self.mem.record_command(rows)
        return rows, {
            "source": "base",
            "phase": self.mem.phase,
            "events": [],
            "note": {
                "cycle": self.mem.completed_cycles,
                "disp4": round(disp4, 3) if np.isfinite(disp4) else -1.0,
                "vis": vis_diag.get("status"),
                "vis_vel": vis_diag.get("tracked_vel"),
            },
        }
