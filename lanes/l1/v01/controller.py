# SPDX-License-Identifier: Apache-2.0
"""DB-L1 (Conveyor Polybag Sorting) Stateful Memory & Selective Recovery Controller.

Zero base-frame constants: all geometry is episode-relative (`call 0` start pose).
Mechanism (Monitor-Guided Geometry-VLA Handoff, arXiv:2612.12633):
1. Maintains `EpisodeMemory` across stateless /predict calls to track bag carry -> tote release.
2. Normal operation: 100% transparent pass-through to OpenWAM (`source='base'`).
3. Selective recovery (`l1_high_hover_return`): if after verified tote release the left arm
   stalls hovering high above ready height (`z_rel > 0.06 m`, `y_rel > 0.05 m`, `disp4 < 0.065 m`),
   interpolates the left arm smoothly toward this episode's own `call 0` ready pose for 1 call
   (no OpenWAM call -> saves ~0.9 s wall time and breaks the post-release hover stall).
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
        self._saw_tote_carry = False
        self._post_release_active = False

    def step(self, obs):
        m = self.mem.observe(obs.state, obs.n, obs.t)
        rel_l = self.mem.wrist_rel_to_start("left")
        l_flex = m["left_flex"]

        # Optional dev altered-start perturbation (never active when options == {})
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

        # Selective intervention: break post-release high-hover stall (verified G=0 on Exp 0 good eps)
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
                "note": {"z_rel": round(float(rel_l[2]), 3), "disp4": round(disp4, 3), "cycle": self.mem.completed_cycles},
            }

        rows = obs.base()
        self.mem.record_command(rows)
        return rows, {
            "source": "base",
            "phase": self.mem.phase,
            "events": [],
            "note": {"cycle": self.mem.completed_cycles, "disp4": round(disp4, 3) if np.isfinite(disp4) else -1.0},
        }
