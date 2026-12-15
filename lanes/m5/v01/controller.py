# SPDX-License-Identifier: Apache-2.0
"""DB-M5 (Moving Kit-Box Placement) Stateful Memory & Selective Bin-Stall Recovery Controller.

Zero base-frame constants: all geometry is episode-relative (`call 0` pose & relative wrist delta).
Mechanism (AgenticTactileVLA arXiv:2610.04391 + AESOP):
1. Normal operation: 100% transparent pass-through to OpenWAM (`source='base'`).
   In Exp 0, 4/4 episodes that lifted a bolt succeeded at placement; only ep=2 stalled at the bin
   with 0.0 N contact (`disp8 < 0.022 m` for 20+ calls).
2. Selective bin-stall recovery (`m5_bin_stall_retry`): fires ONLY when `call_n >= 16`, the hand
   has never closed on a bolt (`max_flex_seen < 0.40`), and left wrist displacement over the last
   8 calls (~4.3 s) drops below `0.022 m` (good eps minimum is `0.026 m` -> G=0 false firings).
   Executes a 1-call relative upward/lateral micro-retract toward ready posture (without calling
   OpenWAM, saving ~1 s wall time) so OpenWAM receives a fresh bin view and breaks the stall.
"""

from __future__ import annotations

import numpy as np

from kinematics import IDX_LEFT_ARM, IDX_LEFT_FLEX, interpolate_joint_chunk, shift_chunk_eef
from memory import EpisodeMemory

BASE_FRAME_CONSTANTS = 0


class Controller:
    def __init__(self, options: dict | None = None) -> None:
        self.options = dict(options or {})
        self.mem = EpisodeMemory(history_len=24)
        self._max_flex_seen = 0.0

    def step(self, obs):
        m = self.mem.observe(obs.state, obs.n, obs.t)
        l_flex = m["left_flex"]
        self._max_flex_seen = max(self._max_flex_seen, l_flex)

        # Optional dev altered-start perturbation for `h.py adopt` validation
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

        # Update semantic phase in EpisodeMemory
        if self._max_flex_seen >= 0.45:
            if l_flex < 0.25:
                self.mem.set_phase("released")
            else:
                self.mem.set_phase("carry_and_place")
        elif obs.n >= 4:
            self.mem.set_phase("bin_pickup")
        else:
            self.mem.set_phase("approach_bin")

        # Selective stall detector: strict G=0 separation on Exp 0 (good min disp8=0.026m, fail=0.009m)
        disp8 = self.mem.wrist_displacement("left", 8)
        if (
            obs.n >= 16
            and self._max_flex_seen < 0.40
            and disp8 < 0.022
            and self.mem.start_state is not None
            and self.mem.can_intervene(max_retries=2, cooldown_calls=8)
        ):
            self.mem.mark_intervention()
            self.mem.set_phase("bin_stall_retry")
            # Relative task-space lift (+6 cm Z) and slight lateral shift (+4 cm Y on try 1, -4 cm on try 2)
            # to break visual dead-zone without any base-frame constants.
            lat = 0.04 if (self.mem.retry_count % 2 == 1) else -0.04
            base_hold = np.tile(obs.state, (32, 1))
            # Open fingers slightly to episode start flex during retract
            base_hold[:, IDX_LEFT_FLEX] = self.mem.start_state[IDX_LEFT_FLEX]
            shifted = shift_chunk_eef(
                base_hold,
                "left",
                np.array([0.0, lat, 0.06], dtype=np.float64),
                ramp_steps=16,
                keep_rot=True,
                max_pos_err_m=0.015,
            )
            if shifted is None:
                # Checked IK refused -> step aside to OpenWAM (WRAPPER.md contract 7)
                rows = obs.base()
                self.mem.record_command(rows)
                return rows, {
                    "source": "base",
                    "phase": self.mem.phase,
                    "events": ["measure_failed"],
                    "note": {"disp8": round(disp8, 4)},
                }

            self.mem.record_command(shifted)
            return shifted, {
                "source": "computed",
                "phase": self.mem.phase,
                "events": ["m5_bin_stall_retry"],
                "note": {"disp8": round(disp8, 4), "retry": self.mem.retry_count, "lat": lat},
            }

        rows = obs.base()
        self.mem.record_command(rows)
        return rows, {
            "source": "base",
            "phase": self.mem.phase,
            "events": [],
            "note": {"max_flex": round(self._max_flex_seen, 3), "disp8": round(disp8, 3) if np.isfinite(disp8) else -1.0},
        }
