# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Record the pack-invoice paper's sheets in a group of their own, ``paper_sheets``."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import warp as wp
from isaaclab.managers import RecorderTerm, RecorderTermCfg
from isaaclab.utils.configclass import configclass

from dexbench_arena.deformables.paper_stack import PaperStackVBD, get_active_paper_stack
from dexbench_arena.embodiments.recorder_terms import with_declared_recorder_term

RECORDER_TERM_NAME = "record_paper_sheet_states"
PAPER_SHEETS_GROUP = "paper_sheets"
"""The demo's group the sheets are recorded under (module docstring)."""
SHEET_ENTITY_PREFIX = "invoice_sheet_"
"""A sheet's name in the group: this prefix and its index in the paper world."""


def sheet_states(stack: PaperStackVBD, origin: torch.Tensor, device) -> dict[str, dict[str, torch.Tensor]]:
    """Every sheet's ``nodal_position`` (relative to ``origin``) and ``nodal_velocity``, (1, P, 3) each, on
    ``device``: one row, for the paper's one env."""
    q = wp.to_torch(stack.state_0.particle_q).to(device)
    qd = wp.to_torch(stack.state_0.particle_qd).to(device)
    out = {}
    for i in range(stack.num_sheets):
        sheet = stack.sheet_slice(i)
        out[f"{SHEET_ENTITY_PREFIX}{i}"] = {
            "nodal_position": (q[sheet] - origin).unsqueeze(0).clone(),
            "nodal_velocity": qd[sheet].unsqueeze(0).clone(),
        }
    return out


def sheet_initial_states(stack: PaperStackVBD, origin: torch.Tensor, device) -> dict[str, dict[str, torch.Tensor]]:
    """:func:`sheet_states` with each sheet's surface (``triangles``, ``grid_resolution``)."""
    states = sheet_states(stack, origin, device)
    resolution = torch.tensor([list(stack.cfg.resolution)], dtype=torch.int32, device=device)
    for i in range(stack.num_sheets):
        triangles = torch.as_tensor(stack.sheet_triangles(i).astype(np.int32), device=device)
        states[f"{SHEET_ENTITY_PREFIX}{i}"].update(triangles=triangles.unsqueeze(0), grid_resolution=resolution)
    return states


def _station_geometry(stack: PaperStackVBD, origin: torch.Tensor, device) -> dict[str, torch.Tensor]:
    """One row per episode. Positions are env-relative, lengths in metres and yaw in radians."""
    box = stack.box
    x, y, z = origin.tolist()
    sites = [stack.sheet_site(i) for i in range(stack.num_sheets)]

    def row(value, dtype=torch.float64):
        return torch.tensor([value], dtype=dtype, device=device)

    return {
        "box_center_xy": row((box.center_xy[0] - x, box.center_xy[1] - y)),
        "box_yaw_rad": row(box.yaw_rad),
        "box_floor_z": row(box.floor_z - z),
        "box_interior_depth": row(box.interior_depth),
        "box_interior_half_xy": row((box.interior_half_x, box.interior_half_y)),
        "pile_base_z": row([site.base_z - z for site in sites]),
        "pile_num_sheets": row([site.num_sheets for site in sites], torch.int32),
        "pile_offset_z": row(stack.reset_offset_z),
        "drop_gap_m": row(stack.cfg.drop_gap_m),
        "sheet_spacing_m": row(stack.cfg.sheet_spacing_m),
    }


class PaperSheetStatesRecorder(RecorderTerm):
    """The paper's sheets under ``paper_sheets`` (module docstring)."""

    def __init__(self, cfg: PaperSheetStatesRecorderCfg, env):
        super().__init__(cfg, env)
        self._initial_pending = False

    def _origin(self) -> torch.Tensor:
        return self._env.scene.env_origins[0]

    def _initial(self, stack: PaperStackVBD):
        origin, device = self._origin(), self._env.device
        return PAPER_SHEETS_GROUP, {
            "initial_state": sheet_initial_states(stack, origin, device),
            "station": _station_geometry(stack, origin, device),
        }

    def record_post_reset(self, env_ids: Sequence[int] | None):
        stack = get_active_paper_stack()
        if stack is None:
            self._initial_pending = True
            return None, None
        self._initial_pending = False
        return self._initial(stack)

    def record_pre_step(self):
        stack = get_active_paper_stack()
        if not self._initial_pending or stack is None:
            return None, None
        self._initial_pending = False
        return self._initial(stack)

    def record_post_step(self):
        stack = get_active_paper_stack()
        if stack is None:
            raise RuntimeError("the paper sheets' recorder found no paper sidecar after a step")
        return f"{PAPER_SHEETS_GROUP}/states", sheet_states(stack, self._origin(), self._env.device)


@configclass
class PaperSheetStatesRecorderCfg(RecorderTermCfg):
    """Configuration for :class:`PaperSheetStatesRecorder`."""

    class_type: type[RecorderTerm] = PaperSheetStatesRecorder


def with_paper_sheet_recording(previous):
    """Add the paper term to the demo, Mimic and per-step evaluation recorder configurations."""
    return with_declared_recorder_term(previous, RECORDER_TERM_NAME, PaperSheetStatesRecorderCfg())
