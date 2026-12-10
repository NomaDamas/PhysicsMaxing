# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Pack-invoice task: put one sheet from the paper stack into the open outbound box."""

from __future__ import annotations

from dataclasses import MISSING
from functools import partial
from typing import Any

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg, TerminationTermCfg
from isaaclab.utils.configclass import configclass

from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.success_rate import SuccessRateMetric
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg

from dexbench_arena.contact_materials import HandContactMaterialCfg

from dexbench_arena.deformables.newton_solver_slot import defer_initial_graph_capture
from dexbench_arena.deformables.pack_invoice_runtime import attach_pack_invoice_sidecar
from dexbench_arena.deformables.pack_invoice_setup import pack_invoice_sheet_count
from dexbench_arena.deformables.pack_invoice_scene_randomization import PACK_INVOICE_INSTRUCTION
from dexbench_arena.deformables.paper_stack import get_active_paper_stack
from dexbench_arena.evaluation.replay_guards import deterministic_reset
from dexbench_arena.tasks.predicates.rest import GRASP_HEIGHT_GAIN_M
from dexbench_arena.tasks.task_termination import best_candidate_progress, task_termination_cfg


def _active_paper_stack():
    stack = get_active_paper_stack()
    if stack is None:
        raise RuntimeError("pack_invoice: no paper sidecar is active; the env was built without attach_paper_sidecar")
    return stack


@deterministic_reset
def attach_paper_sidecar(env: ManagerBasedRLEnv, env_ids, paper_hand=None, paper_args=None, scene_args=None,
                         paper_pile=None) -> None:
    """Startup event: refuse more than one env and attach the paper sidecar, which builds it at the first reset."""

    if env.num_envs != 1:
        raise ValueError(f"pack_invoice simulates the paper of env 0 only; run it with --num_envs 1, not {env.num_envs}")
    attach_pack_invoice_sidecar(env, hand=paper_hand, paper_args=paper_args, scene_args=scene_args,
                                paper_pile=paper_pile)


def invoice_sheet_packed(
    env: ManagerBasedRLEnv,
    min_inside_frac: float = 0.9,
    settle_speed_m_s: float = 0.30,
) -> torch.Tensor:
    """True when any paper sheet rests inside the open box's interior volume."""

    base = env.unwrapped
    packed = _active_paper_stack().sheets_in_box(min_inside_frac=min_inside_frac, settle_speed_m_s=settle_speed_m_s)
    base._packed_invoice_sheets = torch.as_tensor(packed, device=base.device).expand(base.num_envs, -1)
    return base._packed_invoice_sheets.any(dim=1)


def invoice_sheet_dropped(
    env: ManagerBasedRLEnv,
    drop_height_m: float = 0.15,
) -> torch.Tensor:
    """True when any sheet centroid fell ``drop_height_m`` below its pile's base."""

    num_envs = env.unwrapped.num_envs
    device = env.unwrapped.device
    stack = _active_paper_stack()
    dropped = stack.any_sheet_dropped(drop_height_m)
    return torch.full((num_envs,), dropped, dtype=torch.bool, device=device)


def _sheet_centroids(env, stack):
    """Read the particle buffer once for all candidate geometry in this tracker step."""
    base = env.unwrapped
    key = (stack, base.common_step_counter)
    cached = getattr(base, "_invoice_sheet_centroids", None)
    if cached is None or cached[0] != key:
        base._invoice_sheet_centroids = (key, stack.sheet_centroids())
    return base._invoice_sheet_centroids[1]


def invoice_sheet_lifted(env, sheet_index: int, min_height_gain_m: float) -> torch.Tensor:
    """Measure this sheet's lift from the drawn top of its own pile."""
    stack = _active_paper_stack()
    site = stack.sheet_site(sheet_index)
    top = (site.base_z + stack.reset_offset_z + stack.cfg.drop_gap_m
           + (site.num_sheets - 1) * stack.cfg.sheet_spacing_m)
    lifted = _sheet_centroids(env, stack)[sheet_index, 2] > top + min_height_gain_m
    return torch.full((env.num_envs,), bool(lifted), dtype=torch.bool, device=env.device)


def invoice_sheet_over_box(env, sheet_index: int) -> torch.Tensor:
    """Measure this centroid in the drawn box's frame, above its rim."""
    stack = _active_paper_stack()
    box = stack.box
    x, y, z = box.to_box_frame(_sheet_centroids(env, stack)[sheet_index])
    over = abs(x) < box.interior_half_x and abs(y) < box.interior_half_y and z >= box.rim_z
    return torch.full((env.num_envs,), bool(over), dtype=torch.bool, device=env.device)


def invoice_placement_accepted(env, sheet_index: int):
    return env.unwrapped._packed_invoice_sheets[:, sheet_index]


@configclass
class PackInvoiceTerminationsCfg:
    """Success and failure terms for the pack-invoice task; the episode limit is the task's ``timeout_s``."""

    success: TerminationTermCfg = MISSING

    sheet_dropped: TerminationTermCfg = MISSING


@configclass
class PackInvoiceEventsCfg:
    """The paper sidecar's attachment, at startup on every construction path."""

    attach_paper: EventTermCfg = MISSING


class DexBenchPackInvoiceTask(TaskBase):
    """Success when a sheet from the invoice stack rests inside the open box."""

    def __init__(
        self,
        episode_length_s: float | None = 120.0,
        task_description: str | None = None,
        min_inside_frac: float = 0.9,
        settle_speed_m_s: float = 0.30,
        drop_height_m: float = 0.15,
        hand_contact_material: HandContactMaterialCfg | None = None,
        robot_joint_pos_overrides: dict[str, float] | None = None,
        paper_args: dict[str, Any] | None = None,
        scene_args: dict[str, float] | None = None,
        paper_pile: Any = None,
    ):
        if task_description is None:
            task_description = PACK_INVOICE_INSTRUCTION
        elif not task_description.strip():
            raise ValueError("task_description is empty; leave it unset for the task's own instruction")
        super().__init__(episode_length_s=episode_length_s, task_description=task_description)
        self.hand_contact_material = hand_contact_material
        self.robot_joint_pos_overrides = dict(robot_joint_pos_overrides) if robot_joint_pos_overrides else None
        self.termination_cfg = PackInvoiceTerminationsCfg(
            success=TerminationTermCfg(
                func=invoice_sheet_packed,
                params={
                    "min_inside_frac": min_inside_frac,
                    "settle_speed_m_s": settle_speed_m_s,
                },
            ),
            sheet_dropped=TerminationTermCfg(
                func=invoice_sheet_dropped,
                params={"drop_height_m": drop_height_m},
            ),
        )
        self.events_cfg = PackInvoiceEventsCfg(attach_paper=EventTermCfg(
            func=attach_paper_sidecar, mode="startup",
            params={"paper_args": dict(paper_args or {}), "scene_args": dict(scene_args or {}), "paper_pile": paper_pile},
        ))

    def configure_for_embodiment(self, embodiment: Any) -> None:
        """Hand the embodiment's ``paper_hand`` to the sidecar; a robot that declares none is refused here."""

        defer_initial_graph_capture()
        if getattr(getattr(embodiment, "scene_config", None), "robot", None) is None:
            return
        hand = getattr(embodiment, "paper_hand", None)
        if hand is None:
            raise ValueError(f"pack_invoice needs the embodiment to declare paper_hand; "
                             f"{getattr(embodiment, 'name', type(embodiment).__name__)} declares none")
        self.events_cfg.attach_paper.params["paper_hand"] = hand

    def get_scene_cfg(self) -> Any:
        return None

    def get_termination_cfg(self) -> TaskTerminationCfg:
        sheet_count = pack_invoice_sheet_count(self.events_cfg.attach_paper.params["paper_args"])
        stages = {
            f"sheet_{i}": [
                partial(invoice_sheet_lifted, sheet_index=i, min_height_gain_m=GRASP_HEIGHT_GAIN_M),
                partial(invoice_sheet_over_box, sheet_index=i),
                partial(invoice_placement_accepted, sheet_index=i),
            ]
            for i in range(sheet_count)
        }
        return task_termination_cfg(
            self.episode_length_s, self.termination_cfg,
            partial_credit_criteria=[best_candidate_progress(
                "pack_invoice", "Lift a sheet, carry it over the open box, then settle it inside.", stages)],
        )

    def get_events_cfg(self) -> Any:
        return self.events_cfg

    def get_mimic_env_cfg(self, arm_mode: Any) -> Any:
        return None

    def get_metrics(self) -> list[MetricBase]:
        return [SuccessRateMetric()]
