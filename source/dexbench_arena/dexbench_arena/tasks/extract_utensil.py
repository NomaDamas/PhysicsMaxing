# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Extract one named utensil while retaining the rest in the support hand."""

from dataclasses import MISSING
from functools import partial

import torch
from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import EventTermCfg, RecorderTerm, RecorderTermCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab_arena.metrics.success_rate import SuccessRateMetric
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox

from dexbench_arena.embodiments.joint_state import as_torch
from dexbench_arena.tasks.predicates.geometry import object_center_env, root_quat_w
from dexbench_arena.tasks.predicates.grasp_feedback import SupportGraspFeedback
from dexbench_arena.tasks.predicates.hold import sustained, reset_sustained
from dexbench_arena.tasks.predicates.object_state import get_root_pos_w
from dexbench_arena.tasks.task_termination import task_termination_cfg


BIN_XY = ((3.346, .130), (3.454, .410))
BIN_FLOOR = .757
BIN_RIM = .862
TABLE_TOP = .750
WRIST_RETENTION_M = .18
TABLE_CLEARANCE_M = .02


def _utensil_bounds(env, name, bounds):
    """Center and rotated bounding-box corners in the environment frame."""
    box = AxisAlignedBoundingBox(tuple(bounds[0]), tuple(bounds[1])).to(env.device)
    center = object_center_env(env, name, box.center[0])
    root = get_root_pos_w(env, name) - env.scene.env_origins
    rotated = box.rotated_by_quat(root_quat_w(env, name))
    return center, rotated.min_point + root, rotated.max_point + root


def utensil_status(env, object_names, object_bounds, reference_body):
    """Return retained, released-in-bin and dropped masks, without a speed gate."""
    robot = env.scene['robot']
    positions = as_torch(robot.data.body_pos_w)
    wrist = positions[:, robot.body_names.index(reference_body)]
    body_env = positions - env.scene.env_origins[:, None]
    retained, placed, dropped = [], [], []
    for name, bounds in zip(object_names, object_bounds, strict=True):
        center, lower, upper = _utensil_bounds(env, name, bounds)
        distance = torch.linalg.vector_norm(center + env.scene.env_origins - wrist, dim=-1)
        retained.append((distance < WRIST_RETENTION_M) & (lower[:, 2] > TABLE_TOP + TABLE_CLEARANCE_M))
        lo, hi = center.new_tensor(BIN_XY)
        inside = ((center[:, :2] >= lo) & (center[:, :2] <= hi)).all(dim=-1)
        gap = lower[:, 2] - BIN_FLOOR
        seated = (gap > -.020) & (gap < .008) & (upper[:, 2] < BIN_RIM)
        near = ((body_env >= lower[:, None] - .035) & (body_env <= upper[:, None] + .035)).all(dim=-1)
        placed.append(inside & seated & ~near.any(dim=1))
        dropped.append(lower[:, 2] < TABLE_TOP - .15)
    return tuple(torch.stack(values, dim=1) for values in (retained, placed, dropped))


def _retained_peers(held, placed, dropped, target):
    others = [i for i in range(held.shape[1]) if i != target]
    return held[:, others].all(dim=1) & ~placed[:, others].any(dim=1) & ~dropped.any(dim=1)


def extracted_utensil_placed(env, object_names, object_bounds, reference_body, target_object, hold_time_s=.5):
    held, placed, dropped = utensil_status(env, object_names, object_bounds, reference_body)
    target = object_names.index(target_object)
    ok = placed[:, target] & _retained_peers(held, placed, dropped, target)
    return sustained(env, ok, hold_time_s=hold_time_s, key='h3_extract')


def utensil_dropped(env, object_names, object_bounds, reference_body):
    return utensil_status(env, object_names, object_bounds, reference_body)[2].any(dim=1)


def target_utensil_separated(env, object_names, object_bounds, reference_body, target_object, require_over_bin=False):
    """A retained bundle with the target carried clear of the wrist or released inside the bin."""
    held, placed, dropped = utensil_status(env, object_names, object_bounds, reference_body)
    target = object_names.index(target_object)
    center, lower, _ = _utensil_bounds(env, target_object, object_bounds[target])
    robot = env.scene['robot']
    wrist = as_torch(robot.data.body_pos_w)[:, robot.body_names.index(reference_body)]
    separated = torch.linalg.vector_norm(center + env.scene.env_origins - wrist, dim=-1) >= WRIST_RETENTION_M
    lo, hi = center.new_tensor(BIN_XY)
    over_bin = ((center[:, :2] >= lo) & (center[:, :2] <= hi)).all(dim=-1) & (center[:, 2] >= BIN_FLOOR)
    clear = over_bin if require_over_bin else (over_bin | (lower[:, 2] > TABLE_TOP + TABLE_CLEARANCE_M))
    return _retained_peers(held, placed, dropped, target) & (placed[:, target] | (separated & clear))


ROBOT_LINKS_GROUP = "robot_links"


class RobotLinksRecorder(RecorderTerm):
    """Record every robot link and the support wrist in env-relative metres alongside the post-step scene state."""

    def record_post_step(self):
        robot = self._env.scene["robot"]
        positions = as_torch(robot.data.body_pos_w) - self._env.scene.env_origins[:, None]
        wrist = positions[:, robot.body_names.index(self.cfg.reference_body)]
        return ROBOT_LINKS_GROUP, {"body_pos": positions, "reference_pos": wrist}


@configclass
class RobotLinksRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = RobotLinksRecorder
    reference_body: str = MISSING


@configclass
class ExtractionTerminations:
    success: TerminationTermCfg = MISSING
    dropped: TerminationTermCfg = MISSING


@configclass
class ExtractionEvents:
    support_feedback: EventTermCfg = MISSING
    reset_hold: EventTermCfg = EventTermCfg(func=reset_sustained, mode='reset', params={'key': 'h3_extract'})


class ExtractUtensilTask(TaskBase):
    """Fixed-target task with an automatically controlled, yielding support hand."""

    def __init__(self, assets, target, joint_targets, episode_length_s=25.):
        noun = 'table knife' if target == 'knife' else target
        super().__init__(episode_length_s, f'Take the {noun} from your left hand and place it in the bin. '
                         'Keep the other utensils in your left hand.')
        self.assets = assets
        self.object_name = next(a['object_name'] for a in assets if a['type'] == target)
        self.robot_joint_pos_overrides = dict(joint_targets)
        self.reference_body = None
        self.events = None

    def configure_for_embodiment(self, embodiment):
        if embodiment.support_hand_mode != 'init_q':
            raise ValueError('H3 requires the saved support-grasp action')
        self.reference_body = embodiment.support_grasp_reference_body
        params = dict(robot_name='robot', reference_body=self.reference_body,
                      finger_body_patterns=embodiment.support_grasp_finger_body_patterns,
                      object_names=[a['object_name'] for a in self.assets],
                      object_bounds=[a['body_bounds'] for a in self.assets], target_object=self.object_name,
                      support_action='joint_pos', feedback_dt=1 / 30)
        self.events = ExtractionEvents(support_feedback=EventTermCfg(
            func=SupportGraspFeedback, mode='interval', is_global_time=True,
            interval_range_s=(1 / 30, 1 / 30), params=params))

    def get_termination_cfg(self):
        if self.reference_body is None:
            raise RuntimeError('Configure the support embodiment before building H3 terms')
        params = dict(object_names=[a['object_name'] for a in self.assets],
                      object_bounds=[a['body_bounds'] for a in self.assets], reference_body=self.reference_body)
        target_params = dict(params, target_object=self.object_name)
        terms = ExtractionTerminations(
            success=TerminationTermCfg(func=extracted_utensil_placed, params=target_params),
            dropped=TerminationTermCfg(func=utensil_dropped, params=params))
        return task_termination_cfg(
            self.episode_length_s, terms,
            partial_credit=[
                partial(target_utensil_separated, **target_params),
                partial(target_utensil_separated, **target_params, require_over_bin=True),
                partial(extracted_utensil_placed, **target_params, hold_time_s=0.0),
                terms.success,
            ],
            partial_credit_name='extract_utensil',
            partial_credit_description='Separate the target, carry it over the bin, release it with the others retained, then hold.',
        )

    def get_scene_cfg(self):
        return None

    def get_events_cfg(self):
        return self.events

    def get_mimic_env_cfg(self, arm_mode):
        return None

    def get_metrics(self):
        return [SuccessRateMetric()]

    def get_viewer_cfg(self):
        return ViewerCfg(eye=(3.05, .85, 1.65), lookat=(3.5, .4, 1.05))
