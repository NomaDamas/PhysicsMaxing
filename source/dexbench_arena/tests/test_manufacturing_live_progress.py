# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Manufacturing episodes scored by the factory's live tracker on measured task states."""

import math
from types import SimpleNamespace

import pytest

pytest.importorskip("isaaclab.sim", exc_type=ImportError)
pytest.importorskip("isaaclab_arena")

import torch  # noqa: E402
from test_progress_chains import ProgressEpisode, _Env, _Scene  # noqa: E402

from dexbench_arena.environments.manipulation import e3_assembly_line_environment as e3  # noqa: E402
from dexbench_arena.layouts.db_m5_parts import DEFAULT_PART, get_m5_part  # noqa: E402
from dexbench_arena.tasks.power_driver_torque import ContactTorqueFastening, TorqueFasteningState  # noqa: E402


@pytest.mark.parametrize("ending", ["turn_timeout", "seat_timeout", "success"])
def test_m3_measured_active_bolts(ending):
    task = e3.DexBenchManufacturingE3M3Environment()._build_task(e3.DexBenchManufacturingE3M3EnvironmentCfg())
    env = _Env(_Scene([], [task.object_name]))
    tool = env.scene[task.object_name]
    tool.place((0., 0., .8))
    model = TorqueFasteningState(task.events.power_driver_fastening.params["seated_heads"], 1)
    event = object.__new__(ContactTorqueFastening)
    event.model = model
    event.screw_ids = {i: (0, 1, 0) for i in task.active_bolt_indices}
    joints = torch.zeros(6, 2)
    event.bolts = [SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=row[None]))) for row in joints]
    env.event_manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=event))
    cap = {"turn_timeout": 6, "seat_timeout": 7}.get(ending)
    run = ProgressEpisode(task, env, timeout_steps=cap)
    run.step(0)
    tool.place((0., 0., .8422), (-.2164396, 0., 0., .9762960))
    run.step(0)
    tool.place((0., 0., .819))
    run.step(0)
    tool.place((0., 0., .821))
    joints[2:, 0] = 4 * math.tau
    run.step(.25)
    joints[1, 0] = .99 * math.tau
    run.step(.25)
    model.turns[0, 1] = .99
    joints[1, 0] = 1.01 * math.tau
    run.step(.5)
    assert run.events() == [("default_sequence", 0), ("default_sequence", 1)]
    if ending == "turn_timeout":
        run.timeout(.5)
        return
    angle = model.cfg.turns_to_seat * math.tau
    joints[1] = torch.tensor([angle, model.cfg.travel_m])
    run.step(.75)
    if ending == "seat_timeout":
        run.timeout(.75)
        return
    model.angle_rad[0, :2] = angle
    model.travel_m[0, :2] = model.cfg.travel_m
    run.step(.75)
    joints[0] = joints[1]
    run.step(1, success=True)


@pytest.mark.parametrize("finish", [False, True], ids=["dropped", "success"])
def test_m4_hand_start_depth_and_hold(finish):
    cfg = e3.DexBenchManufacturingE3M4EnvironmentCfg(task="hand_start_leg")
    task = e3.DexBenchManufacturingE3M4Environment()._build_task(cfg)
    params = task.termination_cfg.success.params
    env = _Env(_Scene([params["object_name"], params["receiver_name"]]))
    leg = env.scene[params["object_name"]]
    env.scene[params["receiver_name"]].place((0., 0., 1.))
    x, y, z = params["hole_in_receiver_xyz"]
    mouth = 1. + z
    leg.place((x + .1, y, mouth))
    run = ProgressEpisode(task, env)
    run.step(0)
    leg.place((x + .1, y, mouth + .03))
    run.step(.25)
    leg.place((x + .1, y, mouth - params["min_depth_m"]))
    run.step(.25)
    leg.place((x, y, mouth - .0001))
    run.step(.5)
    assert run.events()[-1] == ("default_sequence", 1)
    if not finish:
        leg.place((x + .1, y, 0.))
        run.step(.5)
        run.failed("leg_dropped")
        return
    leg.place((x, y, mouth - params["min_depth_m"] - .001))
    run.step(.75)
    run.step(1, success=True, steps=math.ceil(params["hold_time_s"] / env.step_dt) - 1)


@pytest.mark.parametrize("finish", [False, True], ids=["belt_end", "success"])
def test_m5_selected_compartment_on_the_belt(finish):
    cfg = e3.DexBenchManufacturingM5MovingConveyorKittingEnvironmentCfg(task="place_part_in_kit_box")
    task = e3.DexBenchManufacturingM5MovingConveyorKittingEnvironment()._build_task(cfg)
    p = task.termination_cfg.success.params
    env = _Env(_Scene([*task.part_names, task.kit_box_name]))
    box = env.scene[task.kit_box_name]
    y = sum(p["belt_y_range"]) / 2
    z = p["belt_top_z"]
    for name in task.part_names:
        env.scene[name].place((-.5, y, z))
    box.place((0., y, z))
    run = ProgressEpisode(task, env)
    run.step(0)
    name = task.part_names[-1]
    part = env.scene[name]
    _, dy, dz = p["part_center_local"]
    part.place((-.5, y + 2 * dy, z + 2 * dz), (1., 0., 0., 0.))
    run.step(0)
    part.place((-.5, y, z + .03))
    run.step(1 / 3)

    def place_in(index, box_z, which=part):
        lo, hi = p["compartments_min_xy_local"][index], p["compartments_max_xy_local"][index]
        cx, cy = ((a + b) / 2 for a, b in zip(lo, hi))
        (dx, dy, dz), quat = get_m5_part(DEFAULT_PART).kit_box_pose_local(cx)
        box.place((0., y, box_z))
        which.place((cx + dx, y + cy + dy, box_z + p["compartment_floor_z_local"] + dz + .002), quat)

    selected = p["default_empty_compartment"]
    place_in((selected + 1) % len(p["compartments_min_xy_local"]), z)
    run.step(1 / 3)
    place_in(selected, z + .10)
    run.step(1 / 3)
    other_name = task.part_names[0]
    other = env.scene[other_name]
    place_in(selected, z, which=other)
    run.step(1 / 3)
    other.place((-.5, y, z))
    place_in(selected, z)
    run.step(2 / 3)
    assert run.events()[-1] == (name, 1)
    if not finish:
        box.place((task.termination_cfg.kit_box_reached_belt_end.params["belt_end_x"], y, z))
        run.step(2 / 3)
        run.failed("kit_box_reached_belt_end")
        return
    part.place((-.5, y, z))
    place_in(selected, z, which=other)
    run.step(1, success=True, steps=math.ceil(p["hold_time_s"] / env.step_dt) - 1)
    assert (other_name + "_accepted", 0) in run.events()
    assert (name, 2) not in run.events()
