# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Fresh H2 and H3 trajectories through the factory criteria and Arena tracker."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("isaaclab.sim", exc_type=ImportError)
pytest.importorskip("isaaclab_arena")

import torch  # noqa: E402
from test_progress_chains import ProgressEpisode, _Env, _Scene  # noqa: E402

from dexbench_arena.environments.manipulation import e4_h3_environment as h3  # noqa: E402
from dexbench_arena.environments.manipulation import e4_hotel_fb_pour_environment as h2  # noqa: E402
from dexbench_arena.tasks.lift_and_pour import GOBLET, POUR_HOLD_S, PourTaskWater  # noqa: E402


def pour_episode(cfg=None, *, timeout_steps=None):
    if cfg is None:
        cfg = h2.DexBenchHotelFBE4PourEnvironmentCfg(task="lift_and_pour", idealisk_pour=True,
                                                      pour_jug="idealisk", episode_length_s=90.)
    task = h2.DexBenchHotelFBE4PourEnvironment()._build_task(cfg)
    jug = task.termination_cfg.jug_dropped.params["jug_name"]
    env = _Env(_Scene([jug, GOBLET]))
    env.step_dt = 1 / 60
    env.get_episode_index = lambda _: 0
    env.scene[jug].place((0., 0., .8))
    water = object.__new__(PourTaskWater)
    water.env, water.episode, water.step_counter, water.failure = env, 0, -1, None
    water.sidecar, water.observe = SimpleNamespace(step=Mock()), lambda: None
    water.last = dict(target_ml=0., source_ml=100., spilled_ml=0., jug_z_m=.8)
    env.dexbench_pour_water = water
    return ProgressEpisode(task, env, timeout_steps=timeout_steps), env.scene[jug], water


@pytest.mark.parametrize(("jug_key", "supported_root_rise"), [
    ("idealisk", .039869), ("d00527_x15", .051933), ("steel_water_jug_tall", .031321),
    ("steel_pitcher_large", .033026), ("steel_pitcher_footed", .030531),
])
def test_h2_jug_must_clear_its_support(jug_key, supported_root_rise):
    cfg = h2.DexBenchHotelFBE4PourEnvironmentCfg(task="lift_and_pour", pour_jug=jug_key)
    run, jug, _ = pour_episode(cfg)
    run.step(0)
    jug.place((0., 0., .8 + supported_root_rise), (0., -.3420201, 0., .9396926))
    run.step(0)
    jug.place((0., 0., .819))
    run.step(0)
    jug.place((0., 0., .821))
    run.step(.25)


@pytest.mark.parametrize("ending", ["timeout", "spill", "success"])
def test_h2_measured_volume_and_five_second_hold(ending):
    run, jug, water = pour_episode(timeout_steps=6 if ending == "timeout" else None)
    run.step(0)
    jug.place((0., 0., .90), (0., -.3420201, 0., .9396926))
    water.last["target_ml"] = 9.
    run.step(.25)
    water.last["target_ml"] = 10.
    run.step(.5)
    assert run.events() == [("default_sequence", 0), ("default_sequence", 1)]
    if ending == "timeout":
        run.timeout(.5)
    elif ending == "spill":
        water.last.update(target_ml=90., spilled_ml=5.)
        run.step(.5)
        run.failed("water_spilled")
    else:
        water.last["target_ml"] = 90.
        run.step(.75, steps=math.ceil(POUR_HOLD_S / run.env.step_dt) - 1)
        run.step(1, success=True)
    assert water.sidecar.step.call_count == run.env.common_step_counter


@pytest.mark.parametrize("ending", ["bundle_dropped", "success", "release_near_wrist"])
def test_h3_only_the_separated_target_enters_the_bin(ending):
    factory = h3.H3Environment()
    bounds = ((-.003, -.003, -.003), (.003, .003, .003))
    factory.bundle = {"target": "fork", "loaded_starts": {"0": {"joint_targets": {}}},
                      "assets": [dict(type=name, object_name=name, body_bounds=bounds) for name in ("fork", "spoon")]}
    factory.head_joint_positions = {}
    task = factory._build_task(h3.H3EnvironmentCfg())
    task.configure_for_embodiment(SimpleNamespace(support_hand_mode="init_q", support_grasp_reference_body="wrist",
                                                   support_grasp_finger_body_patterns=["finger"]))
    env = _Env(_Scene(["fork", "spoon"], ["robot"]))
    origin = torch.tensor([11., -4., .4])
    env.scene.env_origins[0] = origin

    def world(x, z):
        return (origin + torch.tensor([x, .2, z])).tolist()

    wrist = world(3., 1.)
    env.scene["robot"].body_names = ["wrist"]
    env.scene["robot"].place(wrist, body_pos=[wrist])
    env.scene["spoon"].place(wrist)
    fork = env.scene["fork"]
    fork.place(wrist)
    run = ProgressEpisode(task, env)
    run.step(0)
    fork.place(world(3.25, .756))
    run.step(0)
    if ending == "release_near_wrist":
        wrist = world(3.40, .91)
        env.scene["robot"].place(wrist, body_pos=[wrist])
        env.scene["spoon"].place(wrist)
        fork.place(wrist)
        run.step(0)
        fork.place(world(3.40, .762))
        run.step(.25)
        run.step(.5)
        run.step(.75)
        run.step(1, success=True, steps=math.ceil(.5 / env.step_dt) - 3)
        return
    fork.place(world(3.25, 1.))
    run.step(.25)
    wrist = world(3.40, .95)
    env.scene["robot"].place(wrist, body_pos=[wrist])
    env.scene["spoon"].place(wrist)
    fork.place(wrist)
    run.step(.25)
    wrist = world(3., 1.)
    env.scene["robot"].place(wrist, body_pos=[wrist])
    env.scene["spoon"].place(wrist)
    run.step(.5)
    assert run.events()[-1] == ("default_sequence", 1)
    fork.place(world(3.40, .762))
    if ending == "bundle_dropped":
        env.scene["spoon"].place(world(3., .4))
        run.step(.5)
        run.failed("dropped")
        return
    run.step(.75)
    run.step(1, success=True, steps=math.ceil(.5 / env.step_dt) - 1)
