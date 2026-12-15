# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Independent bag and parcel progress through the benchmark tasks' actual stream and relay."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("isaaclab.sim", exc_type=ImportError)
pytest.importorskip("isaaclab_arena")

import torch  # noqa: E402
import warp as wp  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_from_matrix  # noqa: E402
from test_progress_chains import ProgressEpisode, _Env, _Scene  # noqa: E402

from dexbench_arena.benchmark.model_run import compose, model_policy  # noqa: E402
from dexbench_arena.benchmark.models import resolve_model  # noqa: E402
from dexbench_arena.benchmark.spec import DB_L1  # noqa: E402
from dexbench_arena.environments.manipulation import e2_logistics_l1_environment as l1  # noqa: E402
from dexbench_arena.environments.manipulation import e2_logistics_l4_environment as l4  # noqa: E402
from dexbench_arena.layouts import e2_logistics_l4_layout as layout  # noqa: E402
from dexbench_arena.tasks.deliver_parcels_barcode_up import relay_parcels  # noqa: E402
from dexbench_arena.tasks.polybag_stream import IN_PLAY, PLACED, PolybagStream  # noqa: E402


@pytest.mark.parametrize("ending", ["early_disturbance", "late_disturbance", "base_all_three", "draped_first_bag"])
def test_l1_drawn_release_order_and_independent_bags(ending):
    cell = Path(__file__).resolve().parents[3] / "scripts/evaluation/experiment_configs/benchmark/db_l1_eval_train.yaml"
    doc = yaml.safe_load(cell.read_text())
    headline = ending != "base_all_three"
    if headline:
        model = resolve_model("gr00t")
        doc = compose(doc, model, model_policy(model, task="l1"), DB_L1.baseline_policy,
                      execution=DB_L1.policy_execution, scoring=DB_L1.scoring_environment)
    fields = {**doc["shared"]["environment"], **doc["runs"]["train_a"]["environment"]}
    fields.pop("type")
    task = l1.DexBenchLogisticsE2L1Environment()._build_task(l1.DexBenchLogisticsE2L1EnvironmentCfg(**fields))
    event = task.get_events_cfg().l1_stream
    env = _Env(_Scene([item.entity for item in event.params["items"]]))
    env.scene.env_origins[0] = torch.tensor([5., -3., .4])
    rest = torch.tensor([[-.03, -.01, 0.], [.03, .01, 0.]])
    for asset in env.scene.values():
        asset.template = SimpleNamespace(rest=rest)
    stream = PolybagStream(event, env)
    env.event_manager = SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=stream))
    first, second, third = reversed(stream.bags[:3])
    box = stream.boxes[0]
    for order, k in enumerate((first, box, second, third)):
        stream.used[0, k] = True
        stream.planned_release_t[0, k] = .5 * order
    run = ProgressEpisode(task, env)
    count = 2 if headline else 3
    assert [criterion.name for criterion in run.cfg.success[1:]] == [f"bag_{i + 1}" for i in range(count)]

    def events(route):
        return [(e.criteria_name, e.predicate_index) for e in run.tracker.get_events()[0] if e.sequence_name == route]

    total = 3 * count
    tote = (stream.tote_lo[0] + stream.tote_hi[0]) / 2
    tote[2] = max(stream.tote_hi[0, 2], event.params["belt_top_z"]) + .10

    def move(k, center):
        asset = env.scene[stream.items[k].entity]
        asset.data.particle_pos_w = SimpleNamespace(torch=(rest + center + env.scene.env_origins)[None])
        asset.data.particle_vel_w = SimpleNamespace(torch=torch.zeros_like(asset.data.particle_pos_w.torch))

    def release(k):
        stream.released[0, k], stream.state[0, k] = True, IN_PLAY

    def accept(k):
        stream.state[0, k], stream.final_step[0, k] = PLACED, env.common_step_counter + 1

    def disturb():
        stream.disturbed[0, box], stream.disturbed_step[0, box] = True, env.common_step_counter + 1

    for k in stream.bags:
        move(k, tote)
    run.step(0)
    release(third)
    run.step(0 if headline else 1 / total)
    extra = 0 if headline else 2
    run.step(extra / total)
    release(second)
    run.step((extra + 1) / total)
    run.step((extra + 2) / total)
    accept(second)
    run.step((extra + 2) / total)
    third_events = [] if headline else [("bag_3", 0), ("bag_3", 1)]
    assert events("handling") == third_events + [("bag_2", 0), ("bag_2", 1)]
    assert stream.bags_placed_in_order().item() == 0
    if ending == "early_disturbance":
        disturb()
        run.step(2 / total)
        run.failed("stream_failed")
        return
    release(first)
    if ending == "draped_first_bag":
        before_rim = tote.clone()
        before_rim[1] = stream.tote_lo[0, 1] - .05
        move(first, before_rim)
        run.step(3 / total)
        lo, hi = stream.tote_lo[0], stream.tote_hi[0]
        draped = ((lo + hi) / 2).repeat(5, 1)
        draped[:, 1] = lo[1] + torch.tensor([.015, .015, .015, -.045, -.045])
        bag = env.scene[stream.items[first].entity]
        bag.data.particle_pos_w = SimpleNamespace(torch=(draped + env.scene.env_origins)[None])
        bag.data.particle_vel_w = SimpleNamespace(torch=torch.zeros_like(bag.data.particle_pos_w.torch))
        params = event.params
        params["put_down"] = False
        for _ in range(1 + round(params["hold_s"] / env.step_dt)):
            stream(env, None, **params)
            if stream.state[0, first] == PLACED:
                break
            run.step(3 / total)
        assert stream.state[0, first] == PLACED
        run.step(5 / total)
        disturb()
        run.step(1, success=True)
        assert events("handling") == [("bag_2", 0), ("bag_2", 1), ("bag_1", 0), ("bag_2", 2)]
        assert events("placement") == [("bag_1", 0), ("bag_2", 0)]
        return
    run.step((extra + 3) / total)
    run.step((extra + 4) / total)
    accept(first)
    run.step(5 / total if headline else (extra + 6) / total)
    assert ("bag_1", 2) in events("handling")
    assert (("bag_2", 2) in events("handling")) is (not headline)
    assert stream.bags_placed_in_order().item() == 2
    if headline:
        disturb()
    else:
        accept(third)
    run.step(1, success=True)
    failure = run.cfg.failures["stream_failed"]
    assert not failure.func(env, **failure.params).item()
    assert stream.succeeded().item() is (not headline)


@pytest.mark.parametrize("finish", [False, True], ids=["second_parcel_dropped", "all_delivered"])
def test_l4_active_parcels_from_the_plate_to_the_judging_line(finish):
    cfg = l4.DexBenchLogisticsE2L4EnvironmentCfg(task="deliver_parcels_barcode_up", l4_sequence="eval_00", l4_rotation_draw="id")
    task = l4.DexBenchLogisticsE2L4Environment()._build_task(cfg)
    env = _Env(_Scene([p.entity_name for p in task.parcels]))
    rest = torch.tensor([[-.05, -.03, 0.], [.05, -.03, 0.], [0., .03, .005], [0., 0., .025]])
    for p in task.parcels:
        env.scene[p.entity_name].template = SimpleNamespace(rest=rest)
    term = relay_parcels(task.get_events_cfg().relay, env)
    env.event_manager = SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=term))

    def place(parcel, leading_x, bottom_z, face):
        asset = env.scene[parcel.entity_name]
        rot = torch.tensor(layout.put_down_candidates(parcel.name, face)[0], dtype=torch.float32)
        quat = quat_from_matrix(rot)
        local = rest if parcel.is_polybag else term.box_corners[parcel.entity_name]
        rotated = quat_apply(quat.expand(len(local), 4), local)
        origin = torch.tensor([leading_x - rotated[:, 0].max(), .8, bottom_z - rotated[:, 2].min()])
        if parcel.is_polybag:
            asset.data.particle_pos_w = SimpleNamespace(torch=(rotated + origin)[None])
        else:
            asset.data.root_pose_w = wp.from_torch(torch.cat((origin, quat))[None])

    def advance(t):
        geometry = zip(*(term._geometry(env, p)[:4] for p in task.parcels))
        term.relay.advance(torch.tensor([t]), *(torch.stack(values, dim=1) for values in geometry))

    run = ProgressEpisode(task, env)
    belt = layout.L4_BELT_TOP_Z_M
    for p in task.parcels:
        place(p, 4., belt + .10, "up")
    run.step(0)
    now = 0.
    for i, p in enumerate(task.parcels):
        place(p, 3.12, layout.L4_PLATE_TOP_Z_M, "down")
        advance(now)
        run.step(3 * i / 15)
        place(p, 3.5, layout.L4_PLATE_TOP_Z_M, "down")
        run.step((3 * i + 1) / 15)
        if i == 1 and not finish:
            place(p, 4., .3, "up")
            advance(now + .1)
            run.step(4 / 15)
            run.failed("parcel_failed")
            last = run.tracker.get_events()[0][-1]
            assert (last.criteria_name, last.sequence_name, last.predicate_index) == ("parcel_1", "handling", 0)
            return
        place(p, 4., belt, "down")
        run.step((3 * i + 1) / 15)
        arrival_x = 4.200 if i == 0 else 4.11
        last_parcel = i == len(task.parcels) - 1
        place(p, arrival_x, belt, "down" if last_parcel else "up")
        run.step((3 * i + (1 if last_parcel else 2)) / 15)
        advance(now + .1)
        now += .1 + layout.JUDGE_DWELL_S
        place(p, arrival_x + .045, belt, "up")
        advance(now)
        run.step((3 * i + 3) / 15, success=last_parcel)
        if last_parcel:
            events = [(e.sequence_name, e.predicate_index) for e in run.tracker.get_events()[0]
                      if e.criteria_name == f"parcel_{i}"]
            assert events == [("handling", 0), ("placement", 0)]
        now += layout.SEQUENCE_INTERVAL_S
