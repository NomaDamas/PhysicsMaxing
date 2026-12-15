# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Fresh pick and pack episodes using the factory's fruit geometry and a Newton paper stack."""

import json
import math

import pytest

pytest.importorskip("isaaclab.sim", exc_type=ImportError)
pytest.importorskip("isaaclab_arena")

from test_progress_chains import ProgressEpisode, _Env, _Scene, _proxy  # noqa: E402

from dexbench_arena.deformables.pack_invoice_setup import (  # noqa: E402
    PackInvoiceSidecarCfg, get_pack_invoice_sidecar_cfg_override, set_pack_invoice_sidecar_cfg_override,
)
from dexbench_arena.deformables.paper_stack import (  # noqa: E402
    OpenBoxCfg, PaperStackVBD, PaperStackVBDCfg, StackSiteCfg, get_active_paper_stack, set_active_paper_stack,
)
from dexbench_arena.environments.manipulation import e1_retail_environment as e1  # noqa: E402
from dexbench_arena.environments.manipulation import e2_logistics_environment as e2  # noqa: E402
from dexbench_arena.tasks.r1_clutter import make_recipe  # noqa: E402
from dexbench_arena.variations.pack_invoice_station_variation import PaperPileListener  # noqa: E402


@pytest.mark.parametrize("finish", [False, True], ids=["other_fruit_lost", "success"])
def test_r1_requested_fruit_leaves_the_tray_and_reaches_the_basket(tmp_path, finish):
    recipe = make_recipe("plum_pile", count=5, exact=True)
    path = tmp_path / "plums.json"
    path.write_text(json.dumps({**recipe, "status": "settled"}))
    cfg = e1.DexBenchRetailStoreE1EnvironmentCfg(task="pick_fruit_from_display", scene_layout="fc_260821",
                                                  anchor="Fruit", r1_target_sku="plum_pile", r1_clutter_file=str(path))
    task = e1.DexBenchRetailStoreE1Environment()._build_task(cfg)
    env = _Env(_Scene([obj["name"] for obj in task.objects]))
    params = task.termination_cfg.success.params
    source, basket = (params["rules"][key] for key in ("source_bounds", "basket_bounds"))
    tray = [(lo + hi) / 2 for lo, hi in zip(*source)]
    bx, by, _ = [(lo + hi) / 2 for lo, hi in zip(*basket)]

    def place(obj, center, moving=False, inverted=False):
        entity = env.scene[obj["name"]]
        dx, dy, dz = obj["center_local"]
        sign = -1 if inverted else 1
        entity.place((center[0] - dx, center[1] - sign * dy, center[2] - sign * dz),
                     (1., 0., 0., 0.) if inverted else (0., 0., 0., 1.))
        if moving:
            entity.data.root_lin_vel_w = _proxy([.5, 0., 0.])

    for obj in task.objects:
        place(obj, tray)
    pick = task.objects[-1]
    run = ProgressEpisode(task, env)
    run.step(0)
    place(pick, tray, inverted=True)
    run.step(0)
    place(pick, [*tray[:2], tray[2] + .03], moving=True)
    run.step(1 / 3)
    place(pick, tray)
    other = task.objects[0]
    place(other, [bx, by, tray[2]], moving=True)
    run.step(1 / 3)
    place(other, tray)
    place(pick, [bx, by, basket[1][2] + .1], moving=True)
    run.step(2 / 3)
    assert run.events()[-1] == (pick["name"], 1)
    if not finish:
        place(task.objects[0], [*tray[:2], 0.])
        run.step(2 / 3)
        run.failed("fruit_lost")
        return
    place(pick, tray)
    place(other, [bx, by, basket[0][2] + other["half_extents"][2]])
    run.step(1, success=True, steps=math.ceil(params["hold_time_s"] / env.step_dt))
    assert (other["name"] + "_accepted", 0) in run.events()
    assert (pick["name"], 2) not in run.events()


@pytest.mark.parametrize("finish", [False, True], ids=["sheet_dropped", "success"])
def test_l3_sheet_from_the_higher_pile_over_the_drawn_box(finish):
    factory = e2.DexBenchLogisticsCenterE2Environment()
    factory._paper_pile_listener = PaperPileListener()
    task = factory._build_task(e2.DexBenchLogisticsCenterE2EnvironmentCfg(task="pack_invoice"))
    box = OpenBoxCfg(center_xy=(5., 3.), floor_z=1., interior_half_x=.20, interior_half_y=.12,
                     interior_depth=.2, yaw_rad=math.pi / 2)
    sites = (StackSiteCfg(center_xy=(4., 2.), base_z=.8, num_sheets=2),
             StackSiteCfg(center_xy=(4., 3.), base_z=1.15, num_sheets=1))
    stack = PaperStackVBD(PaperStackVBDCfg(sites=sites, resolution=(2, 3)), box=box, device="cpu")
    stack.reset_offset_z = .06
    stack.reset()
    previous = get_active_paper_stack()
    previous_cfg = get_pack_invoice_sidecar_cfg_override()
    try:
        set_pack_invoice_sidecar_cfg_override(PackInvoiceSidecarCfg(paper_cfg_overrides={"sites": sites}))
        set_active_paper_stack(stack)
        run = ProgressEpisode(task, _Env(_Scene([])))
        run.step(0)
        stack.move_sheet_to(0, (4., 2., .96))
        run.step(1 / 3)
        stack.move_sheet_to(2, (5., 3.16, 1.219))
        run.step(1 / 3)
        stack.move_sheet_to(2, (4., 3., 1.30))
        run.step(1 / 3)
        stack.move_sheet_to(2, (5.16, 3., 1.30))
        run.step(1 / 3)
        stack.move_sheet_to(2, (5., 3.16, 1.30))
        run.step(2 / 3)
        assert run.events()[-1] == ("sheet_2", 1)
        if not finish:
            stack.move_sheet_to(2, (4., 3., .6))
            run.step(2 / 3)
            run.failed("sheet_dropped")
            return
        stack.move_sheet_to(1, (5., 3., box.floor_z + .01))
        run.step(1, success=True)
        assert ("sheet_1_accepted", 0) in run.events()
        assert ("sheet_2", 2) not in run.events()
    finally:
        set_active_paper_stack(previous)
        set_pack_invoice_sidecar_cfg_override(previous_cfg)
