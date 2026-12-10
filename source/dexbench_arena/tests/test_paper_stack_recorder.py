# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""The pack-invoice paper's sheets reach a recording in their own group, outside the scene's state tree."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")
pytest.importorskip("isaaclab.managers", exc_type=ImportError)
pytest.importorskip("isaaclab_arena", reason="the paper stack imports isaaclab_arena's yaw helper")
pytest.importorskip("newton", reason="the paper is a Newton VBD cloth")

from isaaclab.managers import DatasetExportMode, RecorderManager, RecorderManagerBaseCfg  # noqa: E402

from dexbench_arena.deformables.paper_stack import (  # noqa: E402
    OpenBoxCfg,
    PaperStackVBD,
    PaperStackVBDCfg,
    StackSiteCfg,
    set_active_paper_stack,
)
from dexbench_arena.deformables.paper_stack_recorder import PaperSheetStatesRecorderCfg  # noqa: E402


def test_each_sheet_is_recorded_in_its_own_group_per_step_with_its_initial_state_and_surface(tmp_path):
    stack = PaperStackVBD(
        PaperStackVBDCfg(sites=(StackSiteCfg(center_xy=(4.5, 3.5), base_z=1.0, num_sheets=2),
                                StackSiteCfg(center_xy=(4.0, 3.5), base_z=1.25, num_sheets=1)), resolution=(2, 3)),
        box=OpenBoxCfg(center_xy=(5.0, 3.5), floor_z=1.0, interior_half_x=0.2, interior_half_y=0.15, interior_depth=0.2),
        device="cpu",
    )
    origin = torch.tensor([1.0, -2.0, 0.5])
    env = NS(num_envs=1, device="cpu", scene=NS(env_origins=origin[None]), sim=NS(is_playing=lambda: True),
             cfg=NS(env_name="stub", decimation=1, sim=NS(dt=1 / 60, render_interval=1), scene=NS(num_envs=1)))
    cfg = RecorderManagerBaseCfg(dataset_export_dir_path=str(tmp_path), dataset_filename="eval",
                                 dataset_export_mode=DatasetExportMode.EXPORT_ALL)
    cfg.record_paper_sheet_states = PaperSheetStatesRecorderCfg()
    manager = env.recorder_manager = RecorderManager(cfg, env)
    rest = stack.state_0.particle_q.numpy().copy()
    try:
        set_active_paper_stack(None)
        manager.record_post_reset([0])
        set_active_paper_stack(stack)
        lifted = []
        for step in range(3):
            manager.record_pre_step()
            q = rest + np.array([0.0, 0.0, 0.01 * (step + 1)], dtype=np.float32)
            stack.state_0.particle_q.assign(q)
            lifted.append(q)
            manager.record_post_step()
        manager.export_episodes([0])
        manager.record_post_reset([0])
        manager.record_pre_step()
        manager.record_post_step()
        manager.reset([0])
        stack.box = replace(stack.box, center_xy=(4.75, 3.0), floor_z=1.125, yaw_rad=.5)
        stack.reset_offset_z = .0625
        stack.reset()
        retry = stack.state_0.particle_q.numpy().copy()
        manager.record_post_reset([0])
        manager.record_pre_step()
        manager.record_post_step()
        manager.export_episodes([0])
    finally:
        set_active_paper_stack(None)
        manager.close()

    n = stack.particles_per_sheet
    with h5py.File(tmp_path / "eval.hdf5", "r") as recording:
        for name, steps, initial_q, xy, floor, yaw, offset in (
            ("demo_0", lifted, rest, [4., 5.5], .5, 0., 0.),
            ("demo_1", [retry], retry, [3.75, 5.], .625, .5, .0625),
        ):
            demo = recording[f"data/{name}"]
            station = demo["paper_sheets/station"]
            expected_station = dict(box_center_xy=[xy], box_yaw_rad=[yaw], box_floor_z=[floor],
                                    box_interior_half_xy=[[.2, .15]], box_interior_depth=[.2],
                                    pile_base_z=[[.5, .5, .75]], pile_num_sheets=[[2, 2, 1]], pile_offset_z=[offset],
                                    drop_gap_m=[stack.cfg.drop_gap_m], sheet_spacing_m=[stack.cfg.sheet_spacing_m])
            for key, expected in expected_station.items():
                assert station[key].dtype == (np.int32 if key == "pile_num_sheets" else np.float64)
                np.testing.assert_array_equal(station[key][:], expected)
            for i in range(stack.num_sheets):
                state = demo[f"paper_sheets/states/invoice_sheet_{i}"]
                initial = demo[f"paper_sheets/initial_state/invoice_sheet_{i}"]
                expected = np.stack([q[i * n:(i + 1) * n] for q in steps]) - origin.numpy()
                np.testing.assert_allclose(state["nodal_position"][:], expected, atol=1e-6)
                assert state["nodal_velocity"].shape == (len(steps), n, 3)
                np.testing.assert_allclose(initial["nodal_position"][:],
                                           initial_q[None, i * n:(i + 1) * n] - origin.numpy(), atol=1e-6)
                np.testing.assert_array_equal(initial["triangles"][0], stack.sheet_triangles(i))
                np.testing.assert_array_equal(initial["grid_resolution"][:], [[2, 3]])
            assert initial["triangles"].shape == (1, 12, 3) and n == 12
            assert set(np.unique(initial["triangles"][:])) == set(range(n))
            assert "states" not in demo and "initial_state" not in demo
