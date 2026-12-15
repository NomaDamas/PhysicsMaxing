# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Read H2 water and H3 link samples back from Arena's per-episode HDF5 writer."""

from contextlib import closing
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")
pytest.importorskip("isaaclab.managers", exc_type=ImportError)
pytest.importorskip("isaaclab_arena")
pytest.importorskip("newton", reason="the pour task imports the Newton water sidecar")

from isaaclab.envs.mdp.recorders.recorders_cfg import (  # noqa: E402
    InitialStateRecorderCfg,
    PostStepStatesRecorderCfg,
    PreStepActionsRecorderCfg,
    PreStepFlatPolicyObservationsRecorderCfg,
)
from isaaclab.managers import DatasetExportMode, RecorderManagerBaseCfg  # noqa: E402
from isaaclab_arena.recording.arena_recorder_manager import ArenaRecorderManager  # noqa: E402

from dexbench_arena.tasks.extract_utensil import RobotLinksRecorderCfg  # noqa: E402
from dexbench_arena.tasks.lift_and_pour import GobletVolumeRecorderCfg, PourWaterRecorderCfg  # noqa: E402


def _recording(tmp_path, env, **terms):
    env.device, env.num_envs = "cpu", 1
    env.active_episode_mask, env.reset_env_ids = torch.tensor([True]), torch.tensor([0])
    env.sim = NS(is_playing=lambda: True)
    env.cfg = NS(env_name="test", decimation=1, sim=NS(dt=1 / 60, render_interval=1), scene=NS(num_envs=1))
    env.action_manager = NS(action=torch.zeros(1, 1))
    cfg = RecorderManagerBaseCfg(dataset_export_dir_path=str(tmp_path), dataset_filename="eval",
                                 dataset_export_mode=DatasetExportMode.EXPORT_ALL)
    cfg.record_actions = PreStepActionsRecorderCfg()
    for name, term in terms.items():
        setattr(cfg, name, term)
    env.recorder_manager = ArenaRecorderManager(cfg, env)
    return closing(env.recorder_manager)


def test_pour_history_uses_the_steps_measurement_and_starts_over_on_retry(tmp_path):
    water = NS(last={}, failure=None)
    measurements = iter([(99., 9., "water_spilled"), (9.9999999, .125, None), (92., 5.25, "water_spilled"),
                         (7., 0., None)])

    def measure():
        ml, spill, water.failure = next(measurements)
        water.last = {"target_ml": ml, "spilled_ml": spill}

    env = NS(dexbench_pour_water=water, update_task_progress=measure)
    with _recording(tmp_path, env, volume=GobletVolumeRecorderCfg(), water=PourWaterRecorderCfg()) as manager:
        manager.record_pre_step()
        manager.record_post_step()
        for steps in (2, 1):
            manager.reset([0])
            manager.record_post_reset([0])
            for _ in range(steps):
                manager.record_pre_step()
                manager.record_post_step()
            manager.record_pre_reset([0], force_export_or_skip=True)
        del env.dexbench_pour_water
        env.update_task_progress = lambda: None
        manager.record_pre_step()
        manager.record_post_step()
        manager.record_pre_reset([0], force_export_or_skip=True)

    with h5py.File(tmp_path / "eval.hdf5", "r") as handle:
        for name, volumes, spills, failed in (("demo_0", [9.9999999, 92.], [.125, 5.25], [False, True]),
                                               ("demo_1", [7.], [0.], [False])):
            demo = handle[f"data/{name}"]
            assert demo.attrs["num_samples"] == len(volumes)
            for key, expected, dtype in (("goblet_ml", volumes, np.float64), ("spilled_ml", spills, np.float64),
                                         ("failed", failed, np.bool_)):
                dataset = demo[f"pour_water/{key}"]
                assert dataset.dtype == dtype
                np.testing.assert_array_equal(dataset[:], expected)
            np.testing.assert_array_equal(demo["goblet_ml"][:], [volumes[-1]])
        assert "pour_water" not in handle["data/demo_2"]
        np.testing.assert_array_equal(handle["data/demo_2/goblet_ml"][:], [0.])


def test_link_samples_follow_the_scene_through_the_terminal_step(tmp_path):
    class Scene(dict):
        env_origins = torch.tensor([[1., -2., .5]])
        fork_pose = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]])

        def get_state(self, *, is_relative):
            assert is_relative
            return {"rigid_object": {"fork": {"root_pose": self.fork_pose}}}

    scene = Scene()
    points = torch.tensor([[[1., 2., 3.], [4., 5., 6.]]])
    world = points + scene.env_origins[:, None]
    scene["robot"] = NS(body_names=["hand", "support"], data=NS(body_pos_w=world))
    env = NS(scene=scene, update_task_progress=lambda: None)
    with _recording(
        tmp_path, env, initial=InitialStateRecorderCfg(), states=PostStepStatesRecorderCfg(),
        obs=PreStepFlatPolicyObservationsRecorderCfg(), links=RobotLinksRecorderCfg(reference_body="support"),
    ) as manager:
        for steps in (2, 1):
            manager.reset([0])
            world.copy_(points + scene.env_origins[:, None])
            scene.fork_pose[0, 0] = 0.
            manager.record_post_reset([0])
            for step in range(1, steps + 1):
                env.obs_buf = {"policy": {"wrist": world[:, 1] - scene.env_origins}}
                manager.record_pre_step()
                world.add_(1.)
                scene.fork_pose[0, 0] = step
                manager.record_post_step()
            manager.record_pre_reset([0], force_export_or_skip=True)

    with h5py.File(tmp_path / "eval.hdf5", "r") as handle:
        for name, count in (("demo_0", 2), ("demo_1", 1)):
            demo = handle[f"data/{name}"]
            assert demo.attrs["num_samples"] == count
            steps = np.arange(1, count + 1)
            links = points.numpy() + steps[:, None, None]
            for key, expected in (("body_pos", links), ("reference_pos", links[:, 1])):
                dataset = demo[f"robot_links/{key}"]
                assert dataset.dtype == np.float32
                np.testing.assert_array_equal(dataset[:], expected)
            np.testing.assert_array_equal(demo["obs/wrist"][:], links[:, 1] - 1.)
            for key, rows in (("initial_state", [0]), ("states", steps)):
                assert set(demo[key]) == {"rigid_object"}
                poses = demo[f"{key}/rigid_object/fork/root_pose"]
                assert poses.shape == (len(rows), 7)
                np.testing.assert_array_equal(poses[:, 0], rows)
