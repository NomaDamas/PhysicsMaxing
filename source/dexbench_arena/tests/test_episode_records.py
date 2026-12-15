# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""A recording session's episode records: Arena's JSONL, one row per take, with the string draws."""

import json
from types import SimpleNamespace

import pytest

h5py = pytest.importorskip("h5py")
torch = pytest.importorskip("torch")
pytest.importorskip("isaaclab_arena.recording.episode_recorder_manager", reason="needs IsaacLab-Arena on the path")

from isaaclab.envs.mdp.recorders.recorders_cfg import PreStepActionsRecorderCfg
from isaaclab.managers import DatasetExportMode, RecorderManager, RecorderManagerBaseCfg
from isaaclab.utils.datasets import HDF5DatasetFileHandler
from isaaclab_arena.recording.common_terms import (  # noqa: E402
    CoreEpisodeRecorderTermCfg,
    VariationEpisodeRecorderTermCfg,
)
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderManager, EpisodeRecorderTermCfg  # noqa: E402
from isaaclab_arena.utils.configclass import make_configclass  # noqa: E402
from isaaclab_arena.variations.variation_recorder import VariationRecorder  # noqa: E402

from dexbench_arena import script_launcher
from dexbench_arena.recording.rerecord_metadata import with_teleop_episode_results
from dexbench_arena.layouts.db_r2_layout import (  # noqa: E402
    fc_260821_r2_stocking,
)
from dexbench_arena.environments.manipulation.scene_environment_base import (  # noqa: E402
    record_exported_demo,
    record_terminated_by,
)
from dexbench_arena.variations.collection_rows import (
    DATASET_METADATA_KEY, CollectionRows, RowHoldingReplayScheduler, install_collection_recording,
)
from isaaclab_arena.variations.recorded_variation_samples import load_rebuild_variation_record
from dexbench_arena.variations.db_r2_lane_variation import R2LaneVariation  # noqa: E402


class _Env:
    """The parts of an Arena env the episode recorder's terms and the record_demos hook read."""

    num_envs = 1
    device = "cpu"

    def __init__(self, variation_recorder, dataset_dir="."):
        recorders = SimpleNamespace(dataset_export_dir_path=str(dataset_dir), dataset_filename="session_001")
        self.cfg = SimpleNamespace(seed=7, recorders=recorders)
        self.cfg.get_ep_meta = dict
        self.sim = SimpleNamespace(is_playing=lambda: True)
        self.termination_manager = SimpleNamespace(active_terms=["success"], get_term=lambda name: torch.tensor([False]))
        self.variation_recorder = variation_recorder
        self.variation_replay_scheduler = None
        self.episode_length_buf = torch.zeros(1, dtype=torch.long)
        self.episode = 0

    def get_episode_index(self, env_id):
        return self.episode

    def get_language_instruction(self):
        return "retrieve the drink"

    def close(self):
        self.closed = getattr(self, "closed", 0) + 1


def test_a_session_writes_one_row_per_take_with_its_string_draw(tmp_path):
    variation = R2LaneVariation(fc_260821_r2_stocking(lane_draw=[5, 6]), "r2_target_drink")
    recorder = VariationRecorder()
    recorder.attach({"r2_target_drink": [variation]})
    env = _Env(recorder, tmp_path)
    recorder.bind_env(env)
    cfg = make_configclass("EpisodeRecorderManagerCfg", [
        ("core", EpisodeRecorderTermCfg, CoreEpisodeRecorderTermCfg()),
        ("variations", EpisodeRecorderTermCfg, VariationEpisodeRecorderTermCfg()),
    ])()
    with_teleop_episode_results(HDF5DatasetFileHandler, cfg)
    env.episode_recorder = EpisodeRecorderManager(cfg, env)

    script_launcher._write_episode_records_of_recording(env)
    path = tmp_path / "session_001.episodes.jsonl"

    drawn = []
    for length in (12, 30):
        drawn += variation.sampler.sample(num_samples=1, choices=variation.plan.labels, env_ids=torch.tensor([0]))
        env.episode_length_buf[0] = length
        if length == 12:
            env.episode_recorder.record_pre_reset([0])
            env.episode += 1
    env.close()
    env.close()

    assert env.closed == 2
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["episode_in_env"] for row in rows] == [0, 1]
    assert [row["episode_length"] for row in rows] == [12, 30]
    assert [row["variations"]["r2_target_drink.lane"] for row in rows] == list(drawn)
    assert all(isinstance(label, str) for label in drawn)
    assert {row["job_name"] for row in rows} == {"record_demos"}
    assert {row["success"] for row in rows} == {None}


def test_mixed_recording_verdicts_match_the_reopened_hdf5(tmp_path):
    env = _Env(None, tmp_path)
    terms = make_configclass("EpisodeRecorderManagerCfg", [
        ("core", EpisodeRecorderTermCfg, CoreEpisodeRecorderTermCfg()),
        ("exported_demo", EpisodeRecorderTermCfg, EpisodeRecorderTermCfg(func=record_exported_demo)),
    ])()
    cfg = RecorderManagerBaseCfg(dataset_export_dir_path=str(tmp_path), dataset_filename="session_001",
                                 dataset_export_mode=DatasetExportMode.EXPORT_SUCCEEDED_ONLY,
                                 dataset_file_handler_class_type=with_teleop_episode_results(HDF5DatasetFileHandler, terms))
    cfg.actions = PreStepActionsRecorderCfg()
    env.recorder_manager = recorder = RecorderManager(cfg, env)
    rows_file = tmp_path / "starts.jsonl"
    rows_file.write_text(json.dumps({"episode_in_env": 0, "seed": 8101, "variations": {"position": [0.0]}}) + "\n")
    scheduler = RowHoldingReplayScheduler(load_rebuild_variation_record(rows_file, build_time_variation_keys=set()),
                                          CollectionRows.read(rows_file))
    scheduler.assign_new_episodes([0])
    assert install_collection_recording(env, scheduler)
    env.episode_recorder = EpisodeRecorderManager(terms, env)
    script_launcher._write_episode_records_of_recording(env)

    def finish_row():
        env.episode_recorder.record_pre_reset([0])
        env.episode += 1

    recorder.add_to_episodes("actions", torch.tensor([[1.0]]))
    recorder.reset([0])
    finish_row()
    script_launcher._patch_recorder_reset_for_export(env)
    recorder.add_to_episodes("actions", torch.tensor([[2.0]]))
    recorder.reset([0])
    finish_row()
    recorder.add_to_episodes("actions", torch.tensor([[3.0]]))
    recorder.record_pre_reset([0], force_export_or_skip=False)
    recorder.set_success_to_episodes([0], torch.tensor([True]))
    recorder.export_episodes([0])
    env.close()
    recorder.close()

    rows = [json.loads(line) for line in (tmp_path / "session_001.episodes.jsonl").read_text().splitlines()]
    assert [(row["exported_demo"], row["success"]) for row in rows] == [
        (None, None), ("demo_0", False), ("demo_1", True),
    ]
    with h5py.File(tmp_path / "session_001.hdf5", "r") as recording:
        assert set(recording["data"]) == {"demo_0", "demo_1"}
        for row, action in zip(rows[1:], (2, 3), strict=True):
            demo = recording["data"][row["exported_demo"]]
            assert bool(demo.attrs["success"]) is row["success"]
            assert demo["actions"][0, 0] == action
        assert recording["data/demo_0"].attrs["operator_reset"]
        metadata = json.loads(recording["data"].attrs["env_args"])
        assert metadata[DATASET_METADATA_KEY]["demo_rows"] == scheduler.kept == {"demo_1": 0}
    assert record_exported_demo(_Env(None), 0) == {}
    assert CoreEpisodeRecorderTermCfg().func(env, 0)["success"] is False


def test_each_row_names_the_terms_that_ended_its_episode():
    """Env 0 ran to its cap, env 1 dropped a sheet, env 2 is still running: each row names only its own terms."""
    terms = {"time_out": torch.tensor([True, False, False]), "sheet_dropped": torch.tensor([False, True, False])}
    env = SimpleNamespace(termination_manager=SimpleNamespace(active_terms=list(terms), get_term=terms.__getitem__))
    assert [record_terminated_by(env, env_id) for env_id in (0, 1, 2)] == [
        {"terminated_by": ["time_out"]}, {"terminated_by": ["sheet_dropped"]}, {"terminated_by": []}]
