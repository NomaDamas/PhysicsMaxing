# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Carry two fresh H2 trajectories through the episode recorder, HTML report and benchmark scorer."""

import copy
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("isaaclab.sim", exc_type=ImportError)
pytest.importorskip("isaaclab_arena")

from isaaclab.envs.mdp import time_out  # noqa: E402
from isaaclab.managers import TerminationManager, TerminationTermCfg  # noqa: E402
from isaaclab_arena.evaluation.arena_experiment_result import ArenaExperimentResult  # noqa: E402
from isaaclab_arena.progress_tracking.progress_tracker import ProgressTrackingRecorder, ProgressTrackingRecorderCfg  # noqa: E402
from isaaclab_arena.progress_tracking.task_progress_cfg import TaskProgressCfg  # noqa: E402
from isaaclab_arena.recording.common_terms import CoreEpisodeRecorderTermCfg  # noqa: E402
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderManager, EpisodeRecorderTermCfg  # noqa: E402
from isaaclab_arena.recording.progress_terms import ProgressEpisodeRecorderTermCfg  # noqa: E402
from isaaclab_arena.tasks.terminations import task_success_from_progress  # noqa: E402
from isaaclab_arena.visualization.report import build_report  # noqa: E402
from isaaclab_newton.physics import NewtonCfg  # noqa: E402
from test_benchmark_scoring import MANIFEST, _ran_as_declared, _scorer  # noqa: E402
from test_hotel_live_progress import pour_episode  # noqa: E402

from dexbench_arena.benchmark import Refusal  # noqa: E402
from dexbench_arena.environments.manipulation import e4_hotel_fb_pour_environment as h2  # noqa: E402
from dexbench_arena.environments.manipulation.scene_environment_base import (  # noqa: E402
    environment_cfg_snapshot, record_environment_cfg, record_task_object, record_terminated_by,
)
from dexbench_arena.evaluation.evaluation_signature import (  # noqa: E402
    record_evaluation_settings, stamp_policy_settings, task_success_criteria,
)
from dexbench_arena.evaluation.replay_guards import read_episode_records  # noqa: E402
from dexbench_arena.tasks.task_termination import task_termination_cfg  # noqa: E402


def _progress_cfg(terms):
    return TaskProgressCfg(terms.success, terms.subtasks_are_sequential, terms.desired_subtask_success_state)


def test_thirty_ml_timeout_report_and_headline_scoring(tmp_path):
    scorer = _scorer()
    manifest = copy.deepcopy(MANIFEST)
    entry = manifest["tasks"]["h2"]
    cell = entry["cells"]["train"]
    entry["cells"] = {"train": cell}
    row = cell["rows"]["idealisk"]
    cell["rows"] = {"idealisk": {**row, "rows": 1}}
    entry["models"] = {m: entry["models"][m] for m in ("gr00t", "cosmos")}
    factory = h2.DexBenchHotelFBE4PourEnvironment()
    cfg = h2.DexBenchHotelFBE4PourEnvironmentCfg(**cell["declared"], **row["environment"])
    obj = factory.task_object(cfg)
    results = []
    for model in entry["models"]:
        run, jug, water = pour_episode(cfg)
        run.step(0)
        jug.place((0., 0., .84))
        run.step(.25)
        water.last.update(target_ml=30., source_ml=70.)
        run.step(.5)
        finish = model == "cosmos"
        if finish:
            water.last.update(target_ml=90., source_ml=10.)
            run.step(1, success=True, steps=300)
        else:
            run.timeout(.5)

        env = run.env
        terms = SimpleNamespace(**run.cfg.failures, success=TerminationTermCfg(func=task_success_from_progress),
                                time_out=TerminationTermCfg(func=time_out, time_out=True))
        env.cfg = SimpleNamespace(seed=row["seed"], sim=SimpleNamespace(physics=NewtonCfg(), dt=1 / 240),
                                  decimation=4, terminations=terms, task_progress=_progress_cfg(run.cfg),
                                  episode_length_s=run.cfg.timeout_s)
        env.sim = SimpleNamespace(is_playing=lambda: True)
        env.extras, env.progress_tracker = {}, run.tracker
        env.update_task_progress = lambda: None
        env.get_language_instruction = lambda: "Pour the water into the glass."
        env.variation_replay_scheduler = SimpleNamespace(source_record_index_for_env=lambda _: 0)
        env.termination_manager = TerminationManager(terms, env)
        env.termination_manager.compute()
        stamp_policy_settings(env, _ran_as_declared(cell, "idealisk", model)["evaluation_settings"]["policy"])
        ProgressTrackingRecorder(ProgressTrackingRecorderCfg(), env).record_post_step()
        recorder = EpisodeRecorderManager(SimpleNamespace(
            core=CoreEpisodeRecorderTermCfg(), progress=ProgressEpisodeRecorderTermCfg(),
            environment_cfg=EpisodeRecorderTermCfg(func=record_environment_cfg,
                                                  params={"environment_cfg": environment_cfg_snapshot(cfg)}),
            task_object=EpisodeRecorderTermCfg(func=record_task_object, params={"task_object": obj}),
            evaluation_settings=EpisodeRecorderTermCfg(func=record_evaluation_settings),
            terminated_by=EpisodeRecorderTermCfg(func=record_terminated_by),
        ), env)
        directory = tmp_path / model
        arena = directory / "arena"
        jsonl = arena / "idealisk" / "episode_results_rebuild0.jsonl"
        recorder.set_job_name("idealisk")
        recorder.set_output_path(jsonl)
        recorder.record_pre_reset([0])
        [(_, episode)] = read_episode_records(jsonl)
        assert episode["success"] is episode["progress"]["all_complete"] is finish
        assert episode["terminated_by"] == (["success"] if finish else ["time_out"])
        assert episode["progress"]["overall_score"] == (1. if finish else .5)
        metadata = dict(environment={"name": factory.name, "definition": factory.name},
                        policy_variant=model, status="completed")
        ArenaExperimentResult(arena, {"idealisk": metadata}).write()
        if not finish:
            events = episode["progress"]["events"]
            assert [(e["step"], e["predicate_index"]) for e in events] == [(2, 0), (3, 1)]
            assert all(e["criteria_name"] == "lift_and_pour" for e in events)
            assert build_report(arena).is_file()
            page = (arena / "report/job_idealisk.html").read_text()
            assert "progress 50%" in page and "time_out" in page
            assert "0 successes" in page
        (directory / "run_manifest.json").write_text(json.dumps(dict(
            version=1, task="h2", section="headline", cell="train", model=model, arena_output="arena",
            checkpoint=f"test-{model}",
        )))
        results.append(("train", directory))

    sources = {row["path"]: [{"task_object": obj}]}
    episodes = scorer.collect(manifest, "h2", results)
    report = scorer.score(manifest, "h2", episodes, sources, version="v1-plus")
    assert report["status"] == "complete"
    for model, k in (("gr00t", 0), ("cosmos", 1)):
        score = report["models"][model]["cells"]["train"]
        assert (score["k"], score["n"]) == (k, 1)

    task = factory._build_task(cfg)
    binary = task_termination_cfg(task.episode_length_s, task.termination_cfg)
    settings = episodes["train"]["gr00t"][0]["evaluation_settings"]
    settings["success_criteria"] = task_success_criteria(SimpleNamespace(task_progress=_progress_cfg(binary)))
    with pytest.raises(Refusal, match="different evaluation settings"):
        scorer.score(manifest, "h2", episodes, sources, version="v1-plus")
