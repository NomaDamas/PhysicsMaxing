"""Exercise the submission switch with a Kit-free upstream loader stub."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from dexbench_arena.assets import snapshot
from dexbench_arena.benchmark.models import MODELS_BY_KEY
from dexbench_arena.benchmark.protocol import GA_POLICY_EXECUTION

ROOT = Path(__file__).resolve().parents[3]


def load_model_run(monkeypatch, name):
    loader = ModuleType("isaaclab_arena.evaluation.arena_experiment_config_loader")
    loader.load_arena_experiment_from_config_file = lambda *args, **kwargs: None
    environments = ModuleType("dexbench_arena.environments")
    scene = ModuleType("dexbench_arena.environments.manipulation.scene_environment_base")
    scene.environment_cfg_snapshot = lambda cfg: cfg
    for module_name, module in ((loader.__name__, loader), (environments.__name__, environments), (scene.__name__, scene)):
        monkeypatch.setitem(sys.modules, module_name, module)
    path = ROOT / "source/dexbench_arena/dexbench_arena/benchmark/model_run.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_submission_adds_native_trajectory_recording_and_refuses_opt_out(monkeypatch):
    module = load_model_run(monkeypatch, "submission_config_under_test")
    baseline = {"policy_type": "zero_action"}
    source = {"runs": {"test": {"policy": baseline, "environment": {}, "environment_builder": {"seed": 42}}}}
    model = MODELS_BY_KEY["gr00t"]
    kwargs = dict(record_dataset=True, execution=GA_POLICY_EXECUTION)
    ordinary = module.compose(source, model, model.policy, baseline, **kwargs)
    submitted = module.compose(source, model, model.policy, baseline, submission=True, **kwargs)
    assert submitted["runs"]["test"]["environment_builder"].pop("record_trajectories") is True
    assert submitted == ordinary
    assert source["runs"]["test"]["environment"] == {}
    with pytest.raises(ValueError, match="requires record_dataset"):
        module.compose(source, model, model.policy, baseline, submission=True)
    with pytest.raises(ValueError, match="requires a cell"):
        module.prepare("m1", "train", "gr00t", "unused", manifest_path="unused", configs="unused",
                       checkpoint="weights", record_camera_video=False, submission=True)

    monkeypatch.setitem(sys.modules, "dexbench_arena.benchmark.model_run", module)
    runner_spec = importlib.util.spec_from_file_location("submission_runner_under_test", ROOT / "scripts/evaluation/run_benchmark_cell.py")
    runner = importlib.util.module_from_spec(runner_spec)
    runner_spec.loader.exec_module(runner)
    seen = {}

    def prepare(*args, **kwargs):
        seen.update(kwargs)
        return {"label": "test", "frozen_sha256": "0" * 64}

    monkeypatch.setattr(runner, "prepare", prepare)
    assert runner.main(["--task", "m1", "--cell", "train", "--model", "gr00t", "--output", "unused",
                        "--checkpoint", "weights", "--submission", "--prepare_only"]) == 0
    assert seen["submission"] is True and seen["record_dataset"] is True and seen["record_camera_video"] is True


def test_a_submission_refuses_downloaded_assets_that_are_not_the_snapshot(monkeypatch, tmp_path):
    """A checkout that downloads its assets does not track them in Git, so its recorded code revision is clean after
    an asset edit (review of RLWRLD/DexBench#3). prepare() checks assets/ against the snapshot's receipt."""
    module = load_model_run(monkeypatch, "submission_assets_under_test")
    monkeypatch.setattr(module, "code_revision", lambda refresh: {"dirty": False})
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    (tmp_path / "reproducibility").mkdir()
    (tmp_path / "assets/env").mkdir(parents=True)
    (tmp_path / "assets/env/scene.usd").write_bytes(b"edited")
    receipt = tmp_path / "assets" / snapshot.RECEIPT
    receipt.write_text(json.dumps({
        "repository": "RLWRLD/DexBench-assets", "source_assets_tree": "1" * 40,
        "files": [{"path": "env/scene.usd", "size": 6, "sha256": hashlib.sha256(b"scene!").hexdigest()}]}))
    (tmp_path / snapshot.ASSETS_LOCK).write_text(json.dumps(
        {"repo_id": "RLWRLD/DexBench-assets", "revision": "2" * 40, "source_assets_tree": "1" * 40,
         "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match=r"whole asset snapshot, unchanged \(1 problem, e\.g\. env/scene\.usd: SHA-256 "
                                         r"differs from the snapshot's\); run \./scripts/download_assets\.sh --prune"):
        module.prepare("m1", "train", "gr00t", "unused", manifest_path="unused", configs="unused",
                       checkpoint="weights", submission=True)

    assets = tmp_path / "assets"
    data = tmp_path / "snapshot-on-another-disk"
    assets.rename(data)
    assets.symlink_to(data, target_is_directory=True)
    with pytest.raises(ValueError, match="bind-mount") as error:
        module.prepare("m1", "train", "gr00t", "unused", manifest_path="unused", configs="unused",
                       checkpoint="weights", submission=True)
    assert "--prune" not in str(error.value)
