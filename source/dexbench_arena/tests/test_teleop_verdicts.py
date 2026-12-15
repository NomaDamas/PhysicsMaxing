# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Teleop verdicts for new exports and the public sidecar migration."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dexbench_arena.recording.rerecord_metadata import with_teleop_episode_results

CLI = Path(__file__).resolve().parents[3] / "scripts/teleop/migrate_episode_verdicts.py"
STAMP = "dexbench_teleop_verdict_migration_v1"


def test_only_a_completed_write_supplies_a_verdict_even_with_an_explicit_demo_id():
    cfg = SimpleNamespace(core=SimpleNamespace(func=lambda env, env_id: {"success": False, "env_id": env_id}))

    class Handler:
        def get_num_episodes(self):
            return 0

        def write_episode(self, episode, demo_id=None, dataset_compression=True):
            if demo_id == 1:
                raise OSError("write failed")

    handler = with_teleop_episode_results(Handler, cfg)()
    episode = SimpleNamespace(success=True, is_empty=lambda: False)
    with pytest.raises(OSError, match="write failed"):
        handler.write_episode(episode, demo_id=1)
    assert cfg.core.func(None, 0) == {"env_id": 0, "exported_demo": None, "success": None}

    handler.write_episode(episode, demo_id=7)
    assert cfg.core.func(None, 0) == {"env_id": 0, "exported_demo": "demo_7", "success": True}
    assert cfg.core.func(None, 0) == {"env_id": 0, "exported_demo": None, "success": None}


@pytest.fixture
def session(tmp_path):
    recording = tmp_path / "session.hdf5"
    with h5py.File(recording, "w") as handle:
        for index, verdict in enumerate((False, True)):
            demo = handle.create_group(f"data/demo_{index}")
            demo.attrs.update(success=verdict, num_samples=1)
            demo.create_dataset("actions", data=[[index]])
    sidecar = recording.with_suffix(".episodes.jsonl")
    rows = [dict(job_name="record_demos", env_id=0, episode_in_env=i, episode_length=1,
                 success=False, exported_demo=name, variations={"lane": "sixth"})
            for i, name in enumerate((None, "demo_0", "demo_1"))]
    sidecar.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return recording, sidecar, rows


def run(recording, *args):
    return subprocess.run([sys.executable, CLI, recording, *args], cwd=recording.parent,
                          capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("legacy_names", [False, True])
def test_report_and_repair_only_confirmed_verdicts(session, legacy_names):
    recording, sidecar, rows = session
    if legacy_names:
        with h5py.File(recording, "r+") as handle:
            handle["data/demo_0"].attrs["operator_reset"] = True
        rows[-1]["exported_demo"] = "demo_0"
        sidecar.write_text("".join(json.dumps(row) + "\n" for row in rows))
    original = sidecar.read_bytes()
    hdf5_hash = hashlib.sha256(recording.read_bytes()).hexdigest()
    report = run(recording)
    assert report.returncode == 0, report.stderr
    assert "2 episode row(s) differ" in report.stdout
    assert sidecar.read_bytes() == original

    output = sidecar.with_name("repaired.episodes.jsonl")
    repair = run(recording, "--output", output)
    assert repair.returncode == 0, repair.stderr
    assert sidecar.read_bytes() == original
    assert hashlib.sha256(recording.read_bytes()).hexdigest() == hdf5_hash
    result = [json.loads(line) for line in output.read_text().splitlines()]
    assert result[0].pop(STAMP) == {"source_sidecar_sha256": hashlib.sha256(original).hexdigest()}
    expected = [(None, None), ("demo_0", False), ("demo_1", True)]
    assert result == [dict(row, exported_demo=name, success=verdict)
                      for row, (name, verdict) in zip(rows, expected, strict=True)]
    assert run(recording, "--output", output).returncode != 0

    sidecar.write_bytes(output.read_bytes())
    assert "already migrated" in run(recording, "--output", output).stderr
    sidecar.write_text("".join(json.dumps(row) + "\n" for row in result))
    assert "already agrees" in run(recording, "--output", output).stderr


@pytest.mark.parametrize(("field", "value"), [
    ("exported_demo", "demo_0"), ("exported_demo", "demo_2"), ("exported_demo", None),
    ("episode_length", 2), ("job_name", "policy_runner"),
])
def test_refuse_ambiguous_or_unrelated_rows_before_writing(session, field, value):
    recording, sidecar, rows = session
    rows[-1][field] = value
    original = "".join(json.dumps(row) + "\n" for row in rows)
    sidecar.write_text(original)
    output = sidecar.with_name("repaired.episodes.jsonl")
    assert run(recording, "--output", output).returncode != 0
    assert sidecar.read_text() == original
    assert not output.exists()


def test_refuse_legacy_names_in_an_incomplete_episode_log(session):
    recording, sidecar, rows = session
    with h5py.File(recording, "r+") as handle:
        handle["data/demo_0"].attrs["operator_reset"] = True
    rows[-1].update(exported_demo="demo_0", episode_in_env=3)
    sidecar.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = sidecar.with_name("repaired.episodes.jsonl")
    assert "complete native" in run(recording, "--output", output).stderr
    assert not output.exists()


def test_collection_row_repair_moves_only_the_legacy_success_keys(session):
    recording, _, _ = session
    output = recording.with_name("fixed.hdf5")
    with h5py.File(recording, "r+") as handle:
        data = handle["data"]
        data["demo_0"].attrs["operator_reset"] = True
        collection = {"rows": 9, "demo_rows": {"demo_0": 7}}
        data.attrs["env_args"] = json.dumps({"type": 2, "dexbench_collection_rows": collection})
    digest = hashlib.sha256(recording.read_bytes()).hexdigest()
    repair = run(recording, "--collection-rows", "--output", output)
    assert repair.returncode == 0, repair.stderr
    assert hashlib.sha256(recording.read_bytes()).hexdigest() == digest
    with h5py.File(output, "r") as handle:
        data = handle["data"]
        collection["demo_rows"] = {"demo_1": 7}
        assert json.loads(data.attrs["env_args"]) == {"type": 2, "dexbench_collection_rows": collection}
        assert data["demo_1/actions"][:].tolist() == [[1]]
    assert "already migrated" in run(output, "--collection-rows").stderr
    with h5py.File(output, "r+") as handle:
        del handle["data"].attrs["dexbench_collection_demo_rows_migration_v1"]
    assert "already agree" in run(output, "--collection-rows").stderr
    with h5py.File(recording, "r+") as handle:
        del handle["data/demo_0"].attrs["operator_reset"]
    refused = recording.with_name("ambiguous.hdf5")
    assert "without a saved operator reset" in run(recording, "--collection-rows", "--output", refused).stderr
    assert not refused.exists()
