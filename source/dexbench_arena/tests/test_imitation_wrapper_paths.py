# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("isaaclab_arena.utils.isaaclab_utils.simulation_app")

from dexbench_arena import script_launcher


REPO_ROOT = Path(__file__).resolve().parents[3]


def _check_arena_package_dir(expected: Path, *, arena_root: Path | None) -> None:
    env = os.environ.copy()
    if arena_root is None:
        env.pop("ISAACLAB_ARENA_PATH", None)
    else:
        env["ISAACLAB_ARENA_PATH"] = str(arena_root)

    code = (
        "from dexbench_arena.script_launcher import ARENA_PACKAGE_DIR; "
        "import sys; assert str(ARENA_PACKAGE_DIR) == sys.argv[1], ARENA_PACKAGE_DIR"
    )
    subprocess.run([sys.executable, "-c", code, str(expected)], env=env, check=True)


def test_wrapper_uses_arena_path_from_container_environment(tmp_path: Path):
    arena_root = tmp_path / "isaaclab_arena"

    _check_arena_package_dir(arena_root / "isaaclab_arena", arena_root=arena_root)


def test_wrapper_defaults_to_repository_submodule():
    _check_arena_package_dir(REPO_ROOT / "submodule" / "isaaclab_arena" / "isaaclab_arena", arena_root=None)


def _wrapper_script_names() -> set[str]:
    """Names the teleoperation and imitation-learning wrappers ask the launcher to run."""

    pattern = re.compile(r"run_upstream_imitation_script\(\s*\"([^\"]+)\"")
    names = set()
    for folder in ("imitation_learning", "teleop"):
        for path in (REPO_ROOT / "scripts" / folder).glob("*.py"):
            names.update(pattern.findall(path.read_text()))
    return names


def test_every_arena_routed_wrapper_is_accounted_for():
    """Every wrapper routed to Arena must resolve to a script shipped at the pin."""

    arena_script_dir = script_launcher.ARENA_IM_SCRIPT_DIR
    if not script_launcher.ARENA_PACKAGE_DIR.exists():
        pytest.skip("IsaacLab-Arena submodule is not checked out")

    arena_routed = _wrapper_script_names() - set(script_launcher.ISAACLAB_SCRIPT_RELPATHS)
    missing = {name for name in arena_routed if not (arena_script_dir / name).exists()}

    assert not missing, f"Arena-routed wrappers have no upstream implementation: {missing}"


def test_the_evaluation_module_launcher_keeps_argv0_on_the_wrapper(monkeypatch):
    """Upstream's --chunk_size re-spawns [sys.executable, *sys.argv]; argv[0] must stay the wrapper."""

    monkeypatch.setattr(script_launcher, "_install_upstream_script_patches", lambda *args, **kwargs: None)
    seen: dict = {}
    stub = types.ModuleType("dexbench_test_stub_runner")
    stub.__file__ = str(script_launcher.ARENA_ROOT / "isaaclab_arena" / "evaluation" / "stub_runner.py")
    stub.main = lambda: seen.update(argv=list(sys.argv))
    monkeypatch.setitem(sys.modules, "dexbench_test_stub_runner", stub)
    monkeypatch.setattr(sys, "argv", ["/upstream/isaaclab_arena/evaluation/experiment_runner.py", "--chunk_size", "1"])
    monkeypatch.setenv("DEXBENCH_TELEOP_TRACE_TRUNCATE", "1")

    script_launcher.run_upstream_evaluation_module(
        "dexbench_test_stub_runner", wrapper_path="/dexbench/scripts/evaluation/experiment_runner.py"
    )

    assert seen["argv"] == ["/dexbench/scripts/evaluation/experiment_runner.py",
                            "--kit_args=" + " ".join(script_launcher.DEXBENCH_KIT_ARGS), "--chunk_size", "1"]
    assert os.environ["DEXBENCH_TELEOP_TRACE_TRUNCATE"] == "0"


def test_the_evaluation_module_launcher_refuses_a_module_outside_the_arena_root(monkeypatch, tmp_path):
    monkeypatch.setattr(script_launcher, "_install_upstream_script_patches", lambda *args, **kwargs: None)
    stray = types.ModuleType("dexbench_test_stray_runner")
    stray.__file__ = str(tmp_path / "elsewhere" / "experiment_runner.py")
    stray.main = lambda: pytest.fail("a module outside ISAACLAB_ARENA_PATH must not run")
    monkeypatch.setitem(sys.modules, "dexbench_test_stray_runner", stray)
    monkeypatch.setattr(sys, "argv", ["wrapper.py"])
    monkeypatch.setenv("DEXBENCH_TELEOP_TRACE_TRUNCATE", "1")

    with pytest.raises(FileNotFoundError, match="outside the configured Arena root"):
        script_launcher.run_upstream_evaluation_module("dexbench_test_stray_runner", wrapper_path="wrapper.py")
