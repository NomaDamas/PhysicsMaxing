"""Every test's launcher runs on a stand-in of a staged tree: every row file and runtime input the manifest names,
empty (the planner checks that they are there, ``plan.check_inputs``; nothing here reads them). A runtime input that
is a start-state set pinned in ``benchmark/frozen/inputs.json`` (DB-R1's layouts, DB-M5's piles) is staged as a
directory of one stand-in file, and the pin each test sees is that stand-in's digest. A test of that check points
``launch.TREE`` elsewhere."""

from __future__ import annotations

import json

import pytest

from dexbench_arena.benchmark import frozen

from eval_launch import launch, plan


def pytest_configure(config):
    config.addinivalue_line("markers", "requires_ray: needs Ray installed, including to detect unwanted imports")


@pytest.fixture(params=["local", pytest.param("ray", marks=pytest.mark.requires_ray)])
def kind(request):
    if request.param == "ray":
        pytest.importorskip("ray")
    return request.param


@pytest.fixture(scope="session")
def staged_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("staged_tree")
    manifest = json.loads(plan.MANIFEST.read_text())
    sets = json.loads(frozen.INPUTS_PIN.read_text())
    paths = {row["path"] for entry in manifest["tasks"].values() for cell in entry["cells"].values()
             for row in cell["rows"].values()}
    paths |= {path for entry in manifest["tasks"].values() for path in entry.get("runtime_inputs") or {}}
    for path in paths - set(sets):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).touch()
    pins = {}
    for path in paths & set(sets):
        (root / path).mkdir(parents=True, exist_ok=True)
        (root / path / "stand_in.json").write_text("{}\n")
        digest, files = frozen.tree_digest(root / path)
        pins[path] = {"sha256": digest, "files": files}
    _inputs_pin(root).write_text(json.dumps(pins))
    return root


def _inputs_pin(tree):
    """Where the stand-in tree's pin of its start-state sets is kept: beside it, not in it."""
    return tree.with_name(f"{tree.name}_inputs.json")


@pytest.fixture(autouse=True)
def _staged_tree(staged_tree, monkeypatch):
    monkeypatch.setattr(launch, "TREE", staged_tree)
    monkeypatch.setattr(frozen, "INPUTS_PIN", _inputs_pin(staged_tree))
