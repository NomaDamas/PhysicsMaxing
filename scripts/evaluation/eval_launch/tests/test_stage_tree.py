"""stage_tree.sh against a local repository: the tree it builds is the commit's, with the runtime inputs its own
download script installs, .source-commit and SHA256SUMS, renamed into place only at the end; a second build to the
same destination is refused."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from eval_launch import PACKAGE_DIR

pytestmark = [pytest.mark.skipif(shutil.which("git-lfs") is None, reason="stage_tree.sh needs git-lfs"),
              pytest.mark.skipif(os.geteuid() == 0, reason="stage_tree.sh refuses to run as root")]

DOWNLOAD = """#!/bin/bash
# stands in for the tree's download script: records its arguments, installs one row file
mkdir -p outputs/db_conditions && echo '{}' > outputs/db_conditions/rows.jsonl && echo "$*" > outputs/download_args
"""


FILE_SUBMODULES = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "protocol.file.allow", "GIT_CONFIG_VALUE_0": "always"}
"""Local submodules: git refuses file:// submodule clones unless asked."""


def _with_arena_submodule(source, tmp_path, environment=None):
    """The tree's submodule/isaaclab_arena, which stage_tree.sh checks out (a one-file stand-in repository)."""
    arena = tmp_path / "arena_source"
    arena.mkdir()
    env = {**(environment or os.environ), **FILE_SUBMODULES}
    run = lambda *args, cwd: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                                            env=env, check=True, capture_output=True)
    (arena / "README.md").write_text("arena\n")
    run("init", "-q", cwd=arena)
    run("add", ".", cwd=arena)
    run("commit", "-qm", "arena", cwd=arena)
    run("submodule", "add", "-q", str(arena), "submodule/isaaclab_arena", cwd=source)


def _git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def source(tmp_path):
    source = tmp_path / "source"
    (source / "scripts").mkdir(parents=True)
    (source / "scripts/download_datasets.sh").write_text(DOWNLOAD)
    (source / "scripts/download_datasets.sh").chmod(0o755)
    return source


@pytest.fixture
def environment(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "hf").write_text("#!/bin/sh\nexit 0\n")
    (tools / "hf").chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    return {**os.environ, "PATH": f"{tools}:{Path(sys.executable).parent}:{os.environ['PATH']}",
            "HOME": str(home), **FILE_SUBMODULES}


def _commit_tree(source, tmp_path):
    _git("init", "-q", cwd=source)
    _with_arena_submodule(source, tmp_path)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", ".", cwd=source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "tree", cwd=source)
    return _git("rev-parse", "HEAD", cwd=source)


def test_a_tree_is_built_from_a_commit_in_one_command_and_never_over_another(tmp_path, source, environment):
    (source / "README.md").write_text("tree\n")
    commit = _commit_tree(source, tmp_path)
    dest = tmp_path / "trees" / commit[:12]
    command = [str(PACKAGE_DIR / "stage_tree.sh"), "--repo", str(source), commit[:12], str(dest)]
    built = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=300)
    assert built.returncode == 0, built.stderr
    assert (dest / ".source-commit").read_text().strip() == commit
    assert (dest / "outputs/download_args").read_text().split() == ["--eval-conditions"]
    sums = (dest / "SHA256SUMS").read_text().splitlines()
    assert sorted(line.split()[1] for line in sums) == [".gitmodules", "README.md", "scripts/download_datasets.sh"]
    assert (dest / "submodule/isaaclab_arena/README.md").read_text() == "arena\n"
    assert not Path(f"{dest}.partial").exists()
    again = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=300)
    assert again.returncode != 0 and "exists" in again.stderr
    assert not Path(f"{dest}.partial").exists(), "refused before anything was written"


def test_only_the_assets_lfs_payloads_are_fetched_and_checked_whatever_the_hosts_lfs_setup(tmp_path, source, environment):
    """A host with git-lfs installed globally (the usual one) would smudge every pointer of the commit at checkout, and
    git lfs fsck would check pointers outside assets/ that the pull never fetched. Here the source's docs/ object is
    missing, as one the user cannot read would be: the tree is built, with assets/ filled and docs/ left a pointer."""
    environment["GIT_CONFIG_NOSYSTEM"] = "1"
    subprocess.run(["git", "lfs", "install", "--skip-repo"], cwd=tmp_path, env=environment, check=True,
                   capture_output=True)
    (source / "assets").mkdir()
    (source / "assets/part.bin").write_text("payload\n")
    (source / "docs").mkdir()
    (source / "docs/figure.png").write_text("not ours to fetch\n")

    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=source, env=environment,
                              check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    _with_arena_submodule(source, tmp_path, environment)
    git("lfs", "track", "assets/**", "*.png")
    git("add", ".")
    git("commit", "-qm", "tree")
    figure_oid = git("lfs", "ls-files", "--long", "--include=docs/**").split()[0]
    for stored in (source / ".git/lfs/objects").rglob(figure_oid):
        stored.unlink()
    commit = git("rev-parse", "HEAD")
    dest = tmp_path / "tree"
    built = subprocess.run([str(PACKAGE_DIR / "stage_tree.sh"), "--repo", str(source), commit, str(dest)], env=environment,
                           capture_output=True, text=True, timeout=300)
    assert built.returncode == 0, built.stderr
    assert (dest / "assets/part.bin").read_text() == "payload\n"
    assert (dest / "docs/figure.png").read_text().startswith("version https://git-lfs")


def test_a_commit_that_pins_its_assets_in_a_lock_downloads_them_with_its_own_script(tmp_path, source, environment):
    """A commit without assets/ in Git (RLWRLD/DexBench) pins a Hugging Face snapshot in reproducibility/assets.lock.json:
    the tree's own download_assets.sh fills assets/, which Git ignores, and the tracked files' sums leave it out."""
    download = source / "scripts/download_assets.sh"
    download.write_text("#!/bin/bash\nmkdir -p assets && echo payload > assets/part.bin\n")
    download.chmod(0o755)
    (source / "reproducibility").mkdir()
    (source / "reproducibility/assets.lock.json").write_text('{"repo_id": "RLWRLD/DexBench-assets"}\n')
    (source / ".gitignore").write_text("/assets/\n")
    commit = _commit_tree(source, tmp_path)
    dest = tmp_path / "tree"
    built = subprocess.run([str(PACKAGE_DIR / "stage_tree.sh"), "--repo", str(source), commit, str(dest)],
                           env=environment, capture_output=True, text=True, timeout=300)
    assert built.returncode == 0, built.stderr
    assert (dest / "assets/part.bin").read_text() == "payload\n"
    assert "assets (Hugging Face snapshot) done" in built.stdout and "assets (LFS)" not in built.stdout
    assert not any(line.split()[1].startswith("assets/") for line in (dest / "SHA256SUMS").read_text().splitlines())


def test_without_repo_the_tree_comes_from_the_scripts_own_checkouts_origin(tmp_path, source, environment):
    """A user of another copy of the benchmark stages from their own repository: stage_tree.sh clones its checkout's
    origin, not ours. A checkout without an origin is refused, asking for --repo."""
    commit = _commit_tree(source, tmp_path)
    checkout = tmp_path / "checkout"
    _git("clone", "-q", str(source), str(checkout), cwd=tmp_path)
    shutil.copy(PACKAGE_DIR / "stage_tree.sh", checkout / "stage_tree.sh")
    built = subprocess.run([str(checkout / "stage_tree.sh"), commit, str(tmp_path / "tree")], env=environment,
                           capture_output=True, text=True, timeout=300)
    assert built.returncode == 0, built.stderr
    assert (tmp_path / "tree/.source-commit").read_text().strip() == commit
    _git("remote", "remove", "origin", cwd=checkout)
    refused = subprocess.run([str(checkout / "stage_tree.sh"), commit, str(tmp_path / "other")], env=environment,
                             capture_output=True, text=True, timeout=60)
    assert refused.returncode == 2 and "--repo" in refused.stderr and not (tmp_path / "other.partial").exists()
