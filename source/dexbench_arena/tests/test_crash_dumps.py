# Copyright (c) 2026, RLWRLD Inc. and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Kit's crash reporter does not create its dump directory; the launch does, before Kit starts, and keeps it small."""

from __future__ import annotations

import os
import stat

import pytest


def test_the_last_dump_dir_is_made_shared_and_pruned_to_the_newest_crashes(tmp_path):
    pytest.importorskip("isaaclab_arena.utils.isaaclab_utils.simulation_app", reason="needs IsaacLab-Arena on the path")
    from dexbench_arena.app_launch import MAX_CRASH_DUMPS, prepare_crash_dumps

    default, run = tmp_path / "default", tmp_path / "run" / "crash_dumps"
    assert prepare_crash_dumps(f"--/crashreporter/dumpDir={default} --x=1 --/crashreporter/dumpDir={run}") == run
    assert run.is_dir() and not default.exists()
    assert stat.S_IMODE(run.stat().st_mode) == 0o2777

    crashes = MAX_CRASH_DUMPS + 2
    for age, n in enumerate(range(crashes)):
        stem = f"crash{n}"
        for name in (f"{stem}.dmp.zip", f"{stem}.dmp.zip.toml", f"{stem}.py.txt", f"crash_{stem}.txt"):
            (run / name).write_text("x")
            when = 1_000_000 + (crashes - age) * 3600
            os.utime(run / name, (when, when))
    prepare_crash_dumps(f"--/crashreporter/dumpDir={run}")
    kept = sorted(f.name for f in run.iterdir() if f.name.endswith(".dmp.zip"))
    assert kept == [f"crash{n}.dmp.zip" for n in range(MAX_CRASH_DUMPS)]
    assert len(list(run.iterdir())) == 4 * MAX_CRASH_DUMPS

    assert prepare_crash_dumps("--/app/foo=1") is None
