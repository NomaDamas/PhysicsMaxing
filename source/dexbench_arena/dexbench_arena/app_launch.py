# SPDX-License-Identifier: Apache-2.0
"""Start Isaac Sim the way Arena does, with DexBench's pre-start environment settings."""

from __future__ import annotations

import argparse
import traceback
from collections.abc import Callable
from pathlib import Path

from isaaclab_arena.utils.isaaclab_utils.simulation_app import get_app_launcher

from dexbench_arena.assets.physics_variants import apply_newton_usd_parse_guard

CRASH_DUMP_DIR = Path(__file__).resolve().parents[3] / "outputs" / "crash_dumps"
DEXBENCH_KIT_ARGS = (
    "--/persistent/UJITSO/geometry=false",
    "--/UJITSO/textures=false",
    "--/crashreporter/url=",
    "--/crashreporter/includeEnvironmentAsMetadata=false",
    f"--/crashreporter/dumpDir={CRASH_DUMP_DIR}",
)
CRASH_DUMP_DIR_SETTING = "--/crashreporter/dumpDir="
MAX_CRASH_DUMPS = 3
"""Crashes a dump directory keeps (each a .dmp.zip and its .toml, .py.txt and crash_*.txt); older ones are removed."""
MAX_CRASH_DUMP_BYTES = 2 * 1024**3
"""Total size a dump directory keeps; the oldest files are removed beyond it."""


def prepare_crash_dumps(kit_args: str) -> Path | None:
    """Create the dump directory ``kit_args`` names (its last ``--/crashreporter/dumpDir``), writable by any uid
    that runs Kit, and prune it to the newest ``MAX_CRASH_DUMPS`` crashes and ``MAX_CRASH_DUMP_BYTES``."""
    paths = [token[len(CRASH_DUMP_DIR_SETTING):] for token in kit_args.split() if token.startswith(CRASH_DUMP_DIR_SETTING)]
    if not paths or not paths[-1]:
        return None
    directory = Path(paths[-1])
    directory.mkdir(parents=True, exist_ok=True)
    try:
        directory.chmod(0o2777)
    except PermissionError:
        pass
    files = sorted((f for f in directory.iterdir() if f.is_file()), key=lambda f: f.stat().st_mtime, reverse=True)
    dumps = [f for f in files if f.name.endswith(".dmp.zip")]
    if len(dumps) > MAX_CRASH_DUMPS:
        cutoff = dumps[MAX_CRASH_DUMPS - 1].stat().st_mtime - 60
        for f in files:
            if f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
        files = [f for f in files if f.exists()]
    total = 0
    for f in files:
        total += f.stat().st_size
        if total > MAX_CRASH_DUMP_BYTES:
            f.unlink(missing_ok=True)
    return directory


def with_dexbench_kit_args(kit_args: str | None, leading: tuple[str, ...] = DEXBENCH_KIT_ARGS) -> str:
    """``leading`` (``DEXBENCH_KIT_ARGS``) followed by the caller's ``--kit_args`` value, so a setting the caller names
    wins."""

    tokens = (kit_args or "").split()
    if tokens[: len(leading)] == list(leading):
        return " ".join(tokens)
    return " ".join((*leading, *tokens))


ACTIVE_VIEWPORT_SETTING = "/isaaclab/render/active_viewport"
OFFSCREEN_RENDER_SETTING = "/isaaclab/render/offscreen"


def stop_unneeded_viewport_rendering() -> None:
    """Restore IsaacLab#851's headless offscreen viewport optimization."""
    import carb

    settings = carb.settings.get_settings()
    if settings.get(ACTIVE_VIEWPORT_SETTING) is not False or settings.get(OFFSCREEN_RENDER_SETTING) is not True:
        return

    from omni.kit.viewport.utility import get_active_viewport

    viewport = get_active_viewport()
    if viewport is not None:
        viewport.updates_enabled = False


def install_sd_frame_barrier() -> None:
    """Gate SyntheticData's post-process tick on the frames of the render products it reads (``dexbench_arena.sd_frame_barrier``)."""
    from dexbench_arena.sd_frame_barrier import install_sd_frame_barrier as install

    install()


def launch_isaac_app(args_cli: argparse.Namespace):
    """Set the Newton USD parse guard, then start the app through Arena's ``get_app_launcher``."""

    apply_newton_usd_parse_guard()
    launch_args = argparse.Namespace(**vars(args_cli))
    launch_args.kit_args = with_dexbench_kit_args(getattr(args_cli, "kit_args", None))
    prepare_crash_dumps(launch_args.kit_args)
    launcher = get_app_launcher(launch_args)
    stop_unneeded_viewport_rendering()
    install_sd_frame_barrier()
    return launcher


def visualizers_disabled(args_cli: argparse.Namespace) -> bool:
    """Return True when the caller explicitly asked for no visualizer (``--viz none``)."""

    return getattr(args_cli, "visualizer", None) is None and bool(
        getattr(args_cli, "visualizer_explicit", False)
    )


def run_then_close_app(simulation_app, main: Callable[[], object]) -> int:
    """Run ``main``, then close Kit with an exit status that says whether it raised."""
    exit_code = 1
    try:
        main()
        exit_code = 0
    except BaseException:  # noqa: BLE001 -- every failure, SystemExit too, must leave a nonzero status
        traceback.print_exc()
    finally:
        simulation_app.close(exit_code=exit_code)
    return exit_code
