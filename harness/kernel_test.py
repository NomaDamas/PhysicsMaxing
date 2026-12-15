#!/usr/bin/env python3
"""Offline unit tests for submission/wrapper.py kernel (spec/HARNESS_CONTRACT.md)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np


def _install_stubs():
    """Install stand-in base_client and dexbench_policy_server modules for offline testing."""
    bc = types.ModuleType("base_client")
    bc.CAMERAS = ["camera_ego_left", "camera_ego_right", "camera_wrist_left", "camera_wrist_right"]
    bc.JOINT_NAMES = [f"j_{i}" for i in range(62)]

    class BaseClient:
        horizon = 32
        calls = 0

        def predict(self, images, state, prompt):
            BaseClient.calls += 1
            return np.tile(np.asarray(state, dtype=np.float64), (32, 1)) + 0.01

    bc.BaseClient = BaseClient
    sys.modules["base_client"] = bc

    dps = types.ModuleType("dexbench_policy_server")

    class ServedPolicy:
        pass

    dps.ServedPolicy = ServedPolicy
    sys.modules["dexbench_policy_server"] = dps
    return BaseClient


def main():
    BaseClient = _install_stubs()
    repo_root = Path(__file__).resolve().parent.parent
    src_sub = repo_root / "submission"

    with tempfile.TemporaryDirectory(prefix="kernel_test_") as td:
        td_path = Path(td)
        sub = td_path / "submission"
        shutil.copytree(src_sub, sub, ignore=shutil.ignore_patterns("ctl_*", "__pycache__"))
        rec_dir = td_path / "rec"
        os.environ["KERNEL_REC"] = str(rec_dir)

        sys.path.insert(0, str(sub))
        import importlib
        import wrapper as wmod
        importlib.reload(wmod)

        w = wmod.Wrapper()
        w.load(None, {})

        dummy_imgs = {c: np.zeros((360, 640, 3), dtype=np.uint8) for c in sys.modules["base_client"].CAMERAS}
        s0 = np.zeros(62, dtype=np.float64)
        p_l1 = "Pick every polybag off the conveyor and put it in the tote; let the boxes pass."
        p_m5 = "Pick one M24 bolt from the yellow parts bin and place it in the empty compartment of the kit box."
        p_r2 = "Take the beverage out of the refrigerator and put it in the basket."

        # 1. Pass-through without controller
        ans = w.predict(dummy_imgs, s0, p_l1)
        assert ans.shape == (32, 62) and np.allclose(ans, s0 + 0.01), "pass-through mismatch"

        # 2. Raising controller -> fallback to base
        ctl_l1 = sub / "ctl_l1"
        ctl_l1.mkdir()
        (ctl_l1 / "controller.py").write_text(
            "class Controller:\n"
            "  def __init__(self, opts): pass\n"
            "  def step(self, obs): raise RuntimeError('boom')\n"
        )
        # Move away then return to start to trigger episode 1
        s_away = s0.copy(); s_away[0] = 0.30
        w.predict(dummy_imgs, s_away, p_l1)
        ans2 = w.predict(dummy_imgs, s0, p_l1)
        assert np.allclose(ans2, s0 + 0.01), "raising controller did not fall back to base"

        # 3. Import error controller -> fallback on every call of episode
        (ctl_l1 / "controller.py").write_text("import nonexistent_xyz_module_12345\n")
        w.predict(dummy_imgs, s_away, p_l1)
        ans3a = w.predict(dummy_imgs, s0, p_l1)
        ans3b = w.predict(dummy_imgs, s0 + 0.02, p_l1)
        assert np.allclose(ans3a, s0 + 0.01) and np.allclose(ans3b, s0 + 0.03), "import-error fallback failed"

        # 4. Hot-reload between episodes + isolated same-named helpers in two tasks
        (ctl_l1 / "helper.py").write_text("VAL = 0.11\n")
        (ctl_l1 / "controller.py").write_text(
            "import numpy as np\nimport helper\n"
            "class Controller:\n"
            "  def __init__(self, opts): self.opts = opts\n"
            "  def step(self, obs): return np.full((32, 62), helper.VAL), {'source': 'computed', 'phase': 'p1', 'events': ['ev_l1']}\n"
        )
        ctl_m5 = sub / "ctl_m5"
        ctl_m5.mkdir()
        (ctl_m5 / "helper.py").write_text("VAL = 0.22\n")
        (ctl_m5 / "controller.py").write_text(
            "import numpy as np\nimport helper\n"
            "class Controller:\n"
            "  def __init__(self, opts): self.opts = opts\n"
            "  def step(self, obs): return np.full((32, 62), helper.VAL), {'source': 'computed', 'phase': 'p2', 'events': ['ev_m5']}\n"
        )
        # Trigger new L1 episode and first M5 episode, interleaved
        w.predict(dummy_imgs, s_away, p_l1)
        out_l1 = w.predict(dummy_imgs, s0, p_l1)
        out_m5 = w.predict(dummy_imgs, s0, p_m5)
        assert np.allclose(out_l1, 0.11), f"L1 helper mismatch: {out_l1[0,0]}"
        assert np.allclose(out_m5, 0.22), f"M5 helper mismatch: {out_m5[0,0]}"

        # Hot-reload helper change on next L1 episode
        (ctl_l1 / "helper.py").write_text("VAL = 0.33\n")
        w.predict(dummy_imgs, s_away, p_l1)
        out_l1_v2 = w.predict(dummy_imgs, s0, p_l1)
        assert np.allclose(out_l1_v2, 0.33), f"Hot-reload helper failed: {out_l1_v2[0,0]}"

        # 5. Episode boundary check: start -> away -> back = 2 episodes; silence does NOT split episode
        w.predict(dummy_imgs, s0, p_r2)
        ep_r2_a = w._tasks["r2"].episode
        # Even after a simulated pause, stay in same episode if not back after away
        w.predict(dummy_imgs, s0 + 0.01, p_r2)
        assert w._tasks["r2"].episode == ep_r2_a, "false episode split without away"
        w.predict(dummy_imgs, s_away, p_r2)
        w.predict(dummy_imgs, s0, p_r2)
        assert w._tasks["r2"].episode == ep_r2_a + 1, "episode boundary not detected on return to start"

        # 6. Bad shape / NaN -> fallback
        (ctl_m5 / "controller.py").write_text(
            "import numpy as np\n"
            "class Controller:\n"
            "  def __init__(self, opts): pass\n"
            "  def step(self, obs): return np.full((32, 62), np.nan), {'source': 'computed', 'phase': 'bad', 'events': []}\n"
        )
        w.predict(dummy_imgs, s_away, p_m5)
        out_nan = w.predict(dummy_imgs, s0, p_m5)
        assert np.all(np.isfinite(out_nan)) and np.allclose(out_nan, s0 + 0.01), "NaN guard failed"

        # Flush async recorder and check calls.jsonl
        w._recorder.flush(timeout=3.0)
        lines = [json.loads(l) for l in (rec_dir / "calls.jsonl").read_text().splitlines()]
        fallbacks = [r for r in lines if r.get("fallback")]
        assert len(fallbacks) >= 4, f"expected >=4 recorded fallbacks, got {len(fallbacks)}"

        print(f"OK ({len(lines)} calls logged, {len(fallbacks)} fallbacks caught, hot-reload & isolation verified)")


if __name__ == "__main__":
    main()
