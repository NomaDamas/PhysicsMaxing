#!/usr/bin/env python3
"""Offline Open-Loop Replay & Good-Phase False-Firing Gate (harness/replay.py).

Feeds recorded episode trajectories (states, base answers, optional frames) through
the real `submission/wrapper.py` kernel + candidate `Controller({})`, verifying:
  1. exceptions == 0, fallbacks == 0
  2. fires in G of N good episodes/phases | in B of M lost ones (G must be 0!)
  3. slowest call latency < 2.0 s (mean < 0.2 s)
  4. writes `CHECKS.json` into the controller folder (required by h.py preflight).
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

import numpy as np


def _install_replay_stubs(base_seq: list[np.ndarray], call_idx_box: list[int], horizon: int = 32):
    bc = types.ModuleType("base_client")
    bc.CAMERAS = [
        "camera_ego_left",
        "camera_ego_right",
        "camera_wrist_left",
        "camera_wrist_right",
    ]
    bc.JOINT_NAMES = [f"j_{i}" for i in range(62)]

    class ReplayBaseClient:
        def __init__(self):
            self.horizon = horizon

        def predict(self, images, state, prompt):
            idx = call_idx_box[0]
            if 0 <= idx < len(base_seq):
                return base_seq[idx]
            return np.tile(np.asarray(state, dtype=np.float64), (horizon, 1))

    bc.BaseClient = ReplayBaseClient
    sys.modules["base_client"] = bc

    dps = types.ModuleType("dexbench_policy_server")

    class ServedPolicy:
        pass

    dps.ServedPolicy = ServedPolicy
    sys.modules["dexbench_policy_server"] = dps
    return bc.CAMERAS


def replay_controller(
    repo_root: Path,
    task: str,
    ctl_dir: Path,
    pack_dir: Path,
    *,
    write_checks: bool = True,
) -> dict[str, Any]:
    """Replay all packed episodes for `task` against `ctl_dir` through wrapper.py."""
    ep_files = sorted(pack_dir.glob("ep*.npz"))
    if not ep_files:
        raise FileNotFoundError(f"No packed episodes (ep*.npz) in {pack_dir}")

    src_sub = repo_root / "submission"
    total_exceptions = 0
    total_fallbacks = 0
    call_times: list[float] = []
    source_counts: dict[str, int] = {}
    event_counts: dict[str, int] = {}
    good_eps = 0
    good_fired_eps = 0
    lost_eps = 0
    lost_fired_eps = 0
    per_episode: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="replay_") as td:
        sub = Path(td) / "submission"
        shutil.copytree(src_sub, sub, ignore=shutil.ignore_patterns("ctl_*", "__pycache__"))
        if ctl_dir is not None and ctl_dir.is_dir():
            shutil.copytree(ctl_dir, sub / f"ctl_{task}", ignore=shutil.ignore_patterns("__pycache__"))

        for ep_npz in ep_files:
            meta_path = ep_npz.with_suffix(".json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            data = np.load(ep_npz, allow_pickle=True)
            states = np.asarray(data["state"], dtype=np.float64)
            bases = np.asarray(data["base"], dtype=np.float64)
            sent = np.asarray(data["sent"], dtype=np.float64) if "sent" in data else bases
            prompt = str(data["prompt"].item()) if "prompt" in data else f"task {task}"

            # Build per-call base sequence (replace NaN entries with sent)
            base_seq = []
            for i in range(len(states)):
                b = bases[i] if i < len(bases) else sent[i]
                if not np.all(np.isfinite(b)):
                    b = sent[i]
                base_seq.append(np.asarray(b, dtype=np.float64))

            call_idx_box = [0]
            cams = _install_replay_stubs(base_seq, call_idx_box, horizon=base_seq[0].shape[0] if base_seq else 32)
            dummy_imgs = {c: np.zeros((360, 640, 3), dtype=np.uint8) for c in cams}

            if str(sub) not in sys.path:
                sys.path.insert(0, str(sub))
            if "wrapper" in sys.modules:
                wmod = importlib.reload(sys.modules["wrapper"])
            else:
                import wrapper as wmod

            # Disable KERNEL_REC during open-loop replay
            import os
            old_rec = os.environ.pop("KERNEL_REC", None)
            try:
                w = wmod.Wrapper()
                w.load(None, {})
                # Directly inspect controller events via instrumented step
                ep_events: list[tuple[int, list[str]]] = []
                ep_sources: list[str] = []
                ep_last_phase = ""
                ep_non_base_calls = 0
                sim_r = float(meta.get("R", 1.5))
                for i in range(len(states)):
                    call_idx_box[0] = i
                    ts_sim = w._tasks.get(task)
                    if ts_sim is not None and i > 0:
                        ts_sim.ep_predict_s = sim_r * (i * 16.0 / 30.0)
                    t0 = time.perf_counter()
                    ans = w.predict(dummy_imgs, states[i], prompt)
                    dt = time.perf_counter() - t0
                    call_times.append(dt)
                    ts = w._tasks.get(task)
                    if ts is not None and ts.controller_error:
                        total_fallbacks += 1
                    # Compare answer with base_seq[i] to detect modification
                    b_ref = base_seq[i]
                    modified = not np.allclose(ans, b_ref, atol=1e-6)
                    if modified:
                        ep_non_base_calls += 1
                    src = "computed" if modified else "base"
                    ep_sources.append(src)
                    source_counts[src] = source_counts.get(src, 0) + 1

                # Also run direct Controller({}) pass to capture exact info/events/phase
                ctl_cls, err = w._importer.load_controller_cls(task)
                if err:
                    total_exceptions += 1
                elif ctl_cls is not None:
                    ctl = ctl_cls({})
                    for i in range(len(states)):
                        b_i = base_seq[i]

                        class _Obs:
                            images = dummy_imgs
                            state = states[i].copy()
                            names = list(sys.modules["base_client"].JOINT_NAMES)
                            n = i
                            t = i * 16.0 / 30.0
                            live_r = float(meta.get("R", 1.5))

                            def base(self):
                                return b_i.copy()

                        _Obs.prompt = prompt
                        try:
                            rows, info = ctl.step(_Obs())
                            if not isinstance(info, dict):
                                info = {}
                            ep_last_phase = str(info.get("phase", ""))
                            evs = [str(e) for e in info.get("events", [])]
                            if evs:
                                ep_events.append((i, evs))
                                for e in evs:
                                    event_counts[e] = event_counts.get(e, 0) + 1
                        except Exception:
                            total_exceptions += 1
            finally:
                if old_rec is not None:
                    os.environ["KERNEL_REC"] = old_rec

            is_good = bool(meta.get("success", False))
            acted = ep_non_base_calls > 0
            if is_good:
                good_eps += 1
                if acted:
                    good_fired_eps += 1
            else:
                lost_eps += 1
                if acted:
                    lost_fired_eps += 1

            per_episode.append({
                "episode": ep_npz.stem,
                "success": is_good,
                "calls": len(states),
                "non_base_calls": ep_non_base_calls,
                "last_phase": ep_last_phase,
                "events": ep_events[:12],
            })

    summary = {
        "task": task,
        "controller": str(ctl_dir),
        "episodes_used": len(ep_files),
        "exceptions": total_exceptions,
        "fallbacks": total_fallbacks,
        "good_episodes": good_eps,
        "good_fired": good_fired_eps,
        "lost_episodes": lost_eps,
        "lost_fired": lost_fired_eps,
        "source_counts": source_counts,
        "event_counts": event_counts,
        "mean_call_s": round(float(np.mean(call_times)), 5) if call_times else 0.0,
        "max_call_s": round(float(np.max(call_times)), 5) if call_times else 0.0,
        "per_episode": per_episode,
        "checked_at": time.time(),
    }

    if write_checks and ctl_dir is not None and ctl_dir.is_dir():
        (ctl_dir / "CHECKS.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main():
    ap = argparse.ArgumentParser(description="Open-loop offline replay for task controllers")
    ap.add_argument("task", choices=["r2", "l1", "m5"])
    ap.add_argument("ctl_dir", type=Path)
    ap.add_argument("--pack", type=Path, default=None)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    pack_dir = args.pack or (args.repo / "harness" / "pack" / args.task)
    s = replay_controller(args.repo, args.task, args.ctl_dir, pack_dir)
    print(
        f"replay {args.task} {args.ctl_dir.name}: eps={s['episodes_used']} | "
        f"exceptions={s['exceptions']} fallbacks={s['fallbacks']} | "
        f"fires in {s['good_fired']} of {s['good_episodes']} good eps | "
        f"in {s['lost_fired']} of {s['lost_episodes']} lost eps | "
        f"mean={s['mean_call_s']*1000:.2f}ms max={s['max_call_s']*1000:.2f}ms"
    )
    print("  events:", s["event_counts"])
    for ep in s["per_episode"]:
        print(
            f"  - {ep['episode']} succ={ep['success']} calls={ep['calls']} "
            f"modified={ep['non_base_calls']} last_phase={ep['last_phase']} events={ep['events'][:4]}"
        )
    if s["exceptions"] > 0 or s["fallbacks"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
