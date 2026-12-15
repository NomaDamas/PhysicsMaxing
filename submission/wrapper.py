# SPDX-License-Identifier: Apache-2.0
"""Zero-Harm Hybrid Execution Kernel for DexBench Ralphthon Track 2.

Guarantees (per spec/HARNESS_CONTRACT.md & pilmokim/ralphthon-dexbench-spec):
1. Per-task prompt routing (r2 / l1 / m5) with isolated per-task episode state.
2. Automatic episode boundary detection (first call, return within 0.05 rad of any seen
   start pose after moving > 0.15 rad away, or call-cap overflow). Wall-clock silence is
   never treated as a reset.
3. Hot-reload of `submission/ctl_<task>/controller.py` on episode boundary with isolated
   per-task module namespaces so same-named helpers in two tasks never collide.
4. Strict output guard (shape (horizon, 62), all finite). Any import/init/step/shape error
   falls back to OpenWAM base rows (or repeated measured state if base fails) and records
   `fallback`. The kernel NEVER raises.
5. Off-path async recording when `KERNEL_REC` env var is set; zero disk writes in scored run.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from base_client import CAMERAS, JOINT_NAMES, BaseClient
from dexbench_policy_server import ServedPolicy

TASK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "r2": ("refrigerator", "beverage", "drink", "basket", "clutter", "shelf"),
    "l1": ("polybag", "let the boxes pass", "tote"),
    "m5": ("kit box", "empty compartment", "yellow parts bin"),
}

# Call caps: cap_s * 30 / 16 * 1.1 (+ generous margin; L1 can reach ~2000 steps)
TASK_CALL_CAPS: dict[str, int] = {
    "r2": 130,
    "l1": 260,
    "m5": 140,
}

START_RETURN_TOL_RAD = 0.05
AWAY_THRESH_RAD = 0.15


def detect_task(prompt: str | None) -> str | None:
    """Identify task ('r2', 'l1', 'm5') from instruction text; None if unknown."""
    text = (prompt or "").lower()
    for task, kws in TASK_KEYWORDS.items():
        if any(k in text for k in kws):
            return task
    return None


class Obs:
    """Controller observation view with single-call cached `obs.base()` and live R telemetry."""

    def __init__(
        self,
        images: dict[str, np.ndarray],
        state: np.ndarray,
        names: list[str],
        prompt: str,
        n: int,
        base_fn,
        live_r: float = 0.0,
    ) -> None:
        self.images = images
        self.state = state
        self.names = names
        self.prompt = prompt
        self.n = n
        self.t = n * 16.0 / 30.0
        self.live_r = float(live_r)
        self._base_fn = base_fn
        self._base_cache: np.ndarray | None = None
        self.base_called: bool = False
        self.base_seconds: float = 0.0

    def base(self) -> np.ndarray:
        if self._base_cache is None:
            t0 = time.perf_counter()
            rows = self._base_fn()
            self.base_seconds = time.perf_counter() - t0
            self.base_called = True
            self._base_cache = np.asarray(rows, dtype=np.float64)
        return self._base_cache.copy()


@dataclass
class _LoadedController:
    digest: str
    cls: Any | None
    error: str | None


@dataclass
class _TaskState:
    episode: int = -1
    call_n: int = 0
    ep_predict_s: float = 0.0
    start_poses: list[np.ndarray] = field(default_factory=list)
    went_away: bool = False
    controller: Any | None = None
    controller_error: str | None = None
    last_answer: np.ndarray | None = None
    ep_states: list[np.ndarray] = field(default_factory=list)
    ep_bases: list[np.ndarray] = field(default_factory=list)
    ep_answers: list[np.ndarray] = field(default_factory=list)


class _AsyncRecorder:
    """Background thread writer so recording never inflates predict() wall-clock R."""
    def __init__(self, rec_dir: Path) -> None:
        self.rec_dir = rec_dir
        self.rec_dir.mkdir(parents=True, exist_ok=True)
        self._q: queue.Queue = queue.Queue(maxsize=256)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="kernel-rec", daemon=True)
        self._thread.start()

    def put(self, item: tuple) -> None:
        try:
            self._q.put_nowait(item)
        except queue.Full:
            pass

    def flush(self, timeout: float = 5.0) -> None:
        deadline = time.perf_counter() + timeout
        while not self._q.empty() and time.perf_counter() < deadline:
            time.sleep(0.01)

    def _run(self) -> None:
        try:
            from PIL import Image
        except Exception:
            Image = None
        calls_path = self.rec_dir / "calls.jsonl"
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                kind = item[0]
                if kind == "call":
                    _, record, task, ep, call_n, images = item
                    with open(calls_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
                    if Image is not None and images:
                        ep_dir = self.rec_dir / f"{task}_ep{ep:03d}"
                        ep_dir.mkdir(parents=True, exist_ok=True)
                        for cam_name, arr in images.items():
                            try:
                                img_arr = np.asarray(arr, dtype=np.uint8)
                                Image.fromarray(img_arr).save(
                                    ep_dir / f"c{call_n:04d}_{cam_name}.jpg",
                                    format="JPEG",
                                    quality=88,
                                )
                            except Exception:
                                pass
                elif kind == "episode_npz":
                    _, task, ep, states, bases, answers, prompt = item
                    out = self.rec_dir / f"{task}_ep{ep:03d}.npz"
                    np.savez_compressed(
                        out,
                        state=np.asarray(states, dtype=np.float32),
                        base=np.asarray(bases, dtype=np.float32),
                        answer=np.asarray(answers, dtype=np.float32),
                        prompt=np.array(prompt),
                    )
            except Exception:
                pass
            finally:
                self._q.task_done()


def _folder_digest(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".json", ".npz"):
            if "__pycache__" in p.parts:
                continue
            rel = str(p.relative_to(folder))
            h.update(rel.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


class _PerTaskImporter:
    """Loads `ctl_<task>/controller.py` and its local helpers in an isolated namespace."""

    def __init__(self, submission_dir: Path) -> None:
        self.submission_dir = submission_dir
        self._cache: dict[str, _LoadedController] = {}

    def load_controller_cls(self, task: str) -> tuple[Any | None, str | None]:
        folder = self.submission_dir / f"ctl_{task}"
        ctl_file = folder / "controller.py"
        if not ctl_file.is_file():
            self._cache.pop(task, None)
            return None, None

        digest = _folder_digest(folder)
        cached = self._cache.get(task)
        if cached is not None and cached.digest == digest:
            return cached.cls, cached.error

        pkg_name = f"_ctl_pkg_{task}_{digest[:8]}"
        # Purge stale modules from earlier versions of this task
        stale = [k for k in sys.modules if k.startswith(f"_ctl_pkg_{task}_")]
        for k in stale:
            sys.modules.pop(k, None)

        try:
            pkg_spec = importlib.util.spec_from_loader(pkg_name, loader=None, is_package=True)
            pkg_mod = importlib.util.module_from_spec(pkg_spec)
            pkg_mod.__path__ = [str(folder)]
            pkg_mod.__file__ = str(folder / "__init__.py")
            sys.modules[pkg_name] = pkg_mod

            sub_str = str(self.submission_dir)
            if sub_str not in sys.path:
                sys.path.insert(0, sub_str)

            helper_names = []
            saved_top: dict[str, Any] = {}
            for hp in sorted(folder.glob("*.py")):
                if hp.name in ("controller.py", "__init__.py"):
                    continue
                mod_short = hp.stem
                full_name = f"{pkg_name}.{mod_short}"
                mod = importlib.util.module_from_spec(
                    importlib.util.spec_from_loader(full_name, loader=None)
                )
                mod.__file__ = str(hp)
                mod.__package__ = pkg_name
                sys.modules[full_name] = mod
                if mod_short in sys.modules:
                    saved_top[mod_short] = sys.modules[mod_short]
                sys.modules[mod_short] = mod
                helper_names.append((mod_short, full_name, hp, mod))

            try:
                for _, _, hp, mod in helper_names:
                    code = compile(hp.read_text(encoding="utf-8"), str(hp), "exec")
                    exec(code, mod.__dict__)

                ctl_full = f"{pkg_name}.controller"
                ctl_mod = importlib.util.module_from_spec(
                    importlib.util.spec_from_loader(ctl_full, loader=None)
                )
                ctl_mod.__file__ = str(ctl_file)
                ctl_mod.__package__ = pkg_name
                sys.modules[ctl_full] = ctl_mod
                ctl_code = compile(ctl_file.read_text(encoding="utf-8"), str(ctl_file), "exec")
                exec(ctl_code, ctl_mod.__dict__)
            finally:
                for mod_short, _, _, _ in helper_names:
                    if mod_short in saved_top:
                        sys.modules[mod_short] = saved_top[mod_short]
                    else:
                        sys.modules.pop(mod_short, None)
            ctl_cls = getattr(ctl_mod, "Controller", None)
            if ctl_cls is None:
                raise AttributeError(f"{ctl_file} defines no class Controller")
            self._cache[task] = _LoadedController(digest=digest, cls=ctl_cls, error=None)
            return ctl_cls, None
        except Exception as exc:
            err = f"import_error: {type(exc).__name__}: {exc}"
            self._cache[task] = _LoadedController(digest=digest, cls=None, error=err)
            return None, err


class Wrapper(ServedPolicy):
    def load(self, checkpoint, options):
        self.base = BaseClient()
        self.horizon = int(getattr(self.base, "horizon", 32))
        self.n_joints = len(JOINT_NAMES)
        self._submission_dir = Path(__file__).resolve().parent
        sub_str = str(self._submission_dir)
        if sub_str not in sys.path:
            sys.path.insert(0, sub_str)
        for mod_name in ("kinematics", "vision", "memory"):
            try:
                __import__(mod_name)
            except Exception:
                pass
        self._importer = _PerTaskImporter(self._submission_dir)
        self._tasks: dict[str, _TaskState] = {}
        self._lock = threading.Lock()
        rec_env = os.environ.get("KERNEL_REC", "").strip()
        self._rec_dir = Path(rec_env) if rec_env else None
        self._recorder = _AsyncRecorder(self._rec_dir) if self._rec_dir else None
    def info(self):
        return {
            "model_family": "openwam",
            "joint_names": JOINT_NAMES,
            "frame_hw": [360, 640],
            "camera_set": CAMERAS,
            "action_horizon": self.base.horizon,
            "action_representation": {"type": "absolute"},
        }

    def _is_new_episode(self, task: str, ts: _TaskState, state: np.ndarray) -> bool:
        if ts.episode < 0:
            return True
        cap = TASK_CALL_CAPS.get(task, 130)
        if ts.call_n >= cap:
            return True
        if ts.went_away:
            for sp in ts.start_poses:
                if float(np.max(np.abs(state - sp))) <= START_RETURN_TOL_RAD:
                    return True
        return False

    def _flush_episode(self, task: str, ts: _TaskState, prompt: str) -> None:
        if self._recorder is not None and ts.episode >= 0 and ts.ep_states:
            self._recorder.put((
                "episode_npz",
                task,
                ts.episode,
                list(ts.ep_states),
                list(ts.ep_bases),
                list(ts.ep_answers),
                prompt,
            ))

    def _load_dev_options(self, task: str) -> dict:
        if self._rec_dir is None:
            return {}
        dev_file = self._submission_dir / f"ctl_{task}" / f"dev_{task}.json"
        if not dev_file.is_file():
            return {}
        try:
            data = json.loads(dev_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _start_episode(self, task: str, ts: _TaskState, state: np.ndarray, prompt: str) -> None:
        self._flush_episode(task, ts, prompt)
        ts.episode += 1
        ts.call_n = 0
        ts.ep_predict_s = 0.0
        ts.went_away = False
        ts.last_answer = None
        ts.ep_states = []
        ts.ep_bases = []
        ts.ep_answers = []

        if not any(float(np.max(np.abs(state - sp))) <= START_RETURN_TOL_RAD for sp in ts.start_poses):
            ts.start_poses.append(state.copy())

        ctl_cls, err = self._importer.load_controller_cls(task)
        ts.controller = None
        ts.controller_error = err
        if ctl_cls is not None:
            opts = self._load_dev_options(task)
            try:
                ts.controller = ctl_cls(opts)
            except Exception as exc:
                ts.controller = None
                ts.controller_error = f"init_error: {type(exc).__name__}: {exc}"

    def _validate_rows(self, rows: Any) -> np.ndarray | None:
        try:
            arr = np.asarray(rows, dtype=np.float64)
        except Exception:
            return None
        if arr.shape != (self.horizon, self.n_joints):
            return None
        if not np.all(np.isfinite(arr)):
            return None
        return arr

    def _safe_base_predict(self, images, state: np.ndarray, prompt: str) -> tuple[np.ndarray, str | None]:
        try:
            raw = self.base.predict(images, state, prompt)
            valid = self._validate_rows(raw)
            if valid is not None:
                return valid, None
            return np.tile(state, (self.horizon, 1)), f"base_bad_shape:{getattr(raw, 'shape', type(raw).__name__)}"
        except Exception as exc:
            return np.tile(state, (self.horizon, 1)), f"base_error:{type(exc).__name__}:{exc}"

    def predict(self, images, state, prompt):
        t_start = time.perf_counter()
        state_arr = np.asarray(state, dtype=np.float64).reshape(-1)
        prompt_str = "" if prompt is None else str(prompt)

        with self._lock:
            task = detect_task(prompt_str)
            if task is None:
                t_b0 = time.perf_counter()
                rows, base_err = self._safe_base_predict(images, state_arr, prompt_str)
                base_s = time.perf_counter() - t_b0
                if self._recorder is not None:
                    self._recorder.put((
                        "call",
                        {
                            "wall_time": time.time(),
                            "task": "unknown",
                            "episode": 0,
                            "n": 0,
                            "source": "base",
                            "phase": "unknown_prompt",
                            "events": [],
                            "fallback": base_err,
                            "base_s": round(base_s, 4),
                            "total_s": round(time.perf_counter() - t_start, 4),
                            "prompt": prompt_str[:160],
                        },
                        "unknown",
                        0,
                        0,
                        images,
                    ))
                return rows

            ts = self._tasks.setdefault(task, _TaskState())
            if self._is_new_episode(task, ts, state_arr):
                self._start_episode(task, ts, state_arr, prompt_str)

            call_n = ts.call_n
            base_err_box: list[str | None] = [None]

            def _base_once() -> np.ndarray:
                r, err = self._safe_base_predict(images, state_arr, prompt_str)
                base_err_box[0] = err
                return r

            sim_covered = max(16.0 / 30.0, call_n * 16.0 / 30.0)
            live_r = ts.ep_predict_s / sim_covered if call_n > 0 else 0.0
            obs = Obs(
                images=images,
                state=state_arr.copy(),
                names=list(JOINT_NAMES),
                prompt=prompt_str,
                n=call_n,
                base_fn=_base_once,
                live_r=live_r,
            )
            fallback: str | None = None
            source = "base"
            phase = "pass_through"
            events: list[str] = []
            note: Any = None
            answer: np.ndarray | None = None

            if ts.controller is not None:
                try:
                    raw_rows, info = ts.controller.step(obs)
                    valid = self._validate_rows(raw_rows)
                    if valid is None:
                        fallback = f"bad_output_shape:{getattr(raw_rows, 'shape', type(raw_rows).__name__)}"
                    else:
                        answer = valid
                        if isinstance(info, dict):
                            source = str(info.get("source", "computed"))
                            phase = str(info.get("phase", ""))
                            evs = info.get("events", [])
                            events = [str(e) for e in evs] if isinstance(evs, (list, tuple)) else []
                            note = info.get("note")
                except Exception as exc:
                    fallback = f"step_error: {type(exc).__name__}: {exc}"
            elif ts.controller_error is not None:
                fallback = ts.controller_error

            if answer is None:
                answer = obs.base()
                source = "base"
                if base_err_box[0] and not fallback:
                    fallback = base_err_box[0]

            # Update episode-motion tracker for next boundary check
            if ts.start_poses:
                # Track whether either measured state or commanded answer moved > 0.15 rad from start
                min_dist_ans = min(float(np.max(np.abs(answer[-1] - sp))) for sp in ts.start_poses)
                min_dist_st = min(float(np.max(np.abs(state_arr - sp))) for sp in ts.start_poses)
                if min_dist_ans > AWAY_THRESH_RAD or min_dist_st > AWAY_THRESH_RAD:
                    ts.went_away = True

            ts.last_answer = answer
            ts.call_n += 1

            total_s = time.perf_counter() - t_start
            ts.ep_predict_s += total_s
            if self._recorder is not None:
                ts.ep_states.append(state_arr.astype(np.float32))
                if obs.base_called and obs._base_cache is not None:
                    ts.ep_bases.append(obs._base_cache.astype(np.float32))
                else:
                    ts.ep_bases.append(np.full((self.horizon, self.n_joints), np.nan, dtype=np.float32))
                ts.ep_answers.append(answer.astype(np.float32))
                rec = {
                    "wall_time": time.time(),
                    "task": task,
                    "episode": ts.episode,
                    "n": call_n,
                    "source": source,
                    "phase": phase,
                    "events": events,
                    "fallback": fallback,
                    "base_s": round(obs.base_seconds, 4),
                    "total_s": round(total_s, 4),
                }
                if note is not None:
                    rec["note"] = note
                self._recorder.put(("call", rec, task, ts.episode, call_n, images))

            return answer
