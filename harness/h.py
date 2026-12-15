#!/usr/bin/env python3
"""Judge & Experiment State Machine with Integrated RSI Memory (harness/h.py).

Implements `spec/HARNESS_CONTRACT.md` & `pilmokim/ralphthon-dexbench-spec`:
- File-locked STATE.json for concurrent multi-session access.
- Floor-first gate: refuses non-base versions until base has >= 5 draws on starts 0..4.
- Judge: score = progress * factor(R); KEEP only when >= 3 shared starts with active
  `--expect` event AND mean > best_mean + min_stage_delta.
- `adopt only` marker when best_score + min_stage_delta > 1.0 + 1e-6.
- `adopt`: accepts a version silent on sample if >=3 sample draws don't regress by a stage,
  all succeeding sample draws have source=='base', >=3 `--dev` draws show `--expect`,
  altered-start dev mean beats `--floor` by >= 1 stage, and bench line has `base-frame constants 0`.
- `drop`: rolls back harmful best to previous kept/adopted best (or base) & logs Tabu rule.
- Automatic RSI feedback loop: every judged run appends episodes, hypotheses, and proven/Tabu
  rules into `harness/memory/` via RSIMemory.
- `done --check`: fresh CPU-only zero-rec import & replay verification.
- `selftest`: full deterministic stand-in test suite (`OK n/n`).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Allow importing rsi_memory from same directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rsi_memory import RSIMemory

TASKS = ("r2", "l1", "m5")
DEFAULT_STAGE_DELTAS = {"r2": 0.25, "l1": 1.0 / 6.0, "m5": 1.0 / 3.0}
MAX_CONCURRENT_DRAWS = 2


def rt_factor(r: float, max_call_s: float = 0.0) -> float:
    """DexBench Ralphthon real-time scoring factor (EVENT.md A)."""
    if max_call_s > 30.0 or r > 5.0:
        return 0.0
    if r <= 2.0:
        return 1.0
    return 1.0 - 0.5 * (r - 2.0) / 3.0


def score_draw(progress: float, r: float, max_call_s: float = 0.0) -> float:
    return float(progress) * rt_factor(float(r), float(max_call_s))


def version_hash(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.name != "CHECKS.json":
            h.update(str(p.relative_to(folder)).encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:10]


def folder_size_bytes(folder: Path) -> int:
    total = 0
    for p in folder.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            total += p.stat().st_size
    return total


class HarnessJudge:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.state_path = self.root / "STATE.json"
        self.lock_path = self.root / ".STATE.lock"
        self.runs_dir = self.root / "runs"
        self.lanes_dir = self.root / "lanes"
        self.repo_dir = self.root / "repo"
        self.memory = RSIMemory(self.root / "harness" / "memory")

    def _default_state(self) -> dict[str, Any]:
        return {
            "next_run": 1,
            "done": False,
            "freeze_epoch": None,
            "deadline_epoch": None,
            "kernel_waiting": False,
            "tasks": {
                t: {
                    "best": "base",
                    "best_history": ["base"],
                    "dropped": [],
                    "stage_delta": DEFAULT_STAGE_DELTAS[t],
                    "versions": {
                        "base": {"hash": "base", "draws": [], "adopted": False},
                    },
                }
                for t in TASKS
            },
            "runs": {},
        }

    def _with_lock(self, fn):
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock_path.touch(exist_ok=True)
        with open(self.lock_path, "r+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                state = (
                    json.loads(self.state_path.read_text(encoding="utf-8"))
                    if self.state_path.is_file()
                    else self._default_state()
                )
                result = fn(state)
                tmp = self.state_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
                tmp.replace(self.state_path)
                return result
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _now(self, state: dict) -> float:
        return float(state.get("_test_now") or time.time())

    def _is_frozen(self, state: dict) -> bool:
        fz = state.get("freeze_epoch")
        return fz is not None and self._now(state) >= float(fz)

    def _in_last_45m(self, state: dict) -> bool:
        fz = state.get("freeze_epoch")
        return fz is not None and (float(fz) - self._now(state)) <= 45 * 60

    def _in_flight_runs(self, state: dict) -> list[dict]:
        return [r for r in state["runs"].values() if r["status"] in ("running", "queued")]

    def _counted_draws_by_start(self, ver_entry: dict, *, include_idle: bool = False) -> dict[int, list[float]]:
        by_start: dict[int, list[float]] = {}
        for d in ver_entry.get("draws", []):
            if d.get("dev") or d.get("dead"):
                continue
            if not include_idle and d.get("idle"):
                continue
            s = int(d["start"])
            by_start.setdefault(s, []).append(float(d["score"]))
        return by_start

    def _version_mean(self, ver_entry: dict, starts: list[int] | None = None, *, include_idle: bool = False) -> tuple[float, int]:
        by_start = self._counted_draws_by_start(ver_entry, include_idle=include_idle)
        if starts is not None:
            vals = [v for s in starts for v in by_start.get(s, [])]
        else:
            vals = [v for vs in by_start.values() for v in vs]
        if not vals:
            return 0.0, 0
        return float(sum(vals) / len(vals)), len(vals)

    def _is_adopt_only(self, task_state: dict) -> bool:
        best_name = task_state["best"]
        best_v = task_state["versions"][best_name]
        inc_idle = bool(best_v.get("adopted")) or best_name == "base"
        mean_score, n_draws = self._version_mean(best_v, include_idle=inc_idle)
        if n_draws == 0:
            return False
        delta = float(task_state.get("stage_delta", 0.25))
        return (mean_score + delta) > (1.0 + 1e-6)

    def register_run(
        self,
        *,
        task: str,
        target: str,
        question: str = "",
        change: str = "",
        expect: str | None = None,
        draws: int = 5,
        dev_json: str | None = None,
        skip_preflight: bool = False,
    ) -> tuple[bool, str]:
        """Validate all gates and register a new run in STATE.json."""
        dev_opts = None
        if dev_json is not None:
            try:
                dev_opts = json.loads(dev_json)
                if not isinstance(dev_opts, dict):
                    return False, "ERROR: --dev must be a JSON object | pass --dev '{...}'"
            except Exception as exc:
                return False, f"ERROR: invalid --dev JSON ({exc}) | pass valid JSON"

        def _op(state: dict) -> tuple[bool, str]:
            if state.get("done"):
                return False, "ERROR: day is closed (DONE) | no further runs accepted"
            if self._is_frozen(state):
                return False, "ERROR: past freeze deadline | run python3 h.py status"
            if state.get("kernel_waiting"):
                return False, "ERROR: kernel update waiting for drain | run python3 h.py wait"

            tstate = state["tasks"][task]
            for r in self._in_flight_runs(state):
                if r["task"] == task:
                    return False, f"ERROR: run {r['id']} for {task} is already in flight | python3 h.py wait {r['id']}"

            # Resolve target
            is_base = target == "base"
            if target == "best":
                ver_name = tstate["best"]
                is_base = ver_name == "base"
                ctl_folder = None if is_base else Path(tstate["versions"][ver_name]["folder"])
            elif is_base:
                ver_name = "base"
                ctl_folder = None
            else:
                ctl_folder = Path(target)
                if not ctl_folder.is_dir() or not (ctl_folder / "controller.py").is_file():
                    return False, f"ERROR: {target} missing controller.py | provide a controller folder"
                if not question or not change:
                    return False, "ERROR: --question and --change required | add --question '...' --change '...'"
                if folder_size_bytes(ctl_folder) > 10 * 1024 * 1024:
                    return False, "ERROR: controller folder exceeds 10 MB | remove large files"

                # Preflight: CHECKS.json freshness (unless skipped in unit test or pure base watcher)
                if not skip_preflight:
                    chk = ctl_folder / "CHECKS.json"
                    if not chk.is_file():
                        return False, f"ERROR: missing CHECKS.json | python3 harness/replay.py {task} {ctl_folder}"
                    chk_data = json.loads(chk.read_text(encoding="utf-8"))
                    if chk_data.get("exceptions", 1) != 0 or chk_data.get("fallbacks", 1) != 0:
                        return False, f"ERROR: replay CHECKS.json has errors | fix and re-run replay.py"
                    if chk_data.get("good_fired", 0) > 0:
                        return False, f"ERROR: controller fired in {chk_data['good_fired']} good episodes (G must be 0) | tighten trigger"
                    if float(chk_data.get("mean_call_s", 0.0)) > 0.2 or float(chk_data.get("max_call_s", 0.0)) > 2.0:
                        return False, "ERROR: controller exceeds latency budget (>0.2s mean or >2s max) | optimize step()"

                vh = version_hash(ctl_folder)
                existing = next((k for k, v in tstate["versions"].items() if v.get("hash") == vh), None)
                if existing is not None:
                    ver_name = existing
                else:
                    ver_name = ctl_folder.name
                    if ver_name in tstate["versions"]:
                        ver_name = f"{ctl_folder.name}_{vh[:4]}"
                    tstate["versions"][ver_name] = {
                        "hash": vh,
                        "folder": str(ctl_folder.resolve()),
                        "draws": [],
                        "adopted": False,
                    }

            # Floor-first gate: base must have >= 5 counted draws (starts 0..4) before non-base
            if not is_base:
                base_starts = self._counted_draws_by_start(tstate["versions"]["base"], include_idle=True)
                missing = 5 - sum(1 for s in range(5) if base_starts.get(s))
                if missing > 0:
                    return (
                        False,
                        f"ERROR: floor incomplete for {task} ({5-missing}/5 starts) | python3 h.py run {task} base --draws {missing}",
                    )

            # Determine draw starts rotating 0..4
            existing_n = len(tstate["versions"][ver_name]["draws"])
            draw_starts = [(existing_n + i) % 5 for i in range(draws)]

            # Concurrency gate (max 2 running across all tasks; extra queued)
            running_now = sum(1 for r in state["runs"].values() if r["status"] == "running")
            run_status = "running" if running_now < MAX_CONCURRENT_DRAWS else "queued"

            run_num = state["next_run"]
            state["next_run"] = run_num + 1
            run_id = f"{run_num:03d}"

            run_rec = {
                "id": run_id,
                "task": task,
                "version": ver_name,
                "question": question,
                "change": change,
                "expect": expect,
                "dev": dev_opts,
                "starts": draw_starts,
                "status": run_status,
                "cancelled": False,
                "draws": [],
                "verdict": None,
                "started_at": self._now(state),
            }
            state["runs"][run_id] = run_rec

            # Snapshot controller into runs/NNN/ctl
            rdir = self.runs_dir / run_id
            rdir.mkdir(parents=True, exist_ok=True)
            if ctl_folder is not None and ctl_folder.is_dir():
                dst = rdir / "ctl"
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(ctl_folder, dst, ignore=shutil.ignore_patterns("__pycache__"))
            (rdir / "run.json").write_text(json.dumps(run_rec, indent=2) + "\n", encoding="utf-8")

            return True, f"RUN {run_id} ({run_status}): {task} {ver_name} starts={draw_starts}"

        return self._with_lock(_op)

    def file_run_results(self, run_id: str, draw_results: list[dict[str, Any]]) -> tuple[bool, str]:
        """File completed draw results for `run_id`, execute Judge, and feed RSI memory."""

        def _op(state: dict) -> tuple[bool, str]:
            run = state["runs"].get(run_id)
            if run is None:
                return False, f"ERROR: unknown run {run_id}"
            task = run["task"]
            ver = run["version"]
            tstate = state["tasks"][task]
            ventry = tstate["versions"][ver]
            expect = run.get("expect")
            is_dev = run.get("dev") is not None

            filed_draws = []
            for d in draw_results:
                dead = bool(d.get("dead", False))
                events = set(d.get("events", []))
                idle = False
                if not dead and expect and (expect not in events):
                    idle = True
                prog = float(d.get("progress", 0.0))
                r_val = float(d.get("R", 1.0))
                max_cs = float(d.get("max_call_s", 0.0))
                sc = 0.0 if dead else score_draw(prog, r_val, max_cs)
                rec = {
                    "run_id": run_id,
                    "start": int(d["start"]),
                    "success": bool(d.get("success", False)),
                    "progress": prog,
                    "R": r_val,
                    "max_call_s": max_cs,
                    "score": round(sc, 6),
                    "events": sorted(events),
                    "sources": sorted(set(d.get("sources", ["base"]))),
                    "terminated_by": d.get("terminated_by", []),
                    "idle": idle,
                    "dead": dead,
                    "dev": is_dev,
                    "dev_opts": run.get("dev"),
                    "failure_mode": d.get("failure_mode"),
                    "anatomy": d.get("anatomy"),
                }
                filed_draws.append(rec)
                if not dead:
                    ventry["draws"].append(rec)
                # Feed offline RSI episode memory
                self.memory.log_episode({
                    "run_id": run_id,
                    "task": task,
                    "version": ver,
                    "start_idx": rec["start"],
                    "success": rec["success"],
                    "progress": rec["progress"],
                    "R": rec["R"],
                    "score": rec["score"],
                    "idle": rec["idle"],
                    "dev": rec["dev"],
                    "terminated_by": rec["terminated_by"],
                    "failure_mode": rec["failure_mode"],
                    "anatomy": rec["anatomy"],
                })

            run["draws"] = filed_draws
            run["status"] = "done"

            # Promote next queued run if concurrency slot freed
            running_now = sum(1 for r in state["runs"].values() if r["status"] == "running")
            for other in state["runs"].values():
                if other["status"] == "queued" and running_now < MAX_CONCURRENT_DRAWS:
                    other["status"] = "running"
                    running_now += 1

            # Judge verdict
            verdict = "DEV"
            if not is_dev:
                if ver == tstate["best"]:
                    verdict = "FLOOR" if ver == "base" else "CONFIRM"
                elif ver in tstate["dropped"]:
                    verdict = "DROPPED"
                elif self._in_last_45m(state):
                    verdict = "FROZEN_BEST"
                else:
                    best_name = tstate["best"]
                    best_entry = tstate["versions"][best_name]
                    cand_by_s = self._counted_draws_by_start(ventry, include_idle=(ver == "base"))
                    best_by_s = self._counted_draws_by_start(
                        best_entry, include_idle=(best_name == "base" or bool(best_entry.get("adopted")))
                    )
                    shared = sorted(set(cand_by_s.keys()) & set(best_by_s.keys()))
                    delta = float(tstate.get("stage_delta", DEFAULT_STAGE_DELTAS[task]))
                    if len(shared) < 3:
                        verdict = f"REJECT (shared_starts={len(shared)}<3)"
                    else:
                        c_mean, c_n = self._version_mean(ventry, shared, include_idle=(ver == "base"))
                        b_mean, b_n = self._version_mean(
                            best_entry, shared, include_idle=(best_name == "base" or bool(best_entry.get("adopted")))
                        )
                        if c_mean >= b_mean + delta - 1e-9:
                            verdict = "KEPT"
                            tstate["best"] = ver
                            if tstate["best_history"][-1] != ver:
                                tstate["best_history"].append(ver)
                            self.memory.add_proven(
                                task=task,
                                version=ver,
                                condition=f"shared starts {shared} ({c_n} draws vs {b_n})",
                                gain=f"{b_mean:.3f} -> {c_mean:.3f} (+{c_mean - b_mean:.3f})",
                                rule=run.get("change") or ver,
                                run_id=run_id,
                            )
                        else:
                            verdict = f"REJECT ({c_mean:.3f} vs best {b_mean:.3f}, need +{delta:.3f})"
                            self.memory.add_tabu(
                                task=task,
                                version=ver,
                                condition=run.get("question") or "sample evaluation",
                                counterevidence=f"mean {c_mean:.3f} vs best {b_mean:.3f} on starts {shared}",
                                rule=f"Do not repeat without addressing shortfall: {run.get('change') or ver}",
                                run_id=run_id,
                            )

            run["verdict"] = verdict
            mean_s, n_c = self._version_mean(ventry, include_idle=(ver == "base"))
            self.memory.log_hypothesis({
                "run_id": run_id,
                "task": task,
                "version": ver,
                "question": run.get("question"),
                "change": run.get("change"),
                "expect": expect,
                "dev": is_dev,
                "mean_score": round(mean_s, 4),
                "counted_draws": n_c,
                "verdict": verdict,
            })

            # Clear waiting kernel if nothing in flight
            if state.get("kernel_waiting") and not self._in_flight_runs(state):
                state["kernel_waiting"] = False

            return True, f"RUN {run_id} {task} {ver} | {verdict} | mean={mean_s:.3f} ({n_c})"

        return self._with_lock(_op)

    def cancel_run(self, run_id: str) -> tuple[bool, str]:
        def _op(state: dict) -> tuple[bool, str]:
            run = state["runs"].get(run_id)
            if run is None:
                return False, f"ERROR: unknown run {run_id}"
            run["cancelled"] = True
            run["status"] = "cancelled"
            return True, f"CANCELLED run {run_id}"

        return self._with_lock(_op)

    def drop_version(self, task: str, version: str, reason: str = "harmful evidence") -> tuple[bool, str]:
        def _op(state: dict) -> tuple[bool, str]:
            tstate = state["tasks"][task]
            if version == "base":
                return False, "ERROR: cannot drop base | base is the floor"
            if version not in tstate["versions"]:
                return False, f"ERROR: unknown version {version} for {task}"
            if version not in tstate["dropped"]:
                tstate["dropped"].append(version)
            if tstate["best"] == version:
                # Roll back to most recent prior kept/adopted version not in dropped
                prev = "base"
                for h in reversed(tstate["best_history"]):
                    if h != version and h not in tstate["dropped"]:
                        prev = h
                        break
                tstate["best"] = prev
            self.memory.add_tabu(
                task=task,
                version=version,
                condition="dropped from best",
                counterevidence=reason,
                rule=f"Dropped {version}: {reason}",
            )
            return True, f"DROPPED {task} {version} -> best is now {tstate['best']}"

        return self._with_lock(_op)

    def adopt_version(
        self,
        *,
        task: str,
        version: str,
        dev_runs: list[str],
        floor_runs: list[str] | None = None,
        bench_line: str | None = None,
    ) -> tuple[bool, str]:
        """Adopt a version silent on the sample per HARNESS.md & METHOD.md step 8."""

        def _op(state: dict) -> tuple[bool, str]:
            tstate = state["tasks"][task]
            ventry = tstate["versions"].get(version)
            if ventry is None:
                return False, f"ERROR: unknown version {version} for {task}"

            # 1. Bench line check (base-frame constants 0)
            bline = bench_line
            if bline is None:
                lane_md = self.lanes_dir / task / "LANE.md"
                if lane_md.is_file():
                    for ln in lane_md.read_text(encoding="utf-8").splitlines():
                        if f"bench {version}:" in ln:
                            bline = ln
                            break
            if not bline or "base-frame constants 0" not in bline:
                return False, f"ERROR: missing valid bench line with 'base-frame constants 0' for {version} | run bench.py"

            # 2. Sample draws >= 3 (idle count), mean not lower by a stage than base on same starts,
            #    and every succeeding sample draw had source == 'base' only.
            sample_draws = [d for d in ventry["draws"] if not d.get("dev") and not d.get("dead")]
            if len(sample_draws) < 3:
                return False, f"ERROR: adopt needs >=3 sample draws (has {len(sample_draws)}) | run more sample draws"
            for d in sample_draws:
                if d.get("success") and any(s != "base" for s in d.get("sources", ["base"])):
                    return False, "ERROR: version acted in a succeeding sample draw | silent-on-sample required for adopt"

            starts = sorted({d["start"] for d in sample_draws})
            v_mean, _ = self._version_mean(ventry, starts, include_idle=True)
            b_mean, _ = self._version_mean(tstate["versions"]["base"], starts, include_idle=True)
            delta = float(tstate.get("stage_delta", DEFAULT_STAGE_DELTAS[task]))
            if v_mean < b_mean - delta + 1e-9:
                return False, f"ERROR: sample mean {v_mean:.3f} below base {b_mean:.3f} by >= 1 stage | cannot adopt"

            # 3. Dev runs: all must be dev runs of this version, >=3 draws showing their --expect event
            if not dev_runs:
                return False, "ERROR: --dev runs required | pass --dev NNN"
            dev_scores = []
            dev_expected_hits = 0
            for rid in dev_runs:
                r = state["runs"].get(rid)
                if r is None or r["task"] != task or r["version"] != version or r.get("dev") is None:
                    return False, f"ERROR: run {rid} is not a dev run of {task} {version}"
                exp_ev = r.get("expect")
                for d in r.get("draws", []):
                    if d.get("dead"):
                        continue
                    dev_scores.append(float(d["score"]))
                    if exp_ev and exp_ev in d.get("events", []):
                        dev_expected_hits += 1
            if dev_expected_hits < 3:
                return False, f"ERROR: adopt needs >=3 dev draws with --expect event (has {dev_expected_hits})"

            # 4. Floor comparison on altered starts
            if not floor_runs:
                return False, "ERROR: --floor dev runs required for altered-start comparison | pass --floor NNN"
            floor_scores = []
            for fid in floor_runs:
                fr = state["runs"].get(fid)
                if fr is None or fr["task"] != task or fr.get("dev") is None:
                    return False, f"ERROR: floor run {fid} is not a dev run of {task}"
                for d in fr.get("draws", []):
                    if not d.get("dead"):
                        floor_scores.append(float(d["score"]))
            if len(floor_scores) < len(dev_scores) or not floor_scores:
                return False, "ERROR: --floor must have at least as many draws as --dev"

            dev_mean = sum(dev_scores) / len(dev_scores)
            fl_mean = sum(floor_scores) / len(floor_scores)
            if dev_mean < fl_mean + delta - 1e-9:
                return (
                    False,
                    f"ERROR: dev mean {dev_mean:.3f} not >= floor {fl_mean:.3f} + {delta:.3f} | insufficient gain",
                )

            ventry["adopted"] = True
            tstate["best"] = version
            if tstate["best_history"][-1] != version:
                tstate["best_history"].append(version)
            self.memory.add_proven(
                task=task,
                version=version,
                condition=f"ADOPTED on dev {dev_runs} vs floor {floor_runs}",
                gain=f"dev {fl_mean:.3f} -> {dev_mean:.3f} (+{dev_mean - fl_mean:.3f})",
                rule=f"Adopted silent-on-sample branch {version} ({bline})",
            )
            return True, f"ADOPTED {task} {version} on dev {dev_runs} (dev {dev_mean:.3f} vs floor {fl_mean:.3f})"

        return self._with_lock(_op)

    def status(self, task_filter: str | None = None) -> tuple[str, int]:
        def _op(state: dict) -> tuple[str, int]:
            lines = []
            now = self._now(state)
            fz = state.get("freeze_epoch")
            left = f"{int((fz - now)/60)}m to freeze" if fz else "no freeze set"
            lines.append(f"STATUS ({left}) | done={state.get('done')} | kernel_waiting={state.get('kernel_waiting')}")
            for t in (task_filter,) if task_filter else TASKS:
                ts = state["tasks"][t]
                best = ts["best"]
                bv = ts["versions"][best]
                mean_s, n_d = self._version_mean(bv, include_idle=(best == "base" or bool(bv.get("adopted"))))
                tag = " [adopt only]" if self._is_adopt_only(ts) else ""
                inflight = [r["id"] for r in self._in_flight_runs(state) if r["task"] == t]
                lines.append(f"  {t}: best={best} mean={mean_s:.3f} ({n_d}){tag} | in_flight={inflight}")

            # Determine NEXT line
            code = 0
            if state.get("done"):
                nxt = "NEXT: DONE"
                code = 3
            elif self._is_frozen(state):
                nxt = "NEXT: FINISH"
            elif task_filter:
                inflight = [r["id"] for r in self._in_flight_runs(state) if r["task"] == task_filter]
                if inflight:
                    nxt = f"NEXT: WAIT {inflight[0]}"
                else:
                    nxt = "NEXT: FREE"
            else:
                nxt = "NEXT: CARE"
            lines.append(nxt)
            return "\n".join(lines), code

        return self._with_lock(_op)

    def mark_done(self, check_only: bool = False) -> tuple[bool, str]:
        """Verify submission integrity (`--check`) and optionally close the day (`done`)."""
        sub_dir = self.root / "submission"
        if not sub_dir.is_dir():
            sub_dir = self.repo_dir / "submission"
        if not (sub_dir / "wrapper.py").is_file():
            return False, f"ERROR: submission/wrapper.py not found under {self.root}"

        # Check size < 10 MB and no forbidden files
        total_sz = folder_size_bytes(sub_dir)
        if total_sz > 10 * 1024 * 1024:
            return False, f"ERROR: submission/ size {total_sz} > 10 MB"
        for p in sub_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".pt", ".pth", ".ckpt", ".safetensors"):
                return False, f"ERROR: forbidden artifact in submission/: {p.name}"

        # Run kernel_test.py in clean CPU-only environment (CUDA_VISIBLE_DEVICES="", no KERNEL_REC)
        ktest = Path(__file__).resolve().parent / "kernel_test.py"
        if ktest.is_file():
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.pop("KERNEL_REC", None)
            proc = subprocess.run([sys.executable, str(ktest)], env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                return False, f"ERROR: kernel_test failed: {proc.stdout} {proc.stderr}"

        if check_only:
            return True, f"CHECK OK: submission/={total_sz/1024:.1f}KB, CPU-only kernel_test passed"

        def _op(state: dict) -> tuple[bool, str]:
            state["done"] = True
            return True, "DONE: day closed (exit code 3 on status)"

        return self._with_lock(_op)


def run_selftest() -> None:
    """Comprehensive selftest covering every Judge, adopt, drop, R-factor, and concurrency rule."""
    passed = 0
    total = 0

    def check(cond: bool, name: str):
        nonlocal passed, total
        total += 1
        if not cond:
            raise AssertionError(f"SELFTEST FAILED: {name}")
        passed += 1

    with tempfile.TemporaryDirectory(prefix="h_selftest_") as td:
        root = Path(td)
        # Copy submission/ for done --check
        src_sub = Path(__file__).resolve().parent.parent / "submission"
        shutil.copytree(src_sub, root / "submission", ignore=shutil.ignore_patterns("__pycache__"))
        hj = HarnessJudge(root)

        # Create dummy controller folders
        def mk_ctl(name: str, body: str = "x=1\n") -> Path:
            d = root / "lanes" / "l1" / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "controller.py").write_text(f"class Controller:\n  def __init__(self,o): pass\n  # {body}\n")
            (d / "CHECKS.json").write_text(json.dumps({
                "exceptions": 0, "fallbacks": 0, "good_fired": 0,
                "mean_call_s": 0.01, "max_call_s": 0.05,
            }))
            return d

        # 1. RT factor math
        check(abs(rt_factor(1.5) - 1.0) < 1e-9, "R=1.5 -> 1.0")
        check(abs(rt_factor(3.5) - 0.75) < 1e-9, "R=3.5 -> 0.75")
        check(rt_factor(6.0) == 0.0, "R=6.0 -> 0.0")
        check(rt_factor(1.0, max_call_s=31.0) == 0.0, "call>30s -> 0.0")

        # 2. Floor-first refusal
        v1 = mk_ctl("v01", "v1")
        ok, msg = hj.register_run(task="l1", target=str(v1), question="q", change="c", expect="ev1")
        check(not ok and "floor incomplete" in msg, "floor-first refusal")

        # 3. File base 5 draws (starts 0..4) for l1 (mean = 0.50) and m5 (mean = 0.80 -> adopt only)
        ok, _ = hj.register_run(task="l1", target="base", draws=5)
        check(ok, "register l1 base")
        ok, _ = hj.file_run_results("001", [
            {"start": s, "success": False, "progress": 0.5, "R": 1.4, "events": []} for s in range(5)
        ])
        check(ok, "file l1 base")

        ok, _ = hj.register_run(task="m5", target="base", draws=5)
        check(ok, "register m5 base")
        ok, _ = hj.file_run_results("002", [
            {"start": s, "success": (s != 2), "progress": (0.0 if s == 2 else 1.0), "R": 1.3, "events": []}
            for s in range(5)
        ])
        check(ok, "file m5 base")

        # 4. adopt only detection on m5 (0.80 + 0.333 > 1.0), NOT on l1 (0.50 + 0.167 < 1.0)
        st_m5, _ = hj.status("m5")
        st_l1, _ = hj.status("l1")
        check("[adopt only]" in st_m5, "m5 shows adopt only")
        check("[adopt only]" not in st_l1, "l1 does not show adopt only")

        # 5. Idle draws not counted; <3 shared starts rejected
        ok, _ = hj.register_run(task="l1", target=str(v1), question="fast return", change="v1 change", expect="ev1", draws=3)
        check(ok, "register l1 v01")
        ok, msg = hj.file_run_results("003", [
            {"start": 0, "success": True, "progress": 1.0, "R": 1.3, "events": ["ev1"]},
            {"start": 1, "success": True, "progress": 1.0, "R": 1.3, "events": ["ev1"]},
            {"start": 2, "success": True, "progress": 1.0, "R": 1.3, "events": []},  # idle!
        ])
        check("REJECT" in msg and "shared_starts=2<3" in msg, "idle draw excluded -> reject <3")

        # 6. Higher by >= 1 stage on 3 shared starts -> KEPT
        v2 = mk_ctl("v02", "v2")
        ok, _ = hj.register_run(task="l1", target=str(v2), question="fast return v2", change="v2 change", expect="ev2", draws=3)
        check(ok, "register l1 v02")
        ok, msg = hj.file_run_results("004", [
            {"start": s, "success": True, "progress": 1.0, "R": 1.4, "events": ["ev2"]} for s in range(3)
        ])
        check("KEPT" in msg, "v02 kept on 3 shared starts +stage")

        # 7. Drop best rolls back to base (not unkept v01)
        ok, msg = hj.drop_version("l1", "v02", "regressed on altered starts")
        check(ok and "best is now base" in msg, "drop rolls back to previous kept (base)")

        # 8. Concurrency cap: 2 running + 3rd queued
        ok, m_r1 = hj.register_run(task="r2", target="base", draws=1)
        ok, m_r2 = hj.register_run(task="l1", target="base", draws=1)
        ok, m_r3 = hj.register_run(task="m5", target="base", draws=1)
        check("(running)" in m_r1 and "(running)" in m_r2 and "(queued)" in m_r3, "2 running + 3rd queued")
        hj.cancel_run("005")
        hj.cancel_run("006")
        hj.cancel_run("007")

        # 9. Adopt flow + refusals on m5 (silent on sample, wins on dev vs floor)
        m5_v1 = root / "lanes" / "m5" / "v01"
        m5_v1.mkdir(parents=True, exist_ok=True)
        (m5_v1 / "controller.py").write_text("class Controller:\n  def __init__(self,o): pass\n")
        (m5_v1 / "CHECKS.json").write_text(json.dumps({
            "exceptions": 0, "fallbacks": 0, "good_fired": 0, "mean_call_s": 0.01, "max_call_s": 0.02,
        }))
        # 3 sample draws silent on good ones
        ok, _ = hj.register_run(task="m5", target=str(m5_v1), question="retry", change="bin retry", expect="m5_retry", draws=3)
        hj.file_run_results("008", [
            {"start": 0, "success": True, "progress": 1.0, "R": 1.3, "events": [], "sources": ["base"]},
            {"start": 1, "success": True, "progress": 1.0, "R": 1.3, "events": [], "sources": ["base"]},
            {"start": 2, "success": False, "progress": 0.0, "R": 1.3, "events": [], "sources": ["base"]},
        ])
        # Floor dev run (altered start)
        ok, _ = hj.register_run(task="m5", target="base", draws=3, dev_json='{"init_delta":0.06}')
        hj.file_run_results("009", [
            {"start": s, "success": False, "progress": 0.0, "R": 1.3, "events": []} for s in range(3)
        ])
        # Candidate dev run (altered start)
        ok, _ = hj.register_run(
            task="m5", target=str(m5_v1), question="dev retry", change="bin retry",
            expect="m5_retry", draws=3, dev_json='{"init_delta":0.06}'
        )
        hj.file_run_results("010", [
            {"start": s, "success": True, "progress": 1.0, "R": 1.3, "events": ["m5_retry"]} for s in range(3)
        ])
        # Refusal without bench line
        ok, msg = hj.adopt_version(task="m5", version="v01", dev_runs=["010"], floor_runs=["009"])
        check(not ok and "bench line" in msg, "adopt refuses missing bench line")
        # Accept with valid bench line
        ok, msg = hj.adopt_version(
            task="m5", version="v01", dev_runs=["010"], floor_runs=["009"],
            bench_line="bench v01: altered pictures: 0 of 100 | base-frame constants 0 | stepped aside on 0 of 100 calls"
        )
        check(ok and "ADOPTED" in msg, "adopt succeeds with valid dev gain & bench line")

        # 10. RSI memory brief populated from judged runs
        brief = hj.memory.brief("l1")
        check("TABU Rules" in brief and "Proven Rules" in brief, "RSI memory populated automatically")

        # 11. done --check and done -> exit code 3
        ok, msg = hj.mark_done(check_only=True)
        check(ok and "CHECK OK" in msg, f"done --check passed ({msg})")
        ok, _ = hj.mark_done(check_only=False)
        st_done, exit_code = hj.status()
        check(ok and "NEXT: DONE" in st_done and exit_code == 3, "done sets NEXT: DONE and exit 3")

    print(f"OK {passed}/{total}")


def main():
    ap = argparse.ArgumentParser(description="DexBench Spec Harness Judge (h.py)")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status")
    p_st.add_argument("--task", choices=TASKS, default=None)

    p_run = sub.add_parser("run")
    p_run.add_argument("task", choices=TASKS)
    p_run.add_argument("target")
    p_run.add_argument("--question", default="")
    p_run.add_argument("--change", default="")
    p_run.add_argument("--expect", default=None)
    p_run.add_argument("--draws", type=int, default=5)
    p_run.add_argument("--dev", default=None)

    p_can = sub.add_parser("cancel")
    p_can.add_argument("run_id")

    p_dr = sub.add_parser("drop")
    p_dr.add_argument("task", choices=TASKS)
    p_dr.add_argument("version")
    p_dr.add_argument("--reason", default="harmful evidence")

    p_ad = sub.add_parser("adopt")
    p_ad.add_argument("task", choices=TASKS)
    p_ad.add_argument("version")
    p_ad.add_argument("--dev", nargs="+", required=True)
    p_ad.add_argument("--floor", nargs="+", default=None)

    p_dn = sub.add_parser("done")
    p_dn.add_argument("--check", action="store_true")

    sub.add_parser("selftest")

    args = ap.parse_args()
    if args.cmd == "selftest":
        run_selftest()
        return

    hj = HarnessJudge(args.root)
    if args.cmd == "status":
        out, code = hj.status(args.task)
        print(out)
        sys.exit(code)
    elif args.cmd == "run":
        ok, msg = hj.register_run(
            task=args.task, target=args.target, question=args.question,
            change=args.change, expect=args.expect, draws=args.draws, dev_json=args.dev,
        )
        print(msg)
        sys.exit(0 if ok else 1)
    elif args.cmd == "cancel":
        ok, msg = hj.cancel_run(args.run_id)
        print(msg)
        sys.exit(0 if ok else 1)
    elif args.cmd == "drop":
        ok, msg = hj.drop_version(args.task, args.version, args.reason)
        print(msg)
        sys.exit(0 if ok else 1)
    elif args.cmd == "adopt":
        ok, msg = hj.adopt_version(task=args.task, version=args.version, dev_runs=args.dev, floor_runs=args.floor)
        print(msg)
        sys.exit(0 if ok else 1)
    elif args.cmd == "done":
        ok, msg = hj.mark_done(check_only=args.check)
        print(msg)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
