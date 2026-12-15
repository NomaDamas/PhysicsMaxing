#!/usr/bin/env python3
"""Fixed Ground-Truth Autoresearch Evaluator (autoresearch/evaluate.py).

Read-only analog of Karpathy's `prepare.py` for DexBench Track 2.
Runs in ~2 seconds on CPU and outputs a canonical Karpathy-style summary block:
  ---
  val_loss:            0.169400
  status_gate:         PASS
  unaddressed_fails:   1/4
  clean_good_false:    0/6
  perturb_good_false:  0/12
  est_r2_R:            1.970
  mean_call_ms:        1.12
  max_call_ms:         5.40
  base_frame_consts:   0
  ctl_loc:             245
  eval_seconds:        1.82
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))
from bench import audit_base_frame_constants
from replay import replay_controller

# Measured Exp 0 OpenWAM baseline R2 real-time ratio (5/5 success, R=2.341)
EXP0_R2_BASE_R = 2.341

def _count_nonblank_loc(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#"))


def _run_shifted_stance_stress(task: str, ctl_dir: Path, pack_dir: Path, deltas: tuple[float, ...] = (-0.08, -0.04, 0.04, 0.08)) -> dict[str, Any]:
    """Perturb arm joint trajectories by constant stance/pose offsets (+-0.04, +-0.08 rad) on every
      1. zero exceptions / fallbacks
      2. zero false firings on GOOD episodes (tests generalization to unseen start poses!)
    """
    ep_files = sorted(pack_dir.glob("ep*.npz"))
    exceptions = 0
    fallbacks = 0
    good_total = 0
    good_false_fires = 0

    with tempfile.TemporaryDirectory(prefix=f"stress_{task}_") as td:
        td_p = Path(td)
        for d_idx, delta in enumerate(deltas):
            p_dir = td_p / f"d{d_idx}"
            p_dir.mkdir()
            for ep_npz in ep_files:
                meta = json.loads(ep_npz.with_suffix(".json").read_text(encoding="utf-8"))
                data = np.load(ep_npz, allow_pickle=True)
                st = np.asarray(data["state"], dtype=np.float64).copy()
                bs = np.asarray(data["base"], dtype=np.float64).copy()
                # Shift shoulder/arm joints slightly across the entire episode to simulate shifted stance
                arm_slice = slice(0, 7) if task in ("l1", "m5") else slice(7, 14)
                st[:, arm_slice] += delta
                bs[:, :, arm_slice] += delta
                np.savez_compressed(
                    p_dir / ep_npz.name,
                    state=st.astype(np.float32),
                    base=bs.astype(np.float32),
                    sent=bs.astype(np.float32),
                    prompt=data["prompt"],
                )
                (p_dir / ep_npz.with_suffix(".json").name).write_text(json.dumps(meta), encoding="utf-8")

            s = replay_controller(REPO_ROOT, task, ctl_dir, p_dir, write_checks=False)
            exceptions += int(s["exceptions"])
            fallbacks += int(s["fallbacks"])
            good_total += int(s["good_episodes"])
            good_false_fires += int(s["good_fired"])

    return {
        "exceptions": exceptions,
        "fallbacks": fallbacks,
        "good_total": good_total,
        "good_false_fires": good_false_fires,
    }


def evaluate_all() -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Kernel unit tests (CPU-only, clean env)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("KERNEL_REC", None)
    kproc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "harness" / "kernel_test.py")],
        env=env,
        capture_output=True,
        text=True,
    )
    kernel_ok = kproc.returncode == 0

    # 2. Replay + static audit + shifted-stance stress across L1, M5, R2
    sub_dir = REPO_ROOT / "submission"
    pack_root = REPO_ROOT / "harness" / "pack"

    total_exceptions = 0 if kernel_ok else 1
    total_fallbacks = 0
    total_bf_consts = 0
    total_loc = 0
    mean_ms_list: list[float] = []
    max_ms = 0.0
    # Live A/B Tabu check: L1 must NEVER tamper with finger closing commands (proven harmful in spec_ab_l1_v04)
    l1_src = (sub_dir / "ctl_l1" / "controller.py").read_text(encoding="utf-8") if (sub_dir / "ctl_l1" / "controller.py").is_file() else ""
    l1_finger_tamper = ("IDX_LEFT_HAND" in l1_src and "l1_prevent_conveyor_drop" in l1_src) or ("chased[" in l1_src and "IDX_LEFT_HAND" in l1_src)
    clean_good_total = 0
    clean_good_false = 0
    lost_total = 0
    lost_caught = 0
    perturb_good_total = 0
    perturb_good_false = 0
    per_task: dict[str, Any] = {}
    for task in ("l1", "m5", "r2"):
        ctl_dir = sub_dir / f"ctl_{task}"
        pack_dir = pack_root / task
        if not (ctl_dir / "controller.py").is_file():
            per_task[task] = {"missing": True}
            continue

        total_loc += _count_nonblank_loc(ctl_dir / "controller.py")
        n_const, findings = audit_base_frame_constants(ctl_dir)
        total_bf_consts += n_const

        rep = replay_controller(REPO_ROOT, task, ctl_dir, pack_dir, write_checks=False)
        total_exceptions += int(rep["exceptions"])
        total_fallbacks += int(rep["fallbacks"])
        mean_ms_list.append(float(rep["mean_call_s"]) * 1000.0)
        max_ms = max(max_ms, float(rep["max_call_s"]) * 1000.0)

        per_task[task] = {
            "replay": rep,
            "base_frame_consts": n_const,
            "audit_findings": findings,
        }

        if task in ("l1", "m5"):
            clean_good_total += int(rep["good_episodes"])
            clean_good_false += int(rep["good_fired"])
            lost_total += int(rep["lost_episodes"])
            lost_caught += int(rep["lost_fired"])

            stress = _run_shifted_stance_stress(task, ctl_dir, pack_dir)
            total_exceptions += int(stress["exceptions"])
            total_fallbacks += int(stress["fallbacks"])
            perturb_good_total += int(stress["good_total"])
            perturb_good_false += int(stress["good_false_fires"])
            per_task[task]["stress"] = stress

    # 3. Estimate R2 real-time ratio reduction from post-release chunk reuse
    r2_rep = per_task.get("r2", {}).get("replay", {})
    r2_src = r2_rep.get("source_counts", {})
    r2_base_calls = int(r2_src.get("base", 101))
    r2_total_calls = max(1, sum(int(v) for v in r2_src.values()))
    est_r2_R = EXP0_R2_BASE_R * (r2_base_calls / r2_total_calls)
    r2_rt_penalty = max(0.0, (est_r2_R - 2.0) / 6.0)

    # 4. Composite scalar val_loss (lower is better)
    unaddressed_fails = max(0, lost_total - lost_caught)
    unaddressed_fail_rate = unaddressed_fails / max(1, lost_total)
    perturb_good_false_rate = perturb_good_false / max(1, perturb_good_total)
    mean_call_ms = float(np.mean(mean_ms_list)) if mean_ms_list else 0.0

    hard_fail_reasons: list[str] = []
    if not kernel_ok:
        hard_fail_reasons.append("kernel_test_failed")
    if total_exceptions > 0:
        hard_fail_reasons.append(f"exceptions={total_exceptions}")
    if total_fallbacks > 0:
        hard_fail_reasons.append(f"fallbacks={total_fallbacks}")
    if total_bf_consts > 0:
        hard_fail_reasons.append(f"base_frame_consts={total_bf_consts}")
    if clean_good_false > 0:
        hard_fail_reasons.append(f"clean_good_false={clean_good_false}")
    if perturb_good_false > 0:
        hard_fail_reasons.append(f"perturb_good_false={perturb_good_false}")
    if max_ms > 200.0:
        hard_fail_reasons.append(f"max_call_ms={max_ms:.1f}>200")
    if l1_finger_tamper:
        hard_fail_reasons.append("l1_finger_tamper_tabu")
    if hard_fail_reasons:
        val_loss = 9.999999
        gate = f"FAIL ({', '.join(hard_fail_reasons)})"
    else:
        val_loss = (
            0.60 * unaddressed_fail_rate
            + 0.25 * perturb_good_false_rate
            + 1.00 * r2_rt_penalty
            + 0.05 * (mean_call_ms / 1000.0)
            + 0.0001 * total_loc
        )
        gate = "PASS"

    elapsed = time.perf_counter() - t0
    return {
        "val_loss": val_loss,
        "status_gate": gate,
        "unaddressed_fails": f"{unaddressed_fails}/{lost_total}",
        "lost_caught": f"{lost_caught}/{lost_total}",
        "clean_good_false": f"{clean_good_false}/{clean_good_total}",
        "perturb_good_false": f"{perturb_good_false}/{perturb_good_total}",
        "est_r2_R": est_r2_R,
        "r2_rt_penalty": r2_rt_penalty,
        "mean_call_ms": mean_call_ms,
        "max_call_ms": max_ms,
        "base_frame_consts": total_bf_consts,
        "ctl_loc": total_loc,
        "eval_seconds": elapsed,
    }


def main():
    r = evaluate_all()
    print("---")
    print(f"val_loss:            {r['val_loss']:.6f}")
    print(f"status_gate:         {r['status_gate']}")
    print(f"lost_caught:         {r['lost_caught']}")
    print(f"unaddressed_fails:   {r['unaddressed_fails']}")
    print(f"clean_good_false:    {r['clean_good_false']}")
    print(f"perturb_good_false:  {r['perturb_good_false']}")
    print(f"est_r2_R:            {r['est_r2_R']:.3f}")
    print(f"r2_rt_penalty:       {r['r2_rt_penalty']:.6f}")
    print(f"mean_call_ms:        {r['mean_call_ms']:.2f}")
    print(f"max_call_ms:         {r['max_call_ms']:.2f}")
    print(f"base_frame_consts:   {r['base_frame_consts']}")
    print(f"ctl_loc:             {r['ctl_loc']}")
    print(f"eval_seconds:        {r['eval_seconds']:.2f}")
    if r["status_gate"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
