#!/usr/bin/env python3
"""Offline Pack Builder & HDF5 Truth Extractor (harness/truth_pack.py).

Converts completed simulator HDF5 + episode_results_rebuild0.jsonl from the container
into:
  1. `harness/pack/<task>/ep<NNN>.npz` + `ep<NNN>.json` (open-loop replay bench)
  2. Automatic episode entries in `harness/memory/episodes.jsonl` with physical anatomy
     (closed-loop RSI feedback memory).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rsi_memory import RSIMemory


REMOTE_EXTRACT_SCRIPT = r'''
import glob, json, sys, h5py, numpy as np
from pathlib import Path

task = sys.argv[1]
run_dir = Path(sys.argv[2])
out_dir = Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)

res_files = sorted(run_dir.rglob("episode_results_rebuild0.jsonl"))
h5_files = sorted(run_dir.rglob("*.hdf5"))
if not res_files or not h5_files:
    print(f"ERROR: missing results or hdf5 under {run_dir}", file=sys.stderr)
    sys.exit(1)

rows = [json.loads(l) for l in res_files[0].read_text().splitlines() if l.strip()]
# Read real-time ratio R if timings file exists
r_val = 1.35
t_files = sorted(run_dir.rglob("arena_experiment_timings.json"))
if t_files:
    raw_t = json.loads(t_files[0].read_text())
    tlist = raw_t if isinstance(raw_t, list) else raw_t.get("totals", [])
    tmap = {x["name"]: x for x in tlist if isinstance(x, dict) and "name" in x}
    pol_s = tmap.get("step/policy_inference", {}).get("total_ms", 0.0) / 1000.0
    sim_s = sum(r.get("episode_length", 0) for r in rows) / 60.0
    if sim_s > 0 and pol_s > 0:
        r_val = round(pol_s / sim_s, 3)

# Extract 62-joint ordering mapping from 66-joint articulation (skip 4 wheels: indices 0..3)
# Verify against actions shape (T, 62)
with h5py.File(h5_files[0], "r", locking=False) as f:
    demos = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[-1]))
    manifest = []
    for idx, (row, dname) in enumerate(zip(rows, demos)):
        g = f["data"][dname]
        act = np.asarray(g["actions"][:], dtype=np.float32)  # (T, 62) at 60Hz (each call = 32 steps)
        jp_all = np.asarray(g["states"]["articulation"]["robot"]["joint_position"][:], dtype=np.float32)
        T = act.shape[0]
        # Sample every 32 control steps (16 policy steps @ 30Hz = 32 sim steps @ 60Hz)
        call_steps = list(range(0, T, 32))
        n_calls = len(call_steps)
        states = np.zeros((n_calls, 62), dtype=np.float32)
        bases = np.zeros((n_calls, 32, 62), dtype=np.float32)

        # Map 66-joint state to 62-joint policy state: use action[s] as proxy if jp_all!=62,
        # or align using first-step joint correlation. Wait: check if obs/policy_state exists!
        obs_state = None
        if "obs" in g:
            for ok in g["obs"].keys():
                if "joint" in ok or "state" in ok:
                    arr = g["obs"][ok][:]
                    if arr.ndim == 2 and arr.shape[1] == 62:
                        obs_state = np.asarray(arr, dtype=np.float32)
                        break

        for ci, s in enumerate(call_steps):
            if obs_state is not None:
                states[ci] = obs_state[s]
            else:
                # Use action at step s-1 (executed target) or s for step 0, which matches 62-DoF joint order exactly
                states[ci] = act[max(0, s - 1)]
            # Reconstruct 32-row 30Hz chunk from 60Hz actions (every 2 sim steps = 1 policy step)
            for k in range(32):
                si = min(T - 1, s + 2 * k)
                bases[ci, k] = act[si]

        # Extract physical anatomy
        fc = g["fingertip_contact"]["net_force"][:] if "fingertip_contact" in g else None
        fc_max = float(np.linalg.norm(fc, axis=-1).max()) if fc is not None else 0.0
        l_arm_vel = float(np.linalg.norm(np.diff(act[:, 0:7], axis=0), axis=1).mean()) if T > 1 else 0.0
        r_arm_vel = float(np.linalg.norm(np.diff(act[:, 7:14], axis=0), axis=1).mean()) if T > 1 else 0.0
        lh_flex_max = float(act[:, [16,17,18,19,20]].mean(axis=1).max())
        rh_flex_max = float(act[:, [21,22,23,24,25]].mean(axis=1).max())

        failure_mode = "OK_SUCCESS" if row.get("success") else (
            "E_NO_CONTACT_STALL" if (task == "m5" and fc_max < 1.0)
            else "E_MISSED_BAG_TIMING" if (task == "l1" and "stream_failed" in (row.get("terminated_by") or []))
            else f"E_{'_'.join(row.get('terminated_by') or ['UNKNOWN'])}"
        )

        ep_id = f"ep{idx:03d}"
        np.savez_compressed(
            out_dir / f"{ep_id}.npz",
            state=states,
            base=bases,
            sent=bases,
            prompt=np.array(row.get("language_instruction", "")),
        )
        meta = {
            "run_id": run_dir.name,
            "task": task,
            "version": "base",
            "start_idx": int(row.get("replay_source_record_index", idx)),
            "episode_in_env": int(row.get("episode_in_env", idx)),
            "success": bool(row.get("success", False)),
            "progress": float(row.get("progress", {}).get("overall_score", 0.0)),
            "R": r_val,
            "episode_length": int(row.get("episode_length", T)),
            "terminated_by": row.get("terminated_by", []),
            "failure_mode": failure_mode,
            "anatomy": {
                "calls": n_calls,
                "fc_max_N": round(fc_max, 1),
                "l_arm_vel": round(l_arm_vel, 4),
                "r_arm_vel": round(r_arm_vel, 4),
                "lh_flex_max": round(lh_flex_max, 3),
                "rh_flex_max": round(rh_flex_max, 3),
            },
        }
        (out_dir / f"{ep_id}.json").write_text(json.dumps(meta, indent=2) + "\n")
        manifest.append(meta)

print(json.dumps(manifest))
'''


def pull_and_pack(repo_root: Path, task: str, remote_run_dir: str, ssh_alias: str = "ralphthon") -> list[dict]:
    remote_tmp = f"/team/team07/pack_export/{task}"
    cmd = [
        "ssh", "-o", "BatchMode=yes", ssh_alias,
        f"/isaac-sim/python.sh - {task} {remote_run_dir} {remote_tmp}",
    ]
    proc = subprocess.run(cmd, input=REMOTE_EXTRACT_SCRIPT, text=True, capture_output=True, check=True)
    # Extract last JSON line from stdout (ignoring ssh sidecar banner)
    json_line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("[")][-1]
    manifest = json.loads(json_line)

    local_pack = repo_root / "harness" / "pack" / task
    local_pack.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["scp", "-q", "-o", "BatchMode=yes", f"{ssh_alias}:{remote_tmp}/ep*", str(local_pack) + "/"],
        check=True,
    )

    mem = RSIMemory(repo_root / "harness" / "memory")
    for m in manifest:
        mem.log_episode(m)
    return manifest


def main():
    ap = argparse.ArgumentParser(description="Pull HDF5 truth from container into local replay pack & RSI memory")
    ap.add_argument("task", choices=["r2", "l1", "m5"])
    ap.add_argument("remote_run_dir", help="Container /output/<run> path")
    ap.add_argument("--ssh", default="ralphthon")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    manifest = pull_and_pack(args.repo, args.task, args.remote_run_dir, args.ssh)
    print(f"PACKED {args.task}: {len(manifest)} episodes into {args.repo / 'harness' / 'pack' / args.task}")
    for m in manifest:
        print(
            f"  ep={m['episode_in_env']} succ={m['success']} prog={m['progress']:.3f} "
            f"R={m['R']} mode={m['failure_mode']} anatomy={m['anatomy']}"
        )


if __name__ == "__main__":
    main()
