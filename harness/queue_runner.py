#!/usr/bin/env python3
"""Persistent container-side A/B queue for spec-harness (:5838).

Strictly waits until < 2 simulators are running before launching each task,
never interferes with port 5818, and logs summaries to /team/team07/spec-harness/queue_results.jsonl.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

QUEUE = [
    ("l1", "v04", 0, 5),
    ("m5", "v03", 0, 5),
    ("r2", "v02", 0, 5),
]
PORT = 5838
LOG = Path("/team/team07/spec-harness/queue_results.jsonl")


def active_sims() -> list[str]:
    ps = subprocess.check_output(["ps", "aux"], text=True)
    return [line for line in ps.splitlines() if "run_benchmark_cell.py" in line and "grep" not in line]


def run_one(task: str, ver: str, start: int, episodes: int) -> None:
    # Wait until container has <= 1 active sim for two consecutive checks (polite to concurrent team runs)
    quiet_streak = 0
    while True:
        n = len(active_sims())
        if n < 2:
            quiet_streak += 1
            if quiet_streak >= 2:
                break
            time.sleep(10)
            continue
        quiet_streak = 0
        now = time.strftime("%H:%M:%S")
        print(f"[queue {now}] {n}/2 sims busy; waiting 20s before {task} {ver}...", flush=True)
        time.sleep(20)
    ts = time.strftime("%H%M%S")
    out_dir = Path(f"/output/spec_ab_{task}_{ver}_{ts}")
    root = Path("/participant/DexBench")
    track = json.loads((root / "hackathon/track.json").read_text())
    pin = json.loads(Path("/opt/dexbench-e2/checkpoints.json").read_text())[track["checkpoint"]]
    ((run_name, (first, end)),) = track["tasks"][task].items()
    slices = {run_name: [first + start, first + start + episodes]}

    cmd = [
        sys.executable,
        str(root / "scripts/evaluation/run_benchmark_cell.py"),
        "--task", task,
        "--cell", track["cell"],
        "--version", track["eval_version"],
        "--model", track["model"],
        "--set", f"remote_url=http://127.0.0.1:{PORT}",
        "--checkpoint", pin["checkpoint"],
        "--checkpoint-sha256", pin["checkpoint_sha256"],
        "--slices", json.dumps(slices),
        "--submission",
        "--output", str(out_dir),
        "--", "--device", "cuda:0", "--viz", "none", "--kit_args=--/UJITSO/geometry=false",
    ]
    env = os.environ.copy()
    state_dir = Path(env.get("E2_STATE", "/tmp/dexbench-e2"))
    env["DEXBENCH_POLICY_API_TOKEN"] = (state_dir / "api-token").read_text().strip()

    now = time.strftime("%H:%M:%S")
    print(f"[queue {now}] LAUNCHING {task} {ver} ({episodes} eps) -> {out_dir}", flush=True)
    proc = subprocess.run(cmd, cwd=root, env=env)
    if proc.returncode != 0:
        print(f"[queue] ERROR: {task} {ver} exited {proc.returncode}", flush=True)
        return

    res_file = out_dir / "arena" / run_name / "episode_results_rebuild0.jsonl"
    rows = [json.loads(line) for line in res_file.read_text().splitlines() if line.strip()]
    timings_raw = json.loads((res_file.parent / "arena_experiment_timings.json").read_text())
    tlist = timings_raw if isinstance(timings_raw, list) else timings_raw.get("totals", [])
    timings = {t["name"]: t for t in tlist if isinstance(t, dict) and "name" in t}
    pol_s = timings.get("step/policy_inference", {}).get("total_ms", 0.0) / 1000.0
    composed = yaml.safe_load((out_dir / "composed_experiment.yaml").read_text())
    hz = composed["runs"][run_name]["environment"]["rby1_control_hz"]
    sim_s = sum(r["episode_length"] for r in rows) / hz
    ratio = pol_s / sim_s if sim_s > 0 else 0.0
    succ = sum(1 for r in rows if r.get("success"))
    mean_p = sum(r.get("progress", {}).get("overall_score", 0.0) for r in rows) / max(1, len(rows))
    rec = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "task": task,
        "version": ver,
        "output": str(out_dir),
        "succ": succ,
        "total": len(rows),
        "mean_prog": round(mean_p, 4),
        "R": round(ratio, 3),
        "episodes": [
            {
                "start": i,
                "succ": r.get("success"),
                "prog": r.get("progress", {}).get("overall_score", 0),
                "term": r.get("terminated_by"),
            }
            for i, r in enumerate(rows)
        ],
    }
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    now = time.strftime("%H:%M:%S")
    print(f"[queue {now}] DONE {task} {ver}: succ={succ}/{len(rows)} prog={mean_p:.3f} R={ratio:.3f}", flush=True)


def main() -> None:
    for task, ver, st, eps in QUEUE:
        run_one(task, ver, st, eps)
    print("[queue] ALL QUEUED A/B JOBS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
