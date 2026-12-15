#!/usr/bin/env python3
"""Isolated Live A/B Runner against Port 5838 + Auto-Ingestion into RSI Memory.

Strictly respects the container 2-concurrent-simulator limit: waits until < 2
`run_benchmark_cell.py` processes are running before launching, points exclusively at
our isolated `spec_wrapper` server (http://127.0.0.1:5838) so the main team server on
port 5818 is never disturbed, and prints episode results + real-time ratio R.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h import HarnessJudge, score_draw
from rsi_memory import RSIMemory

REMOTE_RUN_TEMPLATE = r'''
import json, os, re, subprocess, sys, time, yaml
from pathlib import Path

task = sys.argv[1]
start = int(sys.argv[2])
episodes = int(sys.argv[3])
port = int(sys.argv[4])
out_dir = Path(sys.argv[5]).resolve()

# Respect max 2 concurrent simulators rule strictly
while True:
    ps = subprocess.check_output(["ps", "aux"], text=True)
    active = [l for l in ps.splitlines() if "run_benchmark_cell.py" in l and "grep" not in l]
    if len(active) < 2:
        break
    print(f"[wait] {len(active)} simulators running; sleeping 15s...", flush=True)
    time.sleep(15)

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
    "--set", f"remote_url=http://127.0.0.1:{port}",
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

print(f"[launch] {task} starts {start}..{start+episodes-1} -> port {port} -> {out_dir}", flush=True)
subprocess.run(cmd, cwd=root, env=env, check=True)

res_file = out_dir / "arena" / run_name / "episode_results_rebuild0.jsonl"
rows = [json.loads(l) for l in res_file.read_text().splitlines() if l.strip()]
timings_raw = json.loads((res_file.parent / "arena_experiment_timings.json").read_text())
tlist = timings_raw if isinstance(timings_raw, list) else timings_raw.get("totals", [])
timings = {t["name"]: t for t in tlist if isinstance(t, dict) and "name" in t}
pol_s = timings.get("step/policy_inference", {}).get("total_ms", 0.0) / 1000.0
composed = yaml.safe_load((out_dir / "composed_experiment.yaml").read_text())
hz = composed["runs"][run_name]["environment"]["rby1_control_hz"]
sim_s = sum(r["episode_length"] for r in rows) / hz
ratio = pol_s / sim_s if sim_s > 0 else 0.0

summary = {
    "task": task,
    "output": str(out_dir),
    "R": round(ratio, 3),
    "policy_s": round(pol_s, 2),
    "sim_s": round(sim_s, 2),
    "episodes": [
        {
            "start": int(r.get("replay_source_record_index", i)),
            "success": bool(r.get("success", False)),
            "progress": float(r.get("progress", {}).get("overall_score", 0.0)),
            "len": int(r.get("episode_length", 0)),
            "terminated_by": r.get("terminated_by", []),
        }
        for i, r in enumerate(rows)
    ],
}
print("LIVE_SUMMARY_JSON:" + json.dumps(summary), flush=True)
'''


def main():
    ap = argparse.ArgumentParser(description="Run isolated live A/B evaluation on port 5838")
    ap.add_argument("task", choices=["r2", "l1", "m5"])
    ap.add_argument("--version", default="spec_v01")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--port", type=int, default=5838)
    ap.add_argument("--ssh", default="ralphthon")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    import time
    tag = time.strftime("%H%M%S")
    remote_out = f"/output/spec_ab_{args.task}_{args.version}_{tag}"
    cmd = [
        "ssh", "-o", "BatchMode=yes", args.ssh,
        f"/isaac-sim/python.sh - {args.task} {args.start} {args.episodes} {args.port} {remote_out}",
    ]
    proc = subprocess.run(cmd, input=REMOTE_RUN_TEMPLATE, text=True, capture_output=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        sys.exit(proc.returncode)

    lines = [l for l in proc.stdout.splitlines() if l.startswith("LIVE_SUMMARY_JSON:")]
    if not lines:
        print("ERROR: missing LIVE_SUMMARY_JSON", file=sys.stderr)
        sys.exit(1)
    summary = json.loads(lines[-1].split("LIVE_SUMMARY_JSON:", 1)[1])

    # Auto-ingest into offline RSI Memory
    mem = RSIMemory(args.repo / "harness" / "memory")
    for ep in summary["episodes"]:
        sc = score_draw(ep["progress"], summary["R"])
        mem.log_episode({
            "run_id": Path(remote_out).name,
            "task": args.task,
            "version": args.version,
            "start_idx": ep["start"],
            "success": ep["success"],
            "progress": ep["progress"],
            "R": summary["R"],
            "score": round(sc, 4),
            "terminated_by": ep["terminated_by"],
            "failure_mode": "OK_SUCCESS" if ep["success"] else f"E_{'_'.join(ep['terminated_by'] or ['FAIL'])}",
        })
    print(f"INGESTED {len(summary['episodes'])} live episodes into RSI memory ({args.task} {args.version}, R={summary['R']})")


if __name__ == "__main__":
    main()
