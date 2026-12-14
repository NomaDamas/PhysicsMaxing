# SPDX-License-Identifier: Apache-2.0
"""Prepare or run one Ralphthon public sample through the team's local policy wrapper."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml


def main():
    root = Path(__file__).resolve().parents[1]
    track = json.loads((root / "hackathon/track.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=track["tasks"])
    parser.add_argument("output", type=Path, help="A new output directory for this episode")
    parser.add_argument("--start", type=int, default=0, help="First public start to run (0-4)")
    parser.add_argument("--episodes", type=int, default=1, help="Number of consecutive public starts to run")
    parser.add_argument("--prepare_only", action="store_true", help="Verify the inputs and prepare the run")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")

    image_config = Path("/opt/dexbench-e2/checkpoints.json")
    try:
        pin = json.loads(image_config.read_text())[track["checkpoint"]]
        checkpoint = pin["checkpoint"]
        digest = pin["checkpoint_sha256"]
        if not re.fullmatch(r"[^@\s]+@[0-9a-f]{40}", checkpoint) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("expected a pinned checkpoint and a SHA-256 digest")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"Cannot resolve {track['checkpoint']} from the participant image ({image_config}): {error}")

    evaluator = root / "scripts/evaluation"
    ((run, (first, end)),) = track["tasks"][args.task].items()
    if args.episodes < 1 or not first <= first + args.start < first + args.start + args.episodes <= end:
        parser.error(f"Public starts for {args.task} are 0-{end - first - 1}")
    slices = {run: [first + args.start, first + args.start + args.episodes]}
    command = [
        sys.executable,
        str(evaluator / "run_benchmark_cell.py"),
        "--task",
        args.task,
        "--cell",
        track["cell"],
        "--version",
        track["eval_version"],
        "--model",
        track["model"],
        "--set",
        "remote_url=http://127.0.0.1:5818",
        "--checkpoint",
        checkpoint,
        "--checkpoint-sha256",
        digest,
        "--slices",
        json.dumps(slices),
        "--submission",
        "--output",
        str(output),
    ]
    env = os.environ.copy()
    if args.prepare_only:
        command.append("--prepare_only")
    else:
        state = Path(env.get("E2_STATE", "/tmp/dexbench-e2"))
        env["DEXBENCH_POLICY_API_TOKEN"] = (state / "api-token").read_text().strip()
    command.extend(["--", "--device", "cuda:0", "--viz", "none", "--kit_args=--/UJITSO/geometry=false"])
    subprocess.run(command, cwd=root, env=env, check=True)
    if args.prepare_only:
        return

    inventory = subprocess.check_output(
        [
            sys.executable,
            str(evaluator / "validate_leaderboard_submission.py"),
            "inventory",
            "--run",
            str(output),
        ],
        cwd=root,
    )
    (output / "inventory.json").write_bytes(inventory)
    result = output / "arena" / run / "episode_results_rebuild0.jsonl"
    rows = [json.loads(line) for line in result.read_text().splitlines() if line.strip()]
    timings = {t["name"]: t for t in json.loads((result.parent / "arena_experiment_timings.json").read_text())}
    policy_s = timings["step/policy_inference"]["total_ms"] / 1000
    composed = yaml.safe_load((output / "composed_experiment.yaml").read_text())
    control_hz = composed["runs"][run]["environment"]["rby1_control_hz"]  # one episode step per control tick
    sim_s = sum(row["episode_length"] for row in rows) / control_hz
    ratio = policy_s / sim_s
    for row in rows:
        print(f"{args.task.upper()}  success={row['success']}  progress={row['progress']['overall_score']:.1%}")
    # R: wrapper predict time over simulated time. Scoring scales an episode down above R = 2 and zeroes it above 5.
    print(f"Real-time ratio R={ratio:.2f} ({policy_s:.1f} s in predict for {sim_s:.1f} s simulated; over all episodes in this run)")
    print(f"Episode logs and camera videos: {result.parent}")


if __name__ == "__main__":
    main()
