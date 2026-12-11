# SPDX-License-Identifier: Apache-2.0
"""Prepare or run one Ralphthon public sample through the team's local policy wrapper."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    track = json.loads((root / "hackathon/track.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=track["tasks"])
    parser.add_argument("output", type=Path, help="A new output directory for this episode")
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
    slices = track["tasks"][args.task]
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
    (run,) = slices
    result = output / "arena" / run / "episode_results_rebuild0.jsonl"
    row = json.loads(result.read_text())
    print(f"{args.task.upper()}  success={row['success']}  progress={row['progress']['overall_score']:.1%}")
    print(f"Episode log and camera videos: {result.parent}")


if __name__ == "__main__":
    main()
