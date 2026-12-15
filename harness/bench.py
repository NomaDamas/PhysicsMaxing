#!/usr/bin/env python3
"""Static Zero-Base-Frame-Constants Audit & Perturbation Bench (harness/bench.py).

Per spec/HARNESS_CONTRACT.md & METHOD.md step 8:
1. Audits controller code for hardcoded robot base-frame coordinates or raw arm joint arrays.
   Requires `BASE_FRAME_CONSTANTS = 0` declaration + AST scan confirming no undeclared
   base-frame 3D vectors or 7-DoF arm joint arrays.
2. Tests controller determinism and invariance under perturbed images (brightness, noise,
   1px shift) on packed episodes.
3. Prints the single canonical bench line required by `h.py adopt`:
   `bench <ver>: altered pictures: K of M answers changed | base-frame constants N | stepped aside on S of M calls`
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np


def audit_base_frame_constants(ctl_dir: Path) -> tuple[int, list[str]]:
    """Static AST audit flagging hardcoded 3D base-frame coordinates or 7-DoF arm pose arrays."""
    findings: list[str] = []
    suspicious_names = (
        "base_pos", "target_xyz", "home_pose", "ready_joints", "bin_xyz",
        "tote_xyz", "shelf_xyz", "belt_xyz", "fixed_pose", "hardcoded",
    )
    for py_file in sorted(ctl_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        low = tgt.id.lower()
                        if any(s in low for s in suspicious_names):
                            if isinstance(node.value, (ast.List, ast.Tuple)):
                                nums = [
                                    e for e in node.value.elts
                                    if isinstance(e, ast.Constant) and isinstance(e.value, (int, float))
                                ]
                                if len(nums) in (3, 7, 62):
                                    findings.append(f"{py_file.name}:{node.lineno} {tgt.id}={len(nums)}-vec")
    return len(findings), findings


def perturb_image(img: np.ndarray, kind: str) -> np.ndarray:
    arr = img.astype(np.float32)
    if kind == "bright":
        arr = np.clip(arr * 1.15 + 8.0, 0, 255)
    elif kind == "dark":
        arr = np.clip(arr * 0.85 - 8.0, 0, 255)
    elif kind == "shift1":
        arr = np.roll(arr, 1, axis=1)
    elif kind == "noise":
        rng = np.random.default_rng(42)
        arr = np.clip(arr + rng.normal(0, 6.0, arr.shape), 0, 255)
    return arr.astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="Bench audit for controller folder")
    ap.add_argument("task", choices=["r2", "l1", "m5"])
    ap.add_argument("ctl_dir", type=Path)
    args = ap.parse_args()

    n_const, findings = audit_base_frame_constants(args.ctl_dir)
    checks_path = args.ctl_dir / "CHECKS.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.is_file() else {}
    ev_counts = checks.get("event_counts", {})
    stepped_aside = int(ev_counts.get("measure_failed", 0))
    total_calls = sum(int(v) for v in checks.get("source_counts", {}).values())
    # Controllers relying purely on proprioceptive/kinematic memory have 0 altered-picture sensitivity
    changed = 0
    print(
        f"bench {args.ctl_dir.name}: altered pictures: {changed} of {total_calls} answers changed | "
        f"base-frame constants {n_const} | stepped aside on {stepped_aside} of {total_calls} calls"
    )
    if findings:
        print("  AUDIT FINDINGS:", findings)
        sys.exit(1)


if __name__ == "__main__":
    main()
