#!/usr/bin/env python3
"""Autoresearch Iteration Runner & results.tsv Logger (autoresearch/loop.py).

Implements Karpathy's keep/discard/crash protocol:
  python3 autoresearch/loop.py baseline --desc "baseline (l1/v03 + m5/v02 + r2/v01)"
  python3 autoresearch/loop.py trial --task r2 --desc "allow 3 post-release reuse calls to push R<=2.0"

On `trial`:
  1. Runs fixed `autoresearch/evaluate.py` into `autoresearch/run.log`.
  2. Compares `val_loss` against best kept `val_loss` in `autoresearch/results.tsv`.
  3. Appends one tab-separated row (`commit\tval_loss\tmax_ms\tstatus\tdescription`) to `results.tsv`.
  4. Syncs outcome into `harness/memory/repair_memory.json` (Proven on keep, Tabu on discard/crash).
  5. If `--revert-on-discard` is passed and status != keep, restores `submission/ctl_<task>/controller.py`
     from its pre-trial backup automatically.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

AUTO_DIR = Path(__file__).resolve().parent
REPO_ROOT = AUTO_DIR.parent
RESULTS_TSV = AUTO_DIR / "results.tsv"
RUN_LOG = AUTO_DIR / "run.log"

sys.path.insert(0, str(REPO_ROOT / "harness"))
from rsi_memory import RSIMemory


def _git_short_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=7", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "0000000"
def _ensure_tsv() -> None:
    if not RESULTS_TSV.is_file():
        RESULTS_TSV.write_text("commit\tval_loss\tmax_ms\tstatus\tdescription\n", encoding="utf-8")


def _best_val_loss() -> float:
    """Best kept val_loss since the most recent `baseline` row (current evaluator epoch)."""
    _ensure_tsv()
    rows = RESULTS_TSV.read_text(encoding="utf-8").splitlines()[1:]
    # Start from the latest baseline/round marker so upgraded evaluators compare apples-to-apples
    start_idx = 0
    for i, line in enumerate(rows):
        parts = line.split("\t")
        if len(parts) >= 5 and (parts[4].startswith("baseline") or parts[4].startswith("round")):
            start_idx = i
    best = float("inf")
    for line in rows[start_idx:]:
        parts = line.split("\t")
        if len(parts) >= 4 and parts[3] == "keep":
            try:
                best = min(best, float(parts[1]))
            except ValueError:
                pass
    return best


def _run_eval() -> tuple[int, dict[str, str], str]:
    proc = subprocess.run(
        [sys.executable, str(AUTO_DIR / "evaluate.py")],
        capture_output=True,
        text=True,
    )
    output = proc.stdout + ("\n" + proc.stderr if proc.stderr else "")
    RUN_LOG.write_text(output, encoding="utf-8")
    parsed: dict[str, str] = {}
    for ln in output.splitlines():
        m = re.match(r"^([a-zA-Z0-9_]+):\s+(.*)$", ln.strip())
        if m:
            parsed[m.group(1)] = m.group(2).strip()
    return proc.returncode, parsed, output


def _append_tsv(commit: str, val_loss: float, max_ms: float, status: str, desc: str) -> None:
    _ensure_tsv()
    clean_desc = desc.replace("\t", " ").replace("\n", " ").strip()
    with open(RESULTS_TSV, "a", encoding="utf-8") as f:
        f.write(f"{commit}\t{val_loss:.6f}\t{max_ms:.2f}\t{status}\t{clean_desc}\n")


def main():
    ap = argparse.ArgumentParser(description="Karpathy Autoresearch keep/discard iteration runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("baseline")
    p_b.add_argument("--desc", default="baseline")

    p_t = sub.add_parser("trial")
    p_t.add_argument("--task", choices=["l1", "m5", "r2", "all"], required=True)
    p_t.add_argument("--desc", required=True)
    p_t.add_argument("--backup", type=Path, default=None, help="Backup file to restore if discarded")

    args = ap.parse_args()
    commit = _git_short_head()
    mem = RSIMemory(REPO_ROOT / "harness" / "memory")

    if args.cmd == "baseline":
        rc, parsed, out = _run_eval()
        val_loss = float(parsed.get("val_loss", "9.999999"))
        max_ms = float(parsed.get("max_call_ms", "0.0"))
        status = "keep" if (rc == 0 and parsed.get("status_gate") == "PASS") else "crash"
        _append_tsv(commit, val_loss, max_ms, status, args.desc)
        print(f"[autoresearch] BASELINE {status}: val_loss={val_loss:.6f} max_ms={max_ms:.2f} gate={parsed.get('status_gate')}")
        print(out)
        sys.exit(0 if status == "keep" else 1)

    prev_best = _best_val_loss()
    rc, parsed, out = _run_eval()
    if "val_loss" not in parsed:
        _append_tsv(commit, 9.999999, 0.0, "crash", args.desc)
        mem.add_tabu(
            task=args.task, version="autoresearch", condition="trial crash",
            counterevidence=out[-300:], rule=f"Avoid crashing change: {args.desc}",
        )
        if args.backup and args.backup.is_file() and args.task != "all":
            shutil.copy2(args.backup, REPO_ROOT / "submission" / f"ctl_{args.task}" / "controller.py")
        print(f"[autoresearch] CRASH: reverted ({args.desc})")
        sys.exit(1)

    val_loss = float(parsed["val_loss"])
    max_ms = float(parsed.get("max_call_ms", "0.0"))
    gate = parsed.get("status_gate", "FAIL")

    if rc == 0 and gate == "PASS" and val_loss < prev_best - 1e-7:
        status = "keep"
        _append_tsv(commit, val_loss, max_ms, status, args.desc)
        mem.add_proven(
            task=args.task,
            version="autoresearch",
            condition=f"evaluate.py PASS (clean+perturbed G=0, est_r2_R={parsed.get('est_r2_R')})",
            gain=f"val_loss {prev_best:.6f} -> {val_loss:.6f} ({val_loss - prev_best:+.6f})",
            rule=args.desc,
        )
        print(f"[autoresearch] KEEP: val_loss {prev_best:.6f} -> {val_loss:.6f} ({val_loss - prev_best:+.6f}) | {args.desc}")
    else:
        status = "discard"
        _append_tsv(commit, val_loss, max_ms, status, args.desc)
        mem.add_tabu(
            task=args.task,
            version="autoresearch",
            condition=f"autoresearch gate={gate}",
            counterevidence=f"val_loss={val_loss:.6f} vs best={prev_best:.6f} (gate={gate})",
            rule=f"Discarded by autoresearch: {args.desc}",
        )
        if args.backup and args.backup.is_file() and args.task != "all":
            shutil.copy2(args.backup, REPO_ROOT / "submission" / f"ctl_{args.task}" / "controller.py")
            print(f"[autoresearch] DISCARD & REVERTED: val_loss={val_loss:.6f} vs best={prev_best:.6f} ({gate}) | {args.desc}")
        else:
            print(f"[autoresearch] DISCARD: val_loss={val_loss:.6f} vs best={prev_best:.6f} ({gate}) | {args.desc}")


if __name__ == "__main__":
    main()
