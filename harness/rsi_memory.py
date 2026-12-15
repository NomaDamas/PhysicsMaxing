#!/usr/bin/env python3
"""Offline Persistent RSI Memory & Feedback Loop Store (harness/rsi_memory.py).

Accumulates every simulator episode, hypothesis, Judge verdict, and Tabu counterevidence
into `harness/memory/`:
  - episodes.jsonl       : per-episode results + HDF5 physical anatomy
  - hypotheses.jsonl     : per-run question, change, prediction vs observed outcome
  - repair_memory.json   : conditional proven rules + Tabu rules (SnowBall / MEMENTO)

CLI:
  python3 harness/rsi_memory.py log-episode --json '<...>'
  python3 harness/rsi_memory.py log-hypothesis --json '<...>'
  python3 harness/rsi_memory.py add-tabu --task l1 --version v02 --condition "..." --counterevidence "..." --rule "..."
  python3 harness/rsi_memory.py add-proven --task l1 --version v03 --condition "..." --gain "..." --rule "..."
  python3 harness/rsi_memory.py brief <task>
"""

from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path
from typing import Any

DEFAULT_MEM_DIR = Path(__file__).resolve().parent / "memory"


class RSIMemory:
    def __init__(self, mem_dir: Path | None = None) -> None:
        self.mem_dir = Path(mem_dir) if mem_dir is not None else DEFAULT_MEM_DIR
        self.mem_dir.mkdir(parents=True, exist_ok=True)
        self.episodes_path = self.mem_dir / "episodes.jsonl"
        self.hypotheses_path = self.mem_dir / "hypotheses.jsonl"
        self.repair_path = self.mem_dir / "repair_memory.json"
        self.lock_path = self.mem_dir / ".memory.lock"

    def _with_lock(self, fn):
        self.lock_path.touch(exist_ok=True)
        with open(self.lock_path, "r+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _load_repair(self) -> dict[str, Any]:
        if not self.repair_path.is_file():
            return {"proven_rules": [], "tabu_rules": []}
        try:
            data = json.loads(self.repair_path.read_text(encoding="utf-8"))
            data.setdefault("proven_rules", [])
            data.setdefault("tabu_rules", [])
            return data
        except Exception:
            return {"proven_rules": [], "tabu_rules": []}

    def _save_repair(self, data: dict[str, Any]) -> None:
        tmp = self.repair_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.repair_path)

    def log_episode(self, record: dict[str, Any]) -> None:
        rec = {"logged_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}

        def _op():
            with open(self.episodes_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self._with_lock(_op)

    def log_hypothesis(self, record: dict[str, Any]) -> None:
        rec = {"logged_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}

        def _op():
            with open(self.hypotheses_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        self._with_lock(_op)

    def add_tabu(
        self,
        *,
        task: str,
        version: str,
        condition: str,
        counterevidence: str,
        rule: str,
        run_id: str = "",
    ) -> None:
        entry = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_id": run_id,
            "task": task,
            "version": version,
            "condition": condition,
            "counterevidence": counterevidence,
            "tabu_rule": rule,
        }

        def _op():
            data = self._load_repair()
            # Deduplicate identical rule per task
            if not any(r.get("task") == task and r.get("tabu_rule") == rule for r in data["tabu_rules"]):
                data["tabu_rules"].append(entry)
                self._save_repair(data)

        self._with_lock(_op)

    def add_proven(
        self,
        *,
        task: str,
        version: str,
        condition: str,
        gain: str,
        rule: str,
        run_id: str = "",
    ) -> None:
        entry = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run_id": run_id,
            "task": task,
            "version": version,
            "condition": condition,
            "gain": gain,
            "rule": rule,
        }

        def _op():
            data = self._load_repair()
            data["proven_rules"].append(entry)
            self._save_repair(data)

        self._with_lock(_op)

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        return rows

    def brief(self, task: str) -> str:
        """Render a concise RSI feedback brief for the next iteration of `task`."""
        eps = [r for r in self._read_jsonl(self.episodes_path) if r.get("task") == task]
        hyps = [r for r in self._read_jsonl(self.hypotheses_path) if r.get("task") == task]
        repair = self._load_repair()
        proven = [r for r in repair["proven_rules"] if r.get("task") in (task, "all")]
        tabus = [r for r in repair["tabu_rules"] if r.get("task") in (task, "all")]

        lines = [f"=== RSI FEEDBACK BRIEF: {task.upper()} ==="]
        lines.append(f"Accumulated episodes: {len(eps)} | Hypotheses tested: {len(hyps)}")

        # Group episodes by version
        by_ver: dict[str, list[dict[str, Any]]] = {}
        for e in eps:
            by_ver.setdefault(str(e.get("version", "unknown")), []).append(e)
        if by_ver:
            lines.append("\n[1] Version Performance History:")
            for ver, rows in by_ver.items():
                succ = sum(1 for r in rows if r.get("success"))
                mean_p = sum(float(r.get("progress", 0.0)) for r in rows) / len(rows)
                mean_s = sum(float(r.get("score", r.get("progress", 0.0))) for r in rows) / len(rows)
                fails = [r for r in rows if not r.get("success")]
                fail_modes = sorted({str(r.get("failure_mode") or r.get("terminated_by")) for r in fails})
                lines.append(
                    f"  - {ver}: succ={succ}/{len(rows)} mean_prog={mean_p:.3f} mean_score={mean_s:.3f} fail_modes={fail_modes}"
                )

        # Latest failure anatomies
        fails = [e for e in eps if not e.get("success")][-6:]
        if fails:
            lines.append("\n[2] Recent Unresolved Failure Anatomies:")
            for f in fails:
                lines.append(
                    f"  - run={f.get('run_id')} ver={f.get('version')} start={f.get('start_idx')} "
                    f"prog={f.get('progress')} term={f.get('terminated_by')} mode={f.get('failure_mode')} "
                    f"anatomy={f.get('anatomy')}"
                )

        if proven:
            lines.append("\n[3] Proven Rules (KEEP/ADOPT):")
            for p in proven[-5:]:
                lines.append(f"  + [{p.get('version')}] {p.get('rule')} (cond: {p.get('condition')} | gain: {p.get('gain')})")

        if tabus:
            lines.append("\n[4] TABU Rules (DO NOT REPEAT):")
            for t in tabus[-10:]:
                lines.append(
                    f"  ! [{t.get('version')}] {t.get('tabu_rule')} "
                    f"(evidence: {t.get('counterevidence')})"
                )

        if hyps:
            lines.append("\n[5] Recent Hypotheses:")
            for h in hyps[-5:]:
                lines.append(
                    f"  * run={h.get('run_id')} {h.get('version')} [{h.get('verdict')}]: "
                    f"q='{h.get('question')}' | change='{h.get('change')}' | score={h.get('mean_score')}"
                )

        return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Offline RSI Memory & Feedback Store")
    ap.add_argument("--dir", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ep = sub.add_parser("log-episode")
    p_ep.add_argument("--json", required=True)

    p_hy = sub.add_parser("log-hypothesis")
    p_hy.add_argument("--json", required=True)

    p_tb = sub.add_parser("add-tabu")
    p_tb.add_argument("--task", required=True)
    p_tb.add_argument("--version", required=True)
    p_tb.add_argument("--condition", required=True)
    p_tb.add_argument("--counterevidence", required=True)
    p_tb.add_argument("--rule", required=True)
    p_tb.add_argument("--run-id", default="")

    p_pr = sub.add_parser("add-proven")
    p_pr.add_argument("--task", required=True)
    p_pr.add_argument("--version", required=True)
    p_pr.add_argument("--condition", required=True)
    p_pr.add_argument("--gain", required=True)
    p_pr.add_argument("--rule", required=True)
    p_pr.add_argument("--run-id", default="")

    p_br = sub.add_parser("brief")
    p_br.add_argument("task")

    args = ap.parse_args()
    mem = RSIMemory(args.dir)
    if args.cmd == "log-episode":
        mem.log_episode(json.loads(args.json))
        print("OK: episode logged")
    elif args.cmd == "log-hypothesis":
        mem.log_hypothesis(json.loads(args.json))
        print("OK: hypothesis logged")
    elif args.cmd == "add-tabu":
        mem.add_tabu(
            task=args.task,
            version=args.version,
            condition=args.condition,
            counterevidence=args.counterevidence,
            rule=args.rule,
            run_id=args.run_id,
        )
        print("OK: tabu recorded")
    elif args.cmd == "add-proven":
        mem.add_proven(
            task=args.task,
            version=args.version,
            condition=args.condition,
            gain=args.gain,
            rule=args.rule,
            run_id=args.run_id,
        )
        print("OK: proven rule recorded")
    elif args.cmd == "brief":
        print(mem.brief(args.task))


if __name__ == "__main__":
    main()
