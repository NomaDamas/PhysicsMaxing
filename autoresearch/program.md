# autoresearch (DexBench Ralphthon Track 2 Adaptation)

Adapted from Andrej Karpathy's [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch)
for autonomous, bounded-budget, zero-harm evolution of DexBench hybrid controllers
(`submission/ctl_{l1,m5,r2}/controller.py`).

## Fixed vs Mutable Scope

| File | Role | Mutable by Agent? |
|---|---|:-:|
| `autoresearch/evaluate.py` | Fixed ground-truth evaluator (like Karpathy's `prepare.py`): kernel tests, 15-ep Exp 0 open-loop replay, 30-ep shifted-stance perturbation stress suite, AST `base-frame constants = 0` audit, composite `val_loss` | **NO (read-only)** |
| `submission/wrapper.py`, `kinematics.py`, `memory.py`, `vision.py` | Frozen shared runtime kernel & kinematic/visual primitives | **NO (unless round ruling)** |
| `submission/ctl_<task>/controller.py` | The single active target file per iteration (like Karpathy's `train.py`) | **YES** |
| `autoresearch/results.tsv` | Append-only experiment log (`commit\tval_loss\tmax_ms\tstatus\tdescription`) | **Append only** |

## Constraints (Hard Disqualification -> `status = crash / discard`)
1. **Zero exceptions & zero fallbacks** across all clean and shifted-stance episodes.
2. **`base_frame_constants == 0`** (enforced by static AST audit in `bench.py`).
3. **Zero-Harm (`G == 0`)**: zero false interventions on any succeeding Exp 0 episode **and** zero false interventions under `±0.05 rad` shifted-stance perturbation.
4. **Latency budget**: `max_call_ms < 200.0 ms`, `mean_call_ms < 20.0 ms` (protects `R <= 2.0`).
5. **No new packages**: pure stdlib + `numpy`, `cv2`, `PIL` only.

## Goal & Simplicity Criterion (Karpathy Principle)
Minimize scalar **`val_loss`** printed by `python3 autoresearch/evaluate.py`:

```
val_loss = 0.60 * unaddressed_fail_rate
         + 0.25 * perturbed_good_false_rate
         + 1.00 * r2_rt_penalty
         + 0.05 * (mean_call_ms / 1000.0)
         + 0.0001 * ctl_loc
```

**Simplicity criterion**: all else being equal, simpler is better.
- Removing lines / branches while maintaining equal or better `val_loss` is a **keep** (simplification win).
- Adding fragile complexity for negligible gain or causing any perturbed false firing is a **discard** (revert immediately and record Tabu in `harness/memory/repair_memory.json`).

## The Autonomous Loop

```
LOOP:
  1. Inspect git HEAD, `autoresearch/results.tsv`, and `harness/rsi_memory.py brief <task>` (Tabu rules).
  2. Propose ONE hypothesis and edit `submission/ctl_<task>/controller.py`.
  3. Run: `python3 autoresearch/evaluate.py > run.log 2>&1`
  4. Parse: `grep "^val_loss:\|^status_gate:\|^max_call_ms:" run.log`
  5. Log one tab-separated row to `autoresearch/results.tsv` (and sync Tabu/Proven to `harness/memory/`).
  6. If `status_gate == PASS` AND `val_loss < best_val_loss`:
       KEEP (advance branch / snapshot into `lanes/<task>/vNN/`, hot-deploy to `:5838` for live A/B confirmation).
     Else:
       DISCARD (restore previous `controller.py`, log counterevidence to `repair_memory.json`).
```

## Live Confirmation Tier (Real Physics Ground Truth)
Offline `val_loss` runs in ~2 seconds and filters out 95% of bad ideas (especially `G > 0` regressions like `exp1`–`exp4`).
Every kept improvement is queued to the isolated container server (`:5838`, `harness/queue_runner.py`) for 5-episode live Isaac Sim confirmation under `h.py` Judge rules.
