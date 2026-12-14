# Ralphthon participant guide

On December 15, 2026, your team will adapt a shared OpenWAM policy for three DexBench tasks. The event branch is the public [DexBench v1.0.1](https://github.com/RLWRLD/DexBench/releases/tag/v1.0.1) release plus these participant files. Start with the pass-through policy in `submission/wrapper.py`. After the deadline the organizers run your submitted commit on the same private starts as the other teams. Each episode scores its stage progress (a success earns 100%), scaled by the real-time factor in [AGENTS.md](AGENTS.md). Event results are scored separately from the public DexBench leaderboard.

| Task | Objective | Public Train run | Public seed |
| --- | --- | --- | ---: |
| R2 | Retrieve the requested beverage from a crowded shelf | `tc1_mf3` | 6224796 |
| L1 | Sort the required bags from the moving conveyor into the tote | `train_a` | 9393571 |
| M5 | Place a part into the empty compartment of a moving kit box | `bolt_m24` | 6725162 |

Each task has five public starts, numbered 0–4. A sample replays one of them by default. The participant image resolves the track’s checkpoint alias and records the exact model revision and checksum in the run manifest. Keep generated run outputs outside your team repository. The track definition gives each task's run name and the half-open slice of public starts `[0, 5]` for the existing DexBench `v1` evaluator. It verifies the public assets and frozen rows before running. [Track definition](hackathon/track.json)

### Connect and start your wrapper

Use the SSH command or alias supplied for your team. Run the remaining commands **inside your assigned participant container**. It includes the evaluator at `/participant/DexBench`, read-only evaluation inputs and the OpenWAM client. Your team folder `$TEAM_DIR` (`/team/<team name>`) is on a persistent volume. Keep your checkout and notes there: the rest of the container, including `/root` and `/tmp`, is reset when the container restarts. Sample outputs go to `/output`, which is also in your team folder. Run long commands inside `tmux` so they survive a dropped SSH connection.

```sh
ssh TEAM_SSH_ALIAS
```

Make a writable checkout of the public event branch. Start your team branch at the exact revision in your participant image.

```sh
git clone --single-branch --branch hackathon/ralphthon-2026-12 \
    https://github.com/RLWRLD/DexBench.git "$TEAM_DIR/ralphthon"
cd "$TEAM_DIR/ralphthon"
git switch -c team-entry "$(git -C /participant/DexBench rev-parse HEAD)"
```

The container already holds the shared server's URL and credentials, and login shells load them. The health check in the launch script verifies the remote model's camera and action contract. Your wrapper listens on loopback port 5818 and authenticates the simulator with the separate local token created by the participant image.

```sh
cd "$TEAM_DIR/ralphthon"
bash hackathon/serve.sh
```

Leave this shell running. After editing `submission/wrapper.py`, stop the wrapper with Ctrl-C and run the last command again. [Policy contract and event rules](AGENTS.md)

### Run the public samples

Open a second SSH session to the same participant container. Run these commands from the image's evaluator checkout. Use a fresh output directory each time.

```sh
cd /participant/DexBench
OUT=$(mktemp -d /output/ralphthon.XXXXXX)
for task in r2 l1 m5; do
    /isaac-sim/python.sh hackathon/sample.py "$task" "$OUT/$task" || break
done
```

Add `--start N` (0–4) to replay another public start, or `--episodes K` to run K consecutive starts in one run. A run spends about a minute starting the simulator, then one to three minutes per episode. Run at most two samples at once in one container; a third leaves too little memory and barely adds GPU throughput.

For a preparation-only check, run `/isaac-sim/python.sh hackathon/sample.py r2 "$OUT/r2-prep" --prepare_only`. This writes the composed configuration and run manifest without starting the simulator or calling the policy.

A completed sample prints success, progress and the run's real-time ratio R. Read the terminal verdict and recorded stage events in `$OUT/<task>/arena/<run>/episode_results_rebuild0.jsonl`. The four camera videos and the HDF5 trajectory are beside it. The file `$OUT/<task>/inventory.json` lists the output artifacts with their hashes.

### Submit your final commit

Push your team branch `team-entry` to a **public** GitHub repository; private repositories are not scored. Register the repository URL with the organizers in the morning. Replace the placeholder with **your team's** repository URL. Include any helpers imported by your wrapper under `submission/`.

```sh
cd "$TEAM_DIR/ralphthon"
git add submission/
git diff --cached
git commit -m "Submit team policy"
git remote add team 'https://github.com/<team>/<repository>.git'
git push -u team team-entry
git rev-parse HEAD
git ls-remote team refs/heads/team-entry
```

The two SHAs must match. At 15:30 the organizers record the head of `team-entry` in every registered repository and score that commit; pushes after 15:30 are not used. Each team gets its recorded SHA to confirm. To submit the unchanged starter, skip the add and commit steps and push the existing commit. Questions go to the operations desk or the Discord channel #운영-질문.

### How the final run works

At 15:30 the organizers stop the team containers. Nothing in your container is used for scoring: not your `$TEAM_DIR` volume, not `/tmp`, not packages you installed or processes you left running. Each submitted commit is cloned fresh onto a separate organizer container started from the same image, and `submission/wrapper.py` runs there as an unprivileged user without GPU access, with the OpenWAM client and an organizer `OPENAI_API_KEY` in its environment.

If the wrapper imports a package the image does not have (the image has no `openai` package, for example), list it in `submission/requirements.txt`. The scorer installs that file with pip into an empty folder before the run; if the install fails, the run scores 0. Check before you submit that the file installs on its own:

```sh
rm -rf /tmp/reqcheck && /usr/bin/python3 -m pip install --target /tmp/reqcheck -r submission/requirements.txt
```

There is no interim evaluation. The five public starts per task are the only runs before the deadline; the final run uses 20 private starts per task.

---

<h1 align="center">DexBench</h1>
<p align="center"><strong>Measuring dexterity where it matters.</strong></p>
<p align="center">
  <a href="https://dexbench.ai/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/media/dexbench/rlwrld-dark.svg">
      <img src="docs/media/dexbench/rlwrld-light.svg" alt="RLWRLD" width="112">
    </picture>
  </a>
</p>
<p align="center">
  <a href="https://dexbench.ai/"><img src="docs/media/dexbench/link-website.svg" alt="Website" height="36"></a>
  <a href="https://dexbench.ai/#tasks"><img src="docs/media/dexbench/link-tasks.svg" alt="Tasks" height="36"></a>
  <a href="https://dexbench.ai/#leaderboard"><img src="docs/media/dexbench/link-leaderboard.svg" alt="Leaderboard" height="36"></a>
  <a href="docs/Getting_Started.md"><img src="docs/media/dexbench/link-documentation.svg" alt="Documentation" height="36"></a>
  <a href="https://huggingface.co/collections/RLWRLD/dexbench"><img src="docs/media/dexbench/link-hugging-face.svg" alt="Hugging Face" height="36"></a>
  <a href="https://docs.manifold.bifrost.ai/benchmarks/dexbench"><img src="docs/media/dexbench/link-manifold.svg" alt="Manifold" height="36"></a>
  <img src="docs/media/dexbench/report-coming-soon.svg" alt="Tech Report on arXiv — Coming soon" height="36">
</p>

https://github.com/user-attachments/assets/215a0ed3-2d89-4b14-a2c9-0ecd34658131

**DexBench evaluates dexterous manipulation across 15 tasks in four industrial environments.**
Built on IsaacLab-Arena with Newton physics, it brings five-finger, bimanual manipulation
into retail stores, logistics centers, manufacturing lines and hotel service spaces.

- **Real work, full scenes.** Cluttered shelves, moving conveyors, tight insertions and tool use.
- **Diverse physical interactions.** Rigid objects, contact-rich manipulation, deformable bags and paper, and liquids.
- **Reproducible evaluation.** Frozen start states and task-specific tests of object, spatial and physical generalization.

## Environments

<table>
  <tr>
    <td align="center" width="25%"><a href="https://dexbench.ai/#db_r1"><img src="docs/media/dexbench/e1.jpg" alt="Retail store environment" width="100%"></a><br><strong>Retail</strong><br><sub>3 tasks · Picking &amp; placement</sub></td>
    <td align="center" width="25%"><a href="https://dexbench.ai/#db_l1"><img src="docs/media/dexbench/e2.jpg" alt="Logistics center environment" width="100%"></a><br><strong>Logistics</strong><br><sub>4 tasks · Sorting &amp; packing</sub></td>
    <td align="center" width="25%"><a href="https://dexbench.ai/#db_m1"><img src="docs/media/dexbench/e3.jpg" alt="Manufacturing environment" width="100%"></a><br><strong>Manufacturing</strong><br><sub>5 tasks · Assembly &amp; fastening</sub></td>
    <td align="center" width="25%"><a href="https://dexbench.ai/#db_h1"><img src="docs/media/dexbench/e4.jpg" alt="Hotel food and beverage environment" width="100%"></a><br><strong>Hotel F&amp;B</strong><br><sub>3 tasks · Stacking &amp; serving</sub></td>
  </tr>
</table>

Explore [all tasks and demonstrations](https://dexbench.ai/#tasks) on the website.

## Get started

### Installation

This release includes **evaluation and OpenXR teleoperation**. Training datasets are
available on Hugging Face; data-generation and model-training scripts are not included.

1. **Set up the simulator** — follow [Getting started](docs/Getting_Started.md) to clone the repo, download assets and evaluation data, and build the Docker image.
2. **Connect your policy** — use the [policy integration guide](scripts/evaluation/eval_launch/CONNECT_YOUR_POLICY.md).
3. **Run and score** — follow the [evaluation quickstart](scripts/evaluation/eval_launch/QUICKSTART.md).

The simulator needs an NVIDIA GPU with RT cores; the policy server can run on a separate machine.

### Run on Manifold

To avoid downloading assets, building Docker images and finding an RT-core GPU, run DexBench
on [Manifold](https://docs.manifold.bifrost.ai/benchmarks/dexbench). A single command splits
the evaluation across parallel cloud GPUs, connects to your policy wherever it runs, and
returns results with failure analysis and episode replays. At launch, your first DexBench
runs are free.

## Resources

| Resource | Contents |
| :-- | :-- |
| [Evaluation protocol](docs/Eval_Protocol.md) | Generalization cells, episode caps and scoring |
| [Datasets](https://huggingface.co/datasets/RLWRLD/DexBench-datasets) | Per-task and multitask demonstrations in LeRobot v3.0 format |
| [Teleoperation](docs/Getting_Started.md#6-teleoperate-with-a-meta-quest-over-openxr) | Meta Quest setup and demonstration recording |
| [Leaderboard submissions](docs/Leaderboard_Submission.md) | Required results and submission format |
| [Manifold](https://docs.manifold.bifrost.ai/benchmarks/dexbench) | Hosted DexBench evaluation on cloud GPUs, with failure reports and episode replays |

## License

RLWRLD-authored code is licensed under [Apache-2.0](LICENSE); see [NOTICE](NOTICE).
Assets, datasets, models and runtime binaries retain their own terms.
See [asset attribution](https://huggingface.co/datasets/RLWRLD/DexBench-assets/blob/main/ASSET_LIST.md) for the asset-specific notices.
