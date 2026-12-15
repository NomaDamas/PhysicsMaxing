# Getting started with DexBench

[Back to DexBench](../README.md) · [Evaluation quickstart](../scripts/evaluation/eval_launch/QUICKSTART.md)

Run host commands from the repository root. Simulation commands run inside Docker.

## 1. Install

Prerequisites on the host: `git`, `python3`, the Hugging Face CLI
(`pip install -U huggingface_hub`), Docker with the NVIDIA container toolkit, and a
Hugging Face account that can read
[`RLWRLD/DexBench-assets`](https://huggingface.co/datasets/RLWRLD/DexBench-assets),
[`RLWRLD/DexBench-eval`](https://huggingface.co/datasets/RLWRLD/DexBench-eval)
and [`RLWRLD/DexBench-datasets`](https://huggingface.co/datasets/RLWRLD/DexBench-datasets).
Git LFS is not necessary.

**GPU.** The simulator renders every Run's cameras with Isaac Sim's RTX renderer,
so evaluation (and teleoperation) needs an NVIDIA GPU with RT cores: a GeForce
RTX, RTX PRO or L40S-class card with at least 16 GB (Isaac Sim 6.1's minimum is a
GeForce RTX 4080). Isaac Sim does not support GPUs without RT cores, such as
A100, H100 and H200. Those GPUs can still host the policy server, which the
simulator reaches over the network: `run_benchmark_cell.py --set remote_host=…`
for a ZeroMQ or websocket server, `--set remote_url=…` for an HTTP server.

Clone the repository. Then initialise only the two source checkouts that the
Docker image copies, IsaacLab-Arena and its Isaac Lab. The other nested checkouts
are not necessary:

```bash
# host
hf auth login

git clone git@github.com:RLWRLD/DexBench.git
cd DexBench
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init submodule/isaaclab_arena
GIT_LFS_SKIP_SMUDGE=1 git -C submodule/isaaclab_arena submodule update --init submodules/IsaacLab
```

## 2. Assets

The assets are not in Git. They are the Hugging Face dataset
[`RLWRLD/DexBench-assets`](https://huggingface.co/datasets/RLWRLD/DexBench-assets),
and `reproducibility/assets.lock.json` pins the commit of it that this checkout
uses. `scripts/download_assets.sh` downloads that commit into `assets/`, which Git
ignores:

```bash
# host, in the checkout
./scripts/download_assets.sh
```

Use a real directory for `assets/`. To keep the snapshot on another disk, bind-mount
its directory at `assets/`. The downloader and submission preparation refuse a symbolic
link at that path.

The script checks the SHA-256 of `assets/asset-upload-manifest.json` against
`receipt_sha256` in the lock. It uses that receipt to verify the source tree and
the size and SHA-256 of each asset. On a second run it downloads only missing or
changed files, including the receipt itself if it needs repair.

For part of the payload, name the folders, relative to `assets/`:
`./scripts/download_assets.sh --include "embodiments/simready/rby1m_wujihand2_beta2/**" --include "env/e4_hotel_fb/**"`.
The script then also downloads the small files that every part needs: the indexes,
reference views, sidecars and documents (about 7 MB; the receipt lists them with
`"storage": "git"`). An environment says which payload to download when an asset is
missing.

After a `git pull` that changes the lock, run the script again. If the new snapshot
no longer has a file, the check refuses it; `--prune` deletes such files. Run the
script on the host as your own user, never from a container: files a container
writes are root-owned. The dataset card, `assets/README.md`, lists the contents and
the license terms.

### Asset licensing

[`ASSET_LIST.md`](https://huggingface.co/datasets/RLWRLD/DexBench-assets/blob/main/ASSET_LIST.md)
(`assets/ASSET_LIST.md` after the download) records the identified contributor grants, exclusions
and generated texture sources. It is a partial attribution register, not a license
for the entire repository. Preserve package licenses and notices; unresolved
permissions remain unresolved.

## 3. Datasets

The data is in two Hugging Face datasets:

- [`RLWRLD/DexBench-eval`](https://huggingface.co/datasets/RLWRLD/DexBench-eval):
  the frozen start-state rows and the start-state sets that evaluation replays (`eval/db_conditions/`).
- [`RLWRLD/DexBench-datasets`](https://huggingface.co/datasets/RLWRLD/DexBench-datasets):
  the training sets, one LeRobot v3.0 dataset for each of the 15 tasks (`db_r1/`
  to `db_h3/`) and one for all tasks (`multitask/`).

`reproducibility/datasets.lock.json` pins the revision of each, and
`scripts/download_datasets.sh` downloads at that revision. `--revision` overrides
the pin.

Evaluation needs the frozen start-state rows and their supporting inputs:

```bash
# host, in the checkout
./scripts/download_datasets.sh --eval-conditions
```

This command downloads `eval/db_conditions/` from
`RLWRLD/DexBench-eval`. It checks
every row file against the frozen sets in
`source/dexbench_arena/dexbench_arena/benchmark/frozen/`, and checks Retail - Task 1's layout sets,
Manufacturing - Task 5's piles and Hotel - Task 3's saved in-hand starts against
`benchmark/frozen/inputs.json`. The check needs only `python3`. Then it installs
the files in the checkout, in `outputs/db_conditions/`.
It refuses to overwrite a local file that differs; `--force` replaces it.

Without `--eval-conditions`, the script downloads a repository into
`${DEXBENCH_DATASETS_ROOT:-$HOME/datasets}/dexbench_arena`: `RLWRLD/DexBench-eval`,
or the repository that `--repo-id` names. It gives its other arguments to
`hf download`, so `--include` selects a part. For example, the multitask training
set:

```bash
# host, in the checkout
./scripts/download_datasets.sh --repo-id RLWRLD/DexBench-datasets --include "multitask/**"
```

The `multitask` entry of the lock gives this repository's revision and this set's
path.

The episode caps are fixed data in the package:
`source/dexbench_arena/dexbench_arena/benchmark/demo_lengths/` holds the episode
lengths of each task's training demos, and `benchmark/spec.py` derives each cap
from them ([Eval_Protocol.md](../docs/Eval_Protocol.md), §8). Evaluation does not
need the training sets.

## 4. Docker

Isaac Sim is the runtime; every `/isaac-sim/python.sh` command below runs in the
container, from `/workspaces/dexbench_arena`. [docker/README.md](../docker/README.md)
is the Docker guide. Build the image from the two source checkouts of step 1:

```bash
# host, in the checkout
python3 docker/build.py
```

Then open a shell with [the run command](../docker/README.md#run). It mounts
`assets/` read-only and `outputs/`, where the frozen rows of step 3 are. The image
carries the committed source: commit a change and build again before you run it.
In the container, this checks the package:

```bash
/isaac-sim/python.sh -c "import dexbench_arena; dexbench_arena.register_components()"
```

The Kit-free tests run with `/isaac-sim/python.sh -m pytest source/dexbench_arena/tests`
in the container.

## 5. Evaluate a policy

The simulator needs an NVIDIA GPU with RT cores (**GPU** in §1). The policy server
can run on another machine.

The wrappers under `scripts/evaluation/` launch Arena's runners with DexBench's
environments added to Arena's environment registry. Call them, not the upstream
scripts: upstream does not know a `dexbench_`-prefixed environment.

One environment, one policy, one episode:

```bash
# container
/isaac-sim/python.sh scripts/evaluation/policy_runner.py \
    --viz none --policy_type zero_action --num_episodes 1 \
    dexbench_retail_v1_environment \
    --scene_layout fc_260821 --task retrieve_beverage_from_clutter --anchor Fridge \
    --embodiment dexbench_rby1_wuji2_joint
```

`--viz kit` opens a window to watch the run; it needs a display. The zero-action
policy holds still, so the episode ends at the task's time limit. Building the
scene takes most of the run. `--num_steps <n>` in place of `--num_episodes` stops
after `n` steps; a run that stops before an episode ends writes no episode result
and no video.

Outputs (videos with `--record_camera_video` / `--record_viewport_video`,
per-episode results, the report) land in a timestamped directory under
`--output_base_dir`. `--record_dataset` adds an Isaac Lab HDF5 dataset of every
episode's actions, observations and states; `--record_dataset_images` adds the
camera frames.

A typed Arena experiment, or a legacy `{"jobs": [...]}` JSON:

```bash
# container
/isaac-sim/python.sh scripts/evaluation/experiment_runner.py \
    --viz kit \
    --experiment_config scripts/evaluation/dexbench_zero_action_jobs_config.json
```

Check the benchmark pipeline before a model of your own: the eval launcher runs
the policy server kit's `HoldPose` (it holds the robot still) on Retail - Task 2's Train
cell, then scores it ([QUICKSTART.md](../scripts/evaluation/eval_launch/QUICKSTART.md),
path A). A model in the benchmark runs behind a policy server: a registered model
by its key, a model of your own by its client block (`--model-entry`,
[CONNECT_YOUR_POLICY.md](../scripts/evaluation/eval_launch/CONNECT_YOUR_POLICY.md)).

The benchmark: run one model on one cell from the cell's checked-in file, then
score the cells.

```bash
# container
/isaac-sim/python.sh scripts/evaluation/run_benchmark_cell.py --task <t> --cell <cell> --model <key> \
    --output outputs/db_<t>_eval_<cell>_<key> --checkpoint <label> -- --viz none
/isaac-sim/python.sh scripts/evaluation/score_benchmark_cells.py score --task <t> \
    --results train=<dir> ga_o=<dir> ... --json report.json
```

[Eval_Protocol.md](../docs/Eval_Protocol.md) describes the cells, how a task is
scored, and how to serve each policy.

To record an official entry in Docker, start with the [submission launch](../docker/README.md#start-a-leaderboard-submission).
When submissions open, submit leaderboard entries to the separate repository
[RLWRLD/DexBench-leaderboard](https://github.com/RLWRLD/DexBench-leaderboard). The
[submission guide](../docs/Leaderboard_Submission.md) defines the required results,
complete success/failure trajectories, videos and release-settings validation.

### Reference checkpoints

GR00T and RLDX each use one step-60,000 checkpoint across all 15 tasks.
The candidate snapshots are private. Downloading them requires access to each Hub
repository. Both server revisions below are public. Both policies ran on the same frozen Retail - Task 2 (`r2`) Train row in v1.

| Model key | Checkpoint at its evaluated revision | SHA-256 of `MANIFEST.sha256` |
| --- | --- | --- |
| `gr00t` | [RLWRLD/DexBench-GA-GR00T-N1.7-multitask](https://huggingface.co/RLWRLD/DexBench-GA-GR00T-N1.7-multitask/tree/35218bb386357f6888cade91de2c9e7bcb450602) | `eae4f60df12c722ea434f3d42af9a53ccd922288bcf06ea1abd9b91330b65757` |
| `rldx11` | [RLWRLD/DexBench-GA-RLDX-1.1-multitask](https://huggingface.co/RLWRLD/DexBench-GA-RLDX-1.1-multitask/tree/fd1b1d80b4a1308c69da67297a5eb16c1065a524) | `4fb7197006e996542ef126e4d063f436a9c82f1c8c946c2f2ececb90fea274e5` |

**Download and verify.** In the model server environment, select a snapshot from the
table. Use its full commit from the link and its manifest digest. For GR00T:

```bash
MODEL=gr00t
REPO=RLWRLD/DexBench-GA-GR00T-N1.7-multitask
REV=35218bb386357f6888cade91de2c9e7bcb450602
DIGEST=eae4f60df12c722ea434f3d42af9a53ccd922288bcf06ea1abd9b91330b65757
CKPT="$PWD/checkpoints/$MODEL"
hf download "$REPO" --revision "$REV" --local-dir "$CKPT"
(cd "$CKPT" && printf '%s  MANIFEST.sha256\n' "$DIGEST" | sha256sum -c - && sha256sum -c MANIFEST.sha256)
```

**Serve the selected model.** Install the corresponding server environment from the
linked source revision and run its command in that checkout. Use the absolute `CKPT`
path from the download. These commands bind to loopback. The simulator must be able
to reach that address. For GR00T, set `TOKEN_FILE` to a file
containing your policy-server token and set `DEXBENCH_POLICY_API_TOKEN` to the same
value in the simulator.

- **GR00T N1.7** uses the left head camera, left wrist and right wrist in that order.
  Generate the simulator's joint contract with those three cameras as described in
  [the evaluation protocol](Eval_Protocol.md#5-serve-a-policy). [GR00T server source](https://github.com/RLWRLD/DexBench-Isaac-GR00T/tree/0acbcf9027240a622371da057dcbb2e86e233b41)

  ```bash
  python -m gr00t.eval.run_gr00t_server --model-path "$CKPT" --embodiment-tag NEW_EMBODIMENT \
      --host 127.0.0.1 --port 5810 --api-token-file "$TOKEN_FILE"
  ```

- **RLDX-1.1** uses the eager server profile with ten uniform denoising steps. Add the
  same source checkout to the simulator so the client can import
  `rldx.serving.server.PolicyClient`. For Docker, add
  `--mount "type=bind,src=$PWD/../RLDX-1,dst=/opt/RLDX-1,readonly"` to
  `docker run` with the checkout beside DexBench. Inside the container, run
  `export PYTHONPATH="/opt/RLDX-1${PYTHONPATH:+:$PYTHONPATH}"` before starting the evaluation. [RLDX-1 v1.1.0](https://github.com/RLWRLD/RLDX-1/tree/021f77618318b96eab3a7de2665a2e7813a1dfca)

  ```bash
  python -m rldx.eval.run_rldx_server --model-path "$CKPT" --embodiment-tag GENERAL_EMBODIMENT \
      --host 127.0.0.1 --port 5813 --device cuda --runtime-profile eager \
      --denoising-timesteps 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9
  ```

**Run one episode.** In the simulator shell, set `MODEL`, `REPO`, `REV` and `DIGEST`
to the values for the model you started. From the DexBench checkout with the frozen
conditions installed, run the first row of Retail - Task 2’s Train run `tc1_mf3` in v1.

```bash
/isaac-sim/python.sh scripts/evaluation/run_benchmark_cell.py --task r2 --cell train --version v1 \
    --model "$MODEL" --slices '{"tc1_mf3":[0,1]}' --checkpoint "$REPO@$REV" \
    --checkpoint-sha256 "$DIGEST" --output "outputs/baseline-$MODEL" -- --device cuda:0 --viz none
```

The run manifest records the checkpoint identity. This one row checks the serving
connection and episode recording. Benchmark scores require the full scored cells.

A report is `complete` only when every headline model ran every cell.
[Eval_Protocol.md](../docs/Eval_Protocol.md), §10, tells you how to read a report
without every headline model.

## 6. Teleoperate with a Meta Quest over OpenXR

Teleoperation needs two container shells: one runs the CloudXR server, the other
the simulation. Arena retargets the headset's poses and solves IK inside the scene.

Open the ports CloudXR needs on the host, once per machine (`48322/tcp` only in
HTTPS proxy mode):

```bash
# host
sudo ufw allow 49100/tcp   # signaling
sudo ufw allow 47998/udp   # media stream
sudo ufw allow 48322/tcp   # proxy, HTTPS mode only
```

Use the Docker guide to start both shells with the shared CloudXR directory and
give the simulation container access to your desktop. [CloudXR for teleoperation](../docker/README.md#cloudxr-for-teleoperation)

In the first shell, start the CloudXR server. It keeps the shell; start it before
the simulation and keep it running. The image contains the CloudXR profile that
the command reads:

```bash
# first shell - inside the container
/isaac-sim/python.sh -m isaacteleop.cloudxr \
  --cloudxr-install-dir /cloudxr --accept-eula \
  --cloudxr-env-config=/workspaces/dexbench_arena/docker/cloudxr_quest3.env
```

In the second shell, teleoperate. The example runs Retail - Task 2 (retrieve a drink from
the refrigerator clutter) in the retail_v1 store with the RBY1-M Wuji Hand 2:

```bash
# second shell - inside the container
cd /workspaces/dexbench_arena
source /cloudxr/run/cloudxr.env

/isaac-sim/python.sh scripts/teleop/teleop.py \
    --viz kit --device cuda:0 \
    dexbench_retail_v1_environment \
    --scene_layout fc_260821 --task retrieve_beverage_from_clutter --anchor Fridge \
    --teleop_device openxr \
    --embodiment dexbench_rby1_wuji2 --arm_mode dual_arm \
    --start_pose teleop_home --rby1_control_hz 30
```

On the Quest, open the [1.4 web client](https://nvidia.github.io/IsaacCapture/client/release-1.4.x/),
enter the simulation host's LAN IP, and accept the certificate for that host on port 48322.
Select **Connect** and enable hand tracking. In the Isaac Lab window select **XR → Start AR**,
then press **B** with that window focused to take control.

`--arm_mode` takes
`left`, `right` or `dual_arm`. `--start_pose teleop_home` names the start pose
(the task's default otherwise), and `--rby1_control_hz 30` controls and records
the robot at 30 Hz, the rate a policy runs at.

To record demonstrations, use `record_demos.py` with the same arguments, an
output file and a target count. The CloudXR server must still run:

```bash
# second shell - inside the container
/isaac-sim/python.sh scripts/teleop/record_demos.py \
    --viz kit --device cuda:0 \
    --dataset_file outputs/my_demos.hdf5 \
    --num_demos 5 --num_success_steps 15 \
    dexbench_retail_v1_environment \
    --scene_layout fc_260821 --task retrieve_beverage_from_clutter --anchor Fridge \
    --teleop_device openxr \
    --embodiment dexbench_rby1_wuji2 --arm_mode dual_arm \
    --start_pose teleop_home --rby1_control_hz 30
```

`outputs/` is the directory the run command mounts from the host. A take that meets the success condition is saved. A take explicitly saved on an operator reset carries its actual verdict. Keep `--num_success_steps` near 15. With
1, a demonstration ends the first time the success condition is true, and for a
place task the object then still moves in the last frame. Such episodes rarely
replay.

Each row in `<stem>.episodes.jsonl` names its HDF5 demo in `exported_demo` and carries that
demo's boolean `success`. A discarded take has both fields set to `null`. To check an older
session, run this inside the container after the recorder exits:

```bash
/isaac-sim/python.sh scripts/teleop/migrate_episode_verdicts.py outputs/my_demos.hdf5
```

Add `--output outputs/my_demos.repaired.episodes.jsonl` to write a new sidecar after validation.
Use the original recording and its complete episode log. In a legacy session, a reset could save
a failure and the next success could repeat its demo name. The migration checks the old writer’s
numbering across the session, matches saved takes in order, and verifies every sample count.
If the checks fail, inspect the original files before using the session.

For a collection recording that saved a reset before a successful take, check the HDF5 row map
with the same command and `--collection-rows`. Add `--output outputs/my_demos.repaired.hdf5`
to write the corrected map to a new recording. A saved HDF5 group can have zero action samples.
The migration requires a recorded trajectory for each group before it reassigns collection rows.
If a group has zero samples, inspect the source recording before using its map.

To use a repaired recording and its sidecar,
place copies in a separate directory with matching stems. Keep the originals together.

## Local Python

For package-level checks only (imports, metadata, linting); Isaac Sim and
IsaacLab-Arena runtime work goes through Docker.

```bash
uv venv
uv pip install -e source/dexbench_arena
```
