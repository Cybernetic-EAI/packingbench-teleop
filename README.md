# PackingBench teleoperation

Record human demonstrations for [PackingBench](https://huggingface.co/Cybernetic-Labs)
by teleoperating an OpenArm v2 bimanual robot in Isaac Sim with a **Meta Quest**
headset, then convert them to the GR00T/LeRobot format used for training.

This is the exact script used to record the published 390-episode dataset.

## Relationship to OpenArm

This repository is **an adaptation of OpenArm's own VR data-collection workflow**,
documented at
[docs.openarm.dev/tutorial/data-collection-vr](https://docs.openarm.dev/tutorial/data-collection-vr).

The upstream workflow teleoperates OpenArm in **MuJoCo** via the Dora dataflow
framework. This repository ports that idea to **Isaac Sim** and the PackingBench
scene, task set and recording format. The Quest pose transform and the IK solver
come from OpenArm; the scene, collection plan, dataset writer and format
conversion are ours.

Credit for the headset application, the IK solver and the original teleoperation
approach belongs to the OpenArm project ([enactic/openarm](https://github.com/enactic/openarm)).
Their IK solver and robot model are installed from upstream as dependencies
(see `requirements.txt`) rather than copied into this repository, so you always
get their code from them. If you want the real-robot or MuJoCo workflow, use
their tutorial rather than this repository.

## What you need

| | |
|---|---|
| **Meta Quest headset** | required. Both arms are driven from the Quest controllers; there is no keyboard or gamepad fallback. |
| **OpenArm teleoperation APK** | published by OpenArm — see [Quest setup](#quest-setup). |
| **Isaac Sim 5.1** | the simulator. Scripts run under its bundled Python. |
| **GPU** | Isaac Sim requirements apply. The published dataset was recorded on an RTX A5000. |
| **~1 GB disk** for assets | plus room for recordings (roughly 1.5 GB per 100 episodes). |

## Install

You need **Isaac Sim 5.1** available to whichever Python runs the collector.
Either use a standalone install:

```bash
git clone git@github.com:Cybernetic-EAI/packingbench-teleop.git
cd packingbench-teleop
/path/to/isaac-sim/python.sh -m pip install -r requirements.txt
```

or install Isaac Sim into a virtual environment (Python 3.11 for Isaac Sim 5.1):

```bash
python3.11 -m venv env
env/bin/pip install "isaacsim[all,extscache]==5.1.0" \
    --extra-index-url https://pypi.nvidia.com
env/bin/pip install -r requirements.txt
```

Do not install `numpy` yourself — Isaac Sim pins its own version (1.26 on Isaac
Sim 5.1) and replacing it breaks the simulator.

## Get the assets

The scene, carton, objects and robot USD are **not** in this
repo. They are published as a Hugging Face dataset, pinned to an exact revision
so your recordings match the benchmark.

```bash
python scripts/download_assets.py          # -> ./assets
export PACKINGBENCH_ASSETS=$PWD/assets     # only needed if you moved them
```

## Quest setup

Use the **OpenArm teleoperation APK** — the same app their tutorial uses. This
repository is the receiving end of it.

1. Create a Meta Quest developer account and install Meta Quest Developer Hub.
2. Download the
   [teleoperation APK](https://drive.google.com/file/d/1lLDuoQAcl3YBKPE77F_1Z-8RzXEOFxpm/view)
   and sideload it onto the headset.
3. Launch the app, press the menu button, and enter **your PC's IP address** and
   port **5006** (the port this collector listens on).
4. Tape over the centre-of-eye proximity sensor so the display does not sleep.
5. Wear the headset around your neck and operate with the controllers — you watch
   the Isaac Sim window, not the headset display.

Full instructions: [OpenArm VR data collection](https://docs.openarm.dev/tutorial/data-collection-vr).

### Wire protocol

Only needed if you write your own sender. The collector listens for JSON over UDP
on `0.0.0.0:5006`, one object per datagram:

| field | meaning |
|---|---|
| `rc`, `lc` | right / left controller pose |
| `rf` | reference frame pose (headset origin), optional |
| `rt`, `lt` | right / left trigger, `0.0`–`1.0`, drives the gripper |
| `a`, `b` | buttons: `a` saves the episode, `b` discards it |
| `vl`, `vr` | per-hand validity: `0` valid, `1` stale, `2` invalid. `v` sets both. |

Poses are Unity-style left-handed, converted to right-handed by the receiver:

```json
{"rc": {"x": 0.1, "y": 1.2, "z": -0.3, "qx": 0, "qy": 0, "qz": 0, "qw": 1},
 "lc": {"x": -0.1, "y": 1.2, "z": -0.3, "qx": 0, "qy": 0, "qz": 0, "qw": 1},
 "rf": {"x": 0, "y": 0, "z": 0, "qx": 0, "qy": 0, "qz": 0, "qw": 1},
 "rt": 0.0, "lt": 0.0, "a": false, "b": false, "vl": 0, "vr": 0}
```

Only validity `0` moves an arm, so dropped tracking freezes that arm instead of
throwing it. The pose transform is adapted from OpenArm's `dora-openarm-vr`.

## Record

Pick which of the twelve public benchmark instances to record with `--task`:

```bash
# see the twelve instances and their objects
/path/to/isaac-sim/python.sh teleop_collect_openarm_packingbench.py --list-tasks

# record instance 1 (by index)
PYTHONUNBUFFERED=1 /path/to/isaac-sim/python.sh \
    teleop_collect_openarm_packingbench.py --task 1

# or by instance id
PYTHONUNBUFFERED=1 /path/to/isaac-sim/python.sh \
    teleop_collect_openarm_packingbench.py --task pack_1_close_i1
```

By default this opens an **Isaac Sim window on this machine**. On a headless or
remote box, stream the viewport instead:

```bash
PYTHONUNBUFFERED=1 /path/to/isaac-sim/python.sh \
    teleop_collect_openarm_packingbench.py --task 1 --display streaming
```

`--display streaming` runs Isaac Sim headless and serves a **WebRTC stream on
port 49100**; connect an Isaac Sim WebRTC client to view it. If the streaming
experience file cannot be located automatically, pass it with
`--streaming-experience /path/to/isaacsim.exp.full.streaming.kit`.

| # | instance | objects |
|---|---|---|
| 1 | `pack_1_i1` | shipping_box_small |
| 2 | `pack_1_i2` | stapler |
| 3 | `pack_1_i3` | spray_can |
| 4 | `pack_1_close_i1` | shipping_box_small |
| 5 | `pack_1_close_i2` | stapler |
| 6 | `pack_1_close_i3` | thinner_can |
| 7 | `pack_2_close_i1` | shipping_box_small, stapler |
| 8 | `pack_2_close_i2` | spray_can, hobby_knife |
| 9 | `pack_2_close_i3` | thinner_can, stapler |
| 10 | `pack_3_dense_close_i1` | shipping_box_small, longbox_small, hobby_knife |
| 11 | `pack_3_dense_close_i2` | spray_can, hobby_knife, shipping_box_small |
| 12 | `pack_3_dense_close_i3` | spray_can, longbox_small, shipping_box_small |

Each run records **one** instance. How many episodes you collect for it is up to
you — record until you are satisfied, then quit and relaunch with the next
`--task`. Episodes accumulate in the same dataset directory, so you can return to
an instance later and add more.

**A note on mixing:** episode length varies several-fold across these tasks, and
frame-sampling trainers weight tasks by *frames*, not episodes. If you intend to
train on your own data, decide the mix deliberately rather than recording equal
episode counts everywhere.

While recording:

| input | action |
|---|---|
| controller pose | moves the matching end effector |
| index triggers | grippers |
| `A` | save episode, reset scene, next |
| `B` | discard episode, reset scene, next |

On the first valid pose each hand calibrates to the robot's current end-effector
position, so there is no startup jump.

### Environment variables

| variable | default | meaning |
|---|---|---|
| `PACKINGBENCH_ASSETS` | `./assets` | asset root from `download_assets.py` |
| `PACKINGBENCH_DATASET_DIR` | `./openarm_packingbench_dataset_1` | where episodes are written |
| `PACKINGBENCH_RECORDINGS` | `./teleop_recordings` | optional video output |
| `OPENARM_MJCF` | resolved from the installed `openarm_mujoco` package | override the MuJoCo model for the IK |

## Convert to GR00T / LeRobot

```bash
python convert_openarm_to_groot.py \
  --raw-dir ./openarm_packingbench_dataset_1 \
  --out-dir ./openarm_packingbench_groot_lerobot \
  --fps 30 --train-count <N_EPISODES>
```

`openarm_bimanual_config.py` is the modality config for finetuning: single-frame
state, 16-step absolute non-EEF action, four cameras.

Validate the output before training:

- parquet row count per episode equals the mp4 frame count
- `info.json` fps equals the encode rate
- **gripper action magnitudes stay below ~0.8** — they are radians. An early
  version of the converter emitted degrees (±45) against radian state (±0.785),
  a silent 57x mismatch that trains to a low loss and then fails completely.

## How the IK works

Both arms are solved by `openarm_control`, OpenArm's own MuJoCo-based solver,
installed from upstream. The `openarm_mujoco` package supplies the MJCF model it
loads. MuJoCo is used purely for kinematics — Isaac Sim owns all physics and
rendering. The same solver runs at evaluation time, so recorded joint
trajectories are reproducible by an evaluated policy.

## Known limitations

- Recording captures **every physics step**; the 30 fps label sets playback
  timing only.
- Interrupted recordings leave `_tmp_recording_episode_*` directories. They are
  not episodes and must be deleted before conversion, including the trailing
  partial one.
- The twelve instances are fixed by the benchmark. Adding your own means
  editing `INSTANCES` in the script, which takes you off-benchmark.

## Quick start

```bash
git clone git@github.com:Cybernetic-EAI/packingbench-teleop.git
cd packingbench-teleop
/path/to/isaac-sim/python.sh -m pip install -r requirements.txt
python scripts/download_assets.py
# sideload the OpenArm APK, point it at this PC on port 5006
PYTHONUNBUFFERED=1 /path/to/isaac-sim/python.sh \
    teleop_collect_openarm_packingbench.py --task 1
```

## Licence and attribution

The PackingBench-specific code here (scene setup, collection plan, dataset
writer, format conversion) is ours; see `LICENSE`.

`openarm_control`, `openarm_mujoco` and the Quest teleoperation APK are from the
[OpenArm project](https://github.com/enactic/openarm), Apache-2.0, (c) Enactic,
Inc. They are **not redistributed here** — pip installs them from upstream, and
the APK is downloaded from OpenArm. The Quest pose transform in the collector is
adapted from their work; see `NOTICE`.

Runtime assets are distributed separately under their own terms; see the asset
repository.
