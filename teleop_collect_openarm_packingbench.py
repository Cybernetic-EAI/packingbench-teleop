"""
PackingBench v0.2 episode collection: Meta Quest teleop for OpenArm bimanual.

This is teleop_demo_openarm_quest_picknplace.py adapted to the PackingBench
v0.2 scene contract so collected episodes match the benchmark exactly:
  - Background: the warehouse packing-area package from the PackingBench asset release
    (backgrounds/packing_area_simple/scene.usd). Origin at the
    table surface center, x = table long axis, y = away from the robot,
    floor z=0, work surface z=0.994.
  - Robot: on the floor at (0, -0.5), base z=0.594, facing the table (as in
    the benchmark openarm_v2_bimanual.yaml).
  - Carton: the full-scale HF carton asset at (0, -0.14), flaps open.
  - Pick objects + prompt: chosen with --task, which selects one of the twelve
    public benchmark instances. Each run records that one instance; how many
    episodes you collect for it is up to you (just stop when you are done).
    Asset scales are BAKED into the USDs, so everything spawns at scale 1.0.

Run:
    PYTHONUNBUFFERED=1 /path/to/isaac-sim/python.sh \
        teleop_collect_openarm_packingbench.py --task 1

    --list-tasks   show the twelve instances and their objects
    --task 4       select by 1-based index
    --task pack_1_close_i1   or select by instance id

Quest behavior:
  - The script listens on UDP 0.0.0.0:5006.
  - First valid left/right controller pose calibrates that controller to the
    current OpenArm left/right EE position, avoiding a startup jump.
  - Controller translation moves the matching OpenArm EE.
  - Left/right index triggers control left/right grippers.

Notes:
  - Uses OpenArm v1 22-DOF layout from openarm_bimanual_teleop.py.
  - Uses USD-metadata finite-difference IK; no Isaac Jacobian dependency.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import os
import select
import shutil
import socket
import queue
import subprocess
import sys
import threading
import time

import numpy as np


parser = argparse.ArgumentParser(add_help=True)
parser.add_argument(
    "--task",
    default="1",
    help="Which PackingBench instance to record: a 1-based index (e.g. 1) or an "
         "instance id (e.g. pack_1_close_i2). Use --list-tasks to see them all.",
)
parser.add_argument(
    "--list-tasks",
    action="store_true",
    help="Print the twelve public instances with their objects and exit.",
)
parser.add_argument("--udp-host", default="0.0.0.0")
parser.add_argument("--udp-port", type=int, default=5006)
parser.add_argument("--quest-scale", type=float, default=1.0)
parser.add_argument("--record-video", action="store_true")
parser.add_argument("--video-output-dir",
                    default=os.environ.get("PACKINGBENCH_RECORDINGS", "./teleop_recordings"))
parser.add_argument("--video-resolution", default="1280x720")
parser.add_argument(
    "--display",
    choices=("gui", "streaming"),
    default="gui",
    help="How to view the simulation. 'gui' opens an Isaac Sim window on this "
         "machine (default). 'streaming' runs headless and serves a WebRTC "
         "stream on port 49100, for driving a remote or headless box.",
)
parser.add_argument(
    "--streaming-experience",
    default=None,
    help="Path to the Isaac Sim streaming .kit experience file. Only needed "
         "with --display streaming when it cannot be located automatically.",
)
parser.add_argument("--record-fps", type=float, default=30.0, help="Dataset label/playback FPS: stamps the mp4 (-r) and metadata only. Capture is EVERY physics step regardless of this value; this just sets how the video is timed. 30 => ~real-time playback (matches ~27-30 fps wall teleop, no 2x speedup); 60 => 2x-fast video. Must stay equal to the mp4 encode rate for GR00T image/proprio alignment.")
parser.add_argument("--camera-width", type=int, default=640, help="Recording camera width")
parser.add_argument("--camera-height", type=int, default=360, help="Recording camera height")
# Streaming/teleop viewport resolution. Separate from the dataset cameras so a
# sharper teleop view can spend the spare GPU headroom without changing the
# recorded 640x360 data. Set equal to the camera size to share one render
# product (cheapest). Larger = nicer to teleop but costs render pixels.
parser.add_argument("--viewport-width", type=int, default=960, help="Streaming viewport width (teleop view; does not affect recorded data)")
parser.add_argument("--viewport-height", type=int, default=540, help="Streaming viewport height (teleop view; does not affect recorded data)")

args, _unknown_args = parser.parse_known_args()
sys.argv = [sys.argv[0], *_unknown_args]

SCRIPT_DIR = Path(__file__).resolve().parent
DEBUG_LOG_PATH = SCRIPT_DIR / "debug.log"
_debug_log_file = open(DEBUG_LOG_PATH, "w", buffering=1)


def debug_log(msg):
    line = f"[{time.time():.6f}] {msg}"
    try:
        _debug_log_file.write(line + "\n")
    except Exception:
        pass




# ── generic math ──────────────────────────────────────────────────────────────


def quat_to_rot(w, x, y, z):
    q = np.array([w, x, y, z], dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.eye(3)
    q /= n
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R):
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if i == 1:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def quat_inv(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64) / max(np.dot(q, q), 1e-12)


def quat_apply(q, v):
    return quat_to_rot(*q) @ np.asarray(v, dtype=np.float64)


def quat_to_rotvec(q):
    q = np.asarray(q, dtype=np.float64)
    q /= max(np.linalg.norm(q), 1e-12)
    if q[0] < 0.0:
        q = -q
    angle = 2.0 * np.arctan2(np.linalg.norm(q[1:]), max(q[0], 1e-12))
    if angle > np.pi:
        angle -= 2.0 * np.pi
    s = np.linalg.norm(q[1:])
    if s < 1e-9:
        return np.zeros(3)
    return q[1:] / s * angle


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_axis(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def make_T(p, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(p, dtype=np.float64)
    return T


def inv_T(T):
    R = T[:3, :3]
    p = T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ p
    return out


# ── Quest UDP receiver and transform, adapted from dora-openarm-vr ───────────


class JsonUdpReceiver:
    def __init__(self, host, port, buf_size=4096):
        self._host = host
        self._port = int(port)
        self._buf_size = int(buf_size)
        self._lock = threading.Lock()
        self._latest = None
        # perf_counter stamp of when the newest datagram arrived —
        # (now - latest_arrival) at apply time is the server-side pose
        # staleness, immune to client/server clock skew.
        self.latest_arrival = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def latest(self):
        with self._lock:
            return self._latest

    def close(self):
        self._running = False

    def _loop(self):
        while self._running:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as srv:
                    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    srv.bind((self._host, self._port))
                    srv.settimeout(1.0)
                    debug_log(f"[quest] Listening on UDP {self._host}:{self._port}")
                    while self._running:
                        try:
                            data, _addr = srv.recvfrom(self._buf_size)
                            last = self._parse(data)
                            while select.select([srv], [], [], 0.0)[0]:
                                data, _addr = srv.recvfrom(self._buf_size)
                                parsed = self._parse(data)
                                if parsed is not None:
                                    last = parsed
                            if last is not None:
                                with self._lock:
                                    self._latest = last
                                    self.latest_arrival = time.perf_counter()
                        except TimeoutError:
                            pass
                        except Exception:
                            pass
            except OSError as exc:
                if self._running:
                    debug_log(f"[quest] UDP bind/read failed: {exc}; retrying")
                    time.sleep(1.0)

    @staticmethod
    def _parse(data):
        try:
            line = data.decode("utf-8", errors="replace").strip()
            return json.loads(line) if line else None
        except json.JSONDecodeError:
            return None


_FRAME_ROT = np.array([
    [0.0, 0.0, -1.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)
_FRAME_QUAT = rot_to_quat(_FRAME_ROT)
_FRAME_OFFSET_NECK = np.array([0.1, 0.0, 1.2], dtype=np.float64)
_IDENTITY_REF = {"x": 0.0, "y": 0.0, "z": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}
VALID_INVALID = 2
# Right Quest controller / right OpenArm EE frame correction.
# No extra right-side orientation correction; Dora applies the shared RotZ(+90) fix already.
RIGHT_EE_QUAT_FIX = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def parse_lh_to_rh(c):
    pos = np.array([c["x"], c["y"], -c["z"]], dtype=np.float64)
    quat = np.array([c["qw"], -c["qx"], -c["qy"], c["qz"]], dtype=np.float64)
    quat /= max(np.linalg.norm(quat), 1e-12)
    return pos, quat


def map_trigger_to_gripper(trigger, side):
    # Quest trigger: 0=open/rest, 1=closed/grip.
    # v2 left finger opens at +limit, right finger opens at -limit.
    trigger = float(np.clip(trigger, 0.0, 1.0))
    if side == "right":
        return (-1.57 / 2.0) * trigger
    return (1.57 / 2.0) * (1.0 - trigger)


def quest_poses(msg):
    ref_raw = msg.get("rf") or _IDENTITY_REF
    p_ref, q_ref = parse_lh_to_rh(ref_raw)
    q_ref_inv = quat_inv(q_ref)
    q_fix = rot_to_quat(rot_z(np.radians(90.0)))

    def rectify(raw):
        p, q = parse_lh_to_rh(raw)
        p_rel = quat_apply(q_ref_inv, p - p_ref)
        q_rel = quat_mul(q_ref_inv, q)
        p_out = _FRAME_ROT @ p_rel + _FRAME_OFFSET_NECK
        q_out = quat_mul(quat_mul(_FRAME_QUAT, q_rel), q_fix)
        q_out /= max(np.linalg.norm(q_out), 1e-12)
        return np.array([p_out[0], p_out[1], p_out[2], q_out[0], q_out[1], q_out[2], q_out[3]], dtype=np.float64)

    right = rectify(msg["rc"]) if msg.get("rc") is not None else None
    left = rectify(msg["lc"]) if msg.get("lc") is not None else None
    if right is not None:
        q = quat_mul(right[3:7], RIGHT_EE_QUAT_FIX)
        q /= max(np.linalg.norm(q), 1e-12)
        right[3:7] = q
    return right, left


# ── assets/config ─────────────────────────────────────────────────────────────


# PackingBench v0.2 scene: everything comes from the published asset release so collection
# matches evaluation bit-for-bit.
# Runtime assets (scene, carton, objects, robot USD, IK model) are NOT bundled
# with this repo -- they come from the PackingBench asset release on Hugging
# Face. Fetch them once with scripts/download_assets.py, then either accept the
# default location or point PACKINGBENCH_ASSETS at your own copy.
ASSETS_ROOT = Path(
    os.environ.get("PACKINGBENCH_ASSETS", SCRIPT_DIR / "assets")
).expanduser()
if not ASSETS_ROOT.exists():
    raise SystemExit(
        f"PackingBench assets not found at {ASSETS_ROOT}.\n"
        "Download them first:\n"
        "    python scripts/download_assets.py\n"
        "or set PACKINGBENCH_ASSETS to an existing asset root."
    )
BACKGROUND_USD = str(ASSETS_ROOT / "backgrounds" / "packing_area_simple" / "scene.usd")
ROBOT_USD = str(ASSETS_ROOT / "robots" / "openarm_v2_bimanual" / "openarm_v2.usd")
BOX_USD = str(ASSETS_ROOT / "objects" / "carton" / "carton.usd")

# Benchmark frame: origin at table surface center, surface z=0.994, robot at -y.
BENCH_SURFACE_Z = 0.994
WORKSPACE_SHIFT = np.array([0.0, 0.4, 0.494])  # old 0.5m-table frame -> bench frame

ROBOT_ROOT = "/Root/OpenArm"
ROBOT_POS = (0.0, -0.5, 0.594)
ROBOT_ROT = 90.0
BOX_POS = (0.0, -0.14, BENCH_SURFACE_Z + 0.003)
BOX_ROT = 0.0
BOX_RANDOM_X = 0.04  # ±4 cm
BOX_RANDOM_Y = 0.03  # ±3 cm
BOX_ROOT = "/Root/Carton_10"

# All six PackingBench pickables (baked scales inside the USDs -> scale 1.0).
# name -> published object usd (objects/<name>/<name>.usd)
OBJECT_LIBRARY = {
    "shipping_box_small": str(ASSETS_ROOT / "objects" / "shipping_box_small" / "shipping_box_small.usd"),
    "stapler": str(ASSETS_ROOT / "objects" / "stapler" / "stapler.usd"),
    "spray_can": str(ASSETS_ROOT / "objects" / "spray_can" / "spray_can.usd"),
    "hobby_knife": str(ASSETS_ROOT / "objects" / "hobby_knife" / "hobby_knife.usd"),
    "thinner_can": str(ASSETS_ROOT / "objects" / "thinner_can" / "thinner_can.usd"),
    "pressure_pump": str(ASSETS_ROOT / "objects" / "pressure_pump" / "pressure_pump.usd"),
    "longbox_small": str(ASSETS_ROOT / "objects" / "longbox_small" / "longbox_small.usd"),
}
# Spawn slots around the carton, filled in --objects order: right, left,
# outer-right, outer-left, front-right, front-left (matches the benchmark's
# no-center-object layout).
ITEM_SLOTS = (
    (0.28, -0.14, BENCH_SURFACE_Z + 0.003),
    (-0.28, -0.14, BENCH_SURFACE_Z + 0.003),
    (0.24, -0.22, BENCH_SURFACE_Z + 0.003),
    (-0.42, -0.24, BENCH_SURFACE_Z + 0.003),
    (0.14, -0.30, BENCH_SURFACE_Z + 0.003),
    (-0.14, -0.30, BENCH_SURFACE_Z + 0.003),
)

DATASET_RUN_DIR = Path(
    os.environ.get("PACKINGBENCH_DATASET_DIR", SCRIPT_DIR / "openarm_packingbench_dataset_1")
)

# ── collection plan ──────────────────────────────────────────────────────────
# The script has NO options: at startup it counts already-collected episodes
# in DATASET_RUN_DIR/episodes and spawns the config of the block that episode
# count falls into. Collect a block, shut down, relaunch -> next block.
# Mirrors the PackingBench v0.2 openarm instances (objects AND prompts).
# (label, objects, episodes_in_block, task prompt)
# The twelve public PackingBench instances. Pick one per run with --task;
# how many episodes you record for each is up to you.
INSTANCES = {
    "pack_1_i1": (("shipping_box_small",), "Pack one required item into the carton and leave it stable."),
    "pack_1_i2": (("stapler",), "Pack one required item into the carton and leave it stable."),
    "pack_1_i3": (("spray_can",), "Pack one required item into the carton and leave it stable."),
    "pack_1_close_i1": (("shipping_box_small",), "Pack one required item into the carton, leave it stable, and close it."),
    "pack_1_close_i2": (("stapler",), "Pack one required item into the carton, leave it stable, and close it."),
    "pack_1_close_i3": (("thinner_can",), "Pack one required item into the carton, leave it stable, and close it."),
    "pack_2_close_i1": (("shipping_box_small", "stapler",), "Pack two required items into the carton, leave them stable, and close it."),
    "pack_2_close_i2": (("spray_can", "hobby_knife",), "Pack two required items into the carton, leave them stable, and close it."),
    "pack_2_close_i3": (("thinner_can", "stapler",), "Pack two required items into the carton, leave them stable, and close it."),
    "pack_3_dense_close_i1": (("shipping_box_small", "longbox_small", "hobby_knife",), "Pack three required items into the carton, leave them stable, and close it."),
    "pack_3_dense_close_i2": (("spray_can", "hobby_knife", "shipping_box_small",), "Pack three required items into the carton, leave them stable, and close it."),
    "pack_3_dense_close_i3": (("spray_can", "longbox_small", "shipping_box_small",), "Pack three required items into the carton, leave them stable, and close it."),
}
INSTANCE_IDS = list(INSTANCES)


def _count_existing_episodes():
    episodes_dir = DATASET_RUN_DIR / "episodes"
    if not episodes_dir.exists():
        return 0
    count = 0
    for ep in episodes_dir.glob("episode_*"):
        try:
            int(ep.name.split("_")[-1])
            count += 1
        except ValueError:
            pass
    return count


def _resolve_instance(value):
    """Resolve --task to one of the twelve public instances.

    Accepts either a 1-based index ("--task 1") or an instance id
    ("--task pack_1_close_i2").
    """
    value = str(value).strip()
    if value.isdigit():
        index = int(value)
        if not 1 <= index <= len(INSTANCE_IDS):
            raise SystemExit(
                f"--task {index} is out of range; expected 1..{len(INSTANCE_IDS)}.\n"
                + _instance_menu()
            )
        return INSTANCE_IDS[index - 1]
    if value not in INSTANCES:
        raise SystemExit(f"unknown instance '{value}'.\n" + _instance_menu())
    return value


def _instance_menu():
    lines = ["Available instances:"]
    for i, name in enumerate(INSTANCE_IDS, start=1):
        objects, _ = INSTANCES[name]
        lines.append(f"  {i:2d}  {name:24s} {', '.join(objects)}")
    return "\n".join(lines)


if args.list_tasks:
    print(_instance_menu())
    raise SystemExit(0)

INSTANCE_ID = _resolve_instance(args.task)
_plan_objects, TASK_PROMPT = INSTANCES[INSTANCE_ID]
_episode_count = _count_existing_episodes()

print(f"[task] {INSTANCE_ID}")
print(f"[task] objects: {', '.join(_plan_objects)}")
print(f"[task] prompt: {TASK_PROMPT}")
print(f"[task] episodes already in {DATASET_RUN_DIR.name}: {_episode_count}")
debug_log(
    f"Task: {INSTANCE_ID} objects={_plan_objects} prompt={TASK_PROMPT!r} "
    f"(episodes already recorded: {_episode_count})"
)

ITEM_ASSETS = [
    # (name, usd, base_pos, rot_z, articulation_root, scale) -- scale stays 1.0,
    # the real scale is baked into each asset.
    (name, OBJECT_LIBRARY[name], ITEM_SLOTS[i], 0.0, "root", 1.0)
    for i, name in enumerate(_plan_objects)
]
ITEM_RANDOM_XY_MIN = 0.02
ITEM_RANDOM_XY_MAX = 0.05
# Pick/place carton has no old foldable-box latch joints.
LATCH_THRESHOLD = 0.008
LATCHES = []

LEFT_ARM_INDICES = np.array([0, 2, 4, 6, 8, 10, 12], dtype=np.int32)
RIGHT_ARM_INDICES = np.array([1, 3, 5, 7, 9, 11, 13], dtype=np.int32)
# v2 pinch gripper: command only finger_joint1; finger_joint2 is a USD mimic joint.
LEFT_GRIPPER_INDICES = np.array([14], dtype=np.int32)
RIGHT_GRIPPER_INDICES = np.array([16], dtype=np.int32)

LEFT_LINK = "openarm_left_ee_base_link"
RIGHT_LINK = "openarm_right_ee_base_link"
BASE_LINK = "openarm_body_link0"

HOME_22 = np.zeros(22, dtype=np.float64)
# OpenArm MuJoCo official `home` keyframe from openarm_mujoco v2 cell.xml.
HOME_22[LEFT_ARM_INDICES] = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
HOME_22[RIGHT_ARM_INDICES] = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0])

IK_MAX_DQ = 0.08
IK_MAX_ERR = 0.08
JAC_IK_MAX_DQ = 0.08
JAC_IK_POS_STEP = 0.04
JAC_IK_ROT_STEP = 0.18
JAC_IK_DAMPING = 0.08
JAC_IK_ORIENTATION_GAIN = 0.65
OPENARM_LOGICAL_GRIPPER_LIMIT = 1.57 / 2.0
IK_FD_EPS = 1e-5
IK_MAX_ITER = 30
IK_TOL = 0.002
ARM_LIMIT = np.pi
GRIPPER_LIMIT = 0.10
GRIPPER_ALPHA = 0.35
TARGET_ALPHA = 0.35

VIDEO_OUTPUT_DIR = Path(args.video_output_dir)
VIDEO_FPS = 30
VIDEO_RESOLUTION = tuple(int(v) for v in args.video_resolution.lower().split("x", 1))
# Chest-ish / over-shoulder camera: slightly behind and above the OpenArm body,
# looking forward to the hands/box. It is outside the body mesh but close enough
# that the robot body is mostly out of view.
VIEW_CAMERA_EYE = np.array([0.0, -1.03, 1.15]) + WORKSPACE_SHIFT
VIEW_CAMERA_TARGET = np.array([0.0, -0.55, 0.62]) + WORKSPACE_SHIFT
RECORD_CAMERA_PATH = "/Root/RecordCamera"
RECORD_CAMERA_EYE = np.array([0.0, -0.73, 0.95]) + WORKSPACE_SHIFT
RECORD_CAMERA_TARGET = np.array([0.0, -0.17, 0.62]) + WORKSPACE_SHIFT
# OpenArm USD highest link origin is ~0.698 m; robot is placed at z=0.1,
# so highest point is ~0.798 m. Put front camera 15 cm above that.
FRONT_CAMERA_EYE = np.array([0.0, -0.9, 0.948]) + WORKSPACE_SHIFT
FRONT_CAMERA_TARGET = VIEW_CAMERA_TARGET.copy()
HIGH_CAMERA_EYE = np.array([0.0, 0.34, 1.3]) + WORKSPACE_SHIFT
DATASET_RECORD_WARMUP_FRAMES = 15  # let render products recover after world.reset() before reading cameras


debug_log(f"Debug log path: {DEBUG_LOG_PATH}")
USE_STREAMING_MODE = args.display == "streaming"
ENABLE_QUEST_IK = True  # False = keep robot at current target; buttons still work

mode_name = "streaming" if USE_STREAMING_MODE else "GUI"
debug_log(f"[1/4] Starting Isaac Sim in {mode_name} mode...")
try:
    import isaacsim  # noqa: F401
    from isaacsim import SimulationApp
except ImportError as exc:
    raise SystemExit(
        "Isaac Sim is required but was not found in this Python environment.\n"
        "\n"
        "Run the collector with Isaac Sim's own interpreter:\n"
        "    /path/to/isaac-sim/python.sh teleop_collect_openarm_packingbench.py --task 1\n"
        "\n"
        "or install Isaac Sim into a virtual environment (Python 3.11 for 5.1):\n"
        "    python3.11 -m venv env\n"
        '    env/bin/pip install "isaacsim[all,extscache]==5.1.0" \\\n'
        "        --extra-index-url https://pypi.nvidia.com\n"
        "    env/bin/pip install -r requirements.txt\n"
        f"\n(import failed: {exc})"
    ) from exc


def _find_streaming_experience() -> str:
    """Locate the WebRTC streaming .kit experience.

    Isaac Sim can be a standalone install (/opt/isaac-sim/apps/...) or a pip
    package inside a venv, where the apps live next to the isaacsim package.
    """
    if args.streaming_experience:
        return args.streaming_experience
    name = "isaacsim.exp.full.streaming.kit"
    roots = [Path(isaacsim.__file__).resolve().parent, Path("/opt/isaac-sim")]
    for root in roots:
        for candidate in (root / "apps" / name, root / name):
            if candidate.exists():
                return str(candidate)
        for candidate in root.rglob(name):
            return str(candidate)
    raise SystemExit(
        f"Could not find the streaming experience '{name}'.\n"
        "Pass its path explicitly with --streaming-experience, or use the "
        "default --display gui."
    )


if USE_STREAMING_MODE:
    # Remote-client hardening (needed when the WebRTC client is on a
    # different network; without these a remote client shows a grey
    # frame and the session dies with "nvstPushStreamData timeout"):
    #  - allowResize: 5.x clients request the stream at their own
    #    window size; refusing the resize kills the media session.
    #  - publicEndpointAddress: advertised in SDP candidates so the
    #    client sends UDP media to this host instead of 127.0.0.1.
    #    Set OPENARM_STREAM_PUBLIC_IP to this machine's public IP.
    _stream_extra = [
        "--/app/livestream/allowResize=true",
        "--/app/window/drawMouse=False",
        # Verbose NVST negotiation logging (default "silence" hides
        # every ICE/media failure).
        "--/app/livestream/logLevel=info",
        # Pin media to ONE UDP port instead of roulette across
        # 47998-48020 — a single firewall rule then covers it.
        "--/app/livestream/fixedHostPort=47998",
        # A graceful client quit otherwise exits the whole kit app
        # (nvcf quitOnSessionEnded defaults true); with a long-lived
        # collector we want the sim to survive viewer restarts.
        "--/app/livestream/nvcf/quitOnSessionEnded=false",
        "--/app/livestream/nvcf/sessionResumeTimeoutSeconds=30",
        # Bind the kit HTTP service (which exposes /v1/streaming/* incl.
        # the unauthenticated endsession kill-switch) to localhost only.
        # The STUN provisioner posts to 127.0.0.1; the WebRTC client
        # signals on tcp/49100 and never needs 8011 from outside.
        "--/exts/omni.services.transport.server.http/host=127.0.0.1",
    ]
    _public_ip = os.environ.get("OPENARM_STREAM_PUBLIC_IP", "")
    if _public_ip:
        _stream_extra.append(
            f"--/app/livestream/publicEndpointAddress={_public_ip}"
        )
    # Space-separated extra kit args for streaming experiments, e.g.
    # OPENARM_STREAM_EXTRA_ARGS="--/app/asyncRendering=true"
    _stream_extra += os.environ.get(
        "OPENARM_STREAM_EXTRA_ARGS", "").split()
    # Stream window size == encoder input size == RTX cost per frame.
    # 1280x720 halved the teleop loop (27 -> 14 fps) on the A5000 once
    # a client attached; smaller default buys the loop back. Override
    # with OPENARM_STREAM_WIDTH/HEIGHT.
    _sw = int(os.environ.get("OPENARM_STREAM_WIDTH", "960"))
    _sh = int(os.environ.get("OPENARM_STREAM_HEIGHT", "540"))
    simulation_app = SimulationApp(
        {"headless": True, "width": _sw, "height": _sh,
         "extra_args": _stream_extra},
        experience=_find_streaming_experience(),
    )
else:
    simulation_app = SimulationApp({"headless": False, "width": 1280, "height": 720})

import carb
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.utils.viewports import set_camera_view
from omni.kit.viewport.utility import get_active_viewport

# ── USD/Isaac helpers ─────────────────────────────────────────────────────────


def set_xform(prim, position, rotate_z=None, scale=None):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*position))
    if rotate_z is not None:
        xf.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(float(rotate_z))
    if scale is not None:
        s = float(scale)
        xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(s, s, s))


def randomized_item_pos(base_pos):
    def signed_offset():
        return float(np.random.choice([-1.0, 1.0]) * np.random.uniform(ITEM_RANDOM_XY_MIN, ITEM_RANDOM_XY_MAX))
    return (base_pos[0] + signed_offset(), base_pos[1] + signed_offset(), base_pos[2])


def randomize_pick_items(stage):
    poses = {}
    for item_name, _item_usd, item_pos, item_rot, _root, item_scale in ITEM_ASSETS:
        pos = randomized_item_pos(item_pos)
        prim = stage.GetPrimAtPath(f"/Root/{item_name}")
        if prim.IsValid():
            set_item_pose(prim, pos, item_rot)
            debug_log(f"Randomized pick item {item_name} pos={pos} (baked scale preserved)")
        poses[item_name] = pos
    return poses


def randomized_carton_pos():
    return (
        BOX_POS[0] + float(np.random.uniform(-BOX_RANDOM_X, BOX_RANDOM_X)),
        BOX_POS[1] + float(np.random.uniform(-BOX_RANDOM_Y, BOX_RANDOM_Y)),
        BOX_POS[2],
    )


def randomize_carton_pose(stage, setup_physics=False):
    pos = randomized_carton_pos()
    if setup_physics:
        # One-time ArtVIP carton setup. Do not call this after world.reset();
        # re-authoring carton joints/kinematic state during reset can destabilize PhysX.
        place_artvip_carton_10(stage, BOX_ROOT, pos, BOX_ROT)
    else:
        # Episode reset: only move the already-configured carton root.
        set_xform(stage.GetPrimAtPath(BOX_ROOT), pos, BOX_ROT)
    debug_log(f"Randomized carton pos={pos}, rot={BOX_ROT}, setup_physics={setup_physics}")
    return pos


def place_artvip_carton_10(stage, root_path, position, rotate_z):
    """Minimal ArtVIP carton_10 spawn handling."""
    body_path = f"{root_path}/E_body_1"
    fixed_joint_path = f"{body_path}/FixedJoint"
    body = stage.GetPrimAtPath(body_path)
    fixed_joint = stage.GetPrimAtPath(fixed_joint_path)
    if not body.IsValid():
        raise RuntimeError(f"Carton body prim not found: {body_path}")
    if fixed_joint.IsValid() and fixed_joint.IsA(UsdPhysics.Joint):
        UsdPhysics.Joint(fixed_joint).CreateJointEnabledAttr().Set(False)
    if body.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI(body).CreateKinematicEnabledAttr().Set(True)

    # Start all carton_10 flaps fully open, but keep joints closable.
    for rel_path, open_angle in (
        ("E_leaves_1_2/RevoluteJoint_carton_10_left", 120.0),
        ("E_leaves_3_3/RevoluteJoint_carton_10_up", -120.0),
        ("E_leaves_2_4/RevoluteJoint__carton_10_down", 120.0),
        ("E_leaves_4_5/RevoluteJoint_carton_10_right", -120.0),
    ):
        joint_prim = stage.GetPrimAtPath(f"{root_path}/{rel_path}")
        if joint_prim.IsValid():
            joint = UsdPhysics.RevoluteJoint(joint_prim)
            joint_prim.GetAttribute("drive:angular:physics:targetPosition").Set(float(open_angle))

            # Also author the flap body's initial transform open. Drive target alone
            # does not move the referenced ArtVIP flap before simulation starts.
            body1_targets = joint.GetBody1Rel().GetTargets()
            if len(body1_targets) == 1:
                flap_prim = stage.GetPrimAtPath(body1_targets[0])
                if flap_prim.IsValid():
                    xformable = UsdGeom.Xformable(flap_prim)
                    ops = xformable.GetOrderedXformOps()
                    if len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform:
                        base_transform = ops[0].Get()
                        translation = base_transform.ExtractTranslation()
                        scale = Gf.Vec3d(
                            float(base_transform[0][0]),
                            float(base_transform[1][1]),
                            float(base_transform[2][2]),
                        )
                        xformable.ClearXformOpOrder()
                        xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(translation)
                        axis_name = str(joint.GetAxisAttr().Get())
                        if axis_name == "X":
                            xformable.AddRotateXOp(UsdGeom.XformOp.PrecisionDouble).Set(float(open_angle))
                        elif axis_name == "Y":
                            xformable.AddRotateYOp(UsdGeom.XformOp.PrecisionDouble).Set(float(open_angle))
                        elif axis_name == "Z":
                            xformable.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(float(open_angle))
                        xformable.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(scale)
    set_xform(stage.GetPrimAtPath(root_path), position, rotate_z)
    debug_log(f"  Placed ArtVIP carton_10 root={root_path}, body={body_path}, flaps open")


def set_item_pose(prim, position, rotate_z=None):
    """Pose a PackingBench item WITHOUT clearing its xformOpOrder.

    The HF asset wrappers pre-author [translate, rotateZ, scale] with the
    asset's real-world scale baked into the scale op; set_xform's
    ClearXformOpOrder would silently drop that scale. Reuse the authored ops
    (matches the evaluation-time spawn pose handling)."""
    from pxr import UsdGeom as _UsdGeom, Gf as _Gf
    xf = _UsdGeom.Xformable(prim)
    translate_op = rotate_op = None
    for op in xf.GetOrderedXformOps():
        if op.GetOpType() == _UsdGeom.XformOp.TypeTranslate and translate_op is None:
            translate_op = op
        if op.GetOpType() == _UsdGeom.XformOp.TypeRotateZ and rotate_op is None:
            rotate_op = op
    if translate_op is None:
        translate_op = xf.AddTranslateOp(_UsdGeom.XformOp.PrecisionDouble)
    translate_op.Set(_Gf.Vec3d(*[float(v) for v in position]))
    if rotate_z is not None:
        if rotate_op is None:
            rotate_op = xf.AddRotateZOp(_UsdGeom.XformOp.PrecisionDouble)
        rotate_op.Set(float(rotate_z))


def rigid_lock_artvip_tool(stage, root_path, position, rotate_z, scale=1.0):
    """Make articulated ArtVIP tool behave as one dynamic rigid body at root."""
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise RuntimeError(f"Tool root not found: {root_path}")
    for prim in Usd.PrimRange(root):
        if prim == root:
            continue
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
            prim.RemoveAPI(PhysxSchema.PhysxRigidBodyAPI)
    if not root.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.RigidBodyAPI(root).CreateKinematicEnabledAttr().Set(False)
    set_item_pose(root, position, rotate_z)
    debug_log(f"  Rigid-locked item root={root_path}, pos={position} (baked scale preserved)")


def set_camera_xform(camera_prim, eye, target):
    xf = UsdGeom.Xformable(camera_prim)
    xf.ClearXformOpOrder()
    matrix = Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(*[float(v) for v in eye]),
        Gf.Vec3d(*[float(v) for v in target]),
        Gf.Vec3d(0.0, 0.0, 1.0),
    ).GetInverse()
    xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(matrix)


def add_streaming_lights(stage):
    """Add explicit lights so the streaming/headless viewport is not black."""
    dome = UsdLux.DomeLight.Define(stage, "/Root/StreamingDomeLight")
    dome.CreateIntensityAttr(120.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))

    key = UsdLux.DistantLight.Define(stage, "/Root/StreamingKeyLight")
    key.CreateIntensityAttr(900.0)
    key.CreateAngleAttr(0.35)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
    xf = UsdGeom.Xformable(key.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddRotateXYZOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(-55.0, 0.0, 30.0))

    debug_log("  Added explicit streaming lights")


def world_transform(stage, prim_path):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found: {prim_path}")
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def transform_point(matrix, point):
    return np.array(matrix.Transform(Gf.Vec3d(*[float(v) for v in point])), dtype=np.float64)


def matrix_to_T(matrix):
    rows = [[float(matrix[i][j]) for j in range(4)] for i in range(4)]
    # Gf.Matrix4d is row-vector style; transpose for the column-vector math used here.
    return np.array(rows, dtype=np.float64).T


# Resolving a prim by name walks the WHOLE stage (stage.Traverse()). On the
# warehouse scene that is thousands of prims, and the per-frame recorder used
# to do it twice every captured frame (~16 ms) to find EE links whose paths
# never change. Cache name -> path so the traversal happens once per name.
_PRIM_PATH_CACHE = {}


def prim_path_by_name(stage, prim_name):
    cached = _PRIM_PATH_CACHE.get(prim_name)
    if cached is not None and stage.GetPrimAtPath(cached).IsValid():
        return cached
    for prim in stage.Traverse():
        if prim.GetName() == prim_name:
            path = str(prim.GetPath())
            _PRIM_PATH_CACHE[prim_name] = path
            return path
    return None


def prim_world_T(stage, prim_name):
    path = prim_path_by_name(stage, prim_name)
    if path is None:
        raise RuntimeError(f"Prim named {prim_name} not found")
    return matrix_to_T(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))


def gf_quat_to_rot(q):
    if q is None:
        return np.eye(3)
    return quat_to_rot(q.GetReal(), *q.GetImaginary())


def vec3(v):
    if v is None:
        return np.zeros(3)
    return np.array([v[0], v[1], v[2]], dtype=np.float64)


def lock_latch_joints(stage, latch):
    for joint_path, target in latch["lock_joints"]:
        prim = stage.GetPrimAtPath(joint_path)
        if not prim.IsValid():
            raise RuntimeError(f"Latch lock joint not found: {joint_path}")
        prim.GetAttribute("drive:angular:physics:targetPosition").Set(float(target))
        prim.GetAttribute("drive:angular:physics:stiffness").Set(800.0)
        prim.GetAttribute("drive:angular:physics:damping").Set(120.0)
        prim.GetAttribute("drive:angular:physics:maxForce").Set(1000.0)
    debug_log(f"  Latched {latch['name']}: locked existing flap joints")


def check_box_latches():
    for latch in LATCHES:
        if latch["latched"]:
            continue
        try:
            p0 = transform_point(world_transform(stage, latch["body0"]), latch["local0"])
            p1 = transform_point(world_transform(stage, latch["body1"]), latch["local1"])
            if np.linalg.norm(p0 - p1) <= LATCH_THRESHOLD:
                lock_latch_joints(stage, latch)
                latch["latched"] = True
        except Exception as exc:
            debug_log(f"  WARNING: latch check failed for {latch['name']}: {exc}")


# ── OpenArm v1 finite-difference FK/IK ───────────────────────────────────────


AXIS = {
    "X": np.array([1.0, 0.0, 0.0]),
    "Y": np.array([0.0, 1.0, 0.0]),
    "Z": np.array([0.0, 0.0, 1.0]),
}

chains = [None, None]
joint_lower = np.full((2, 7), -ARM_LIMIT, dtype=np.float64)
joint_upper = np.full((2, 7), ARM_LIMIT, dtype=np.float64)
gripper_lower = np.full((2, 2), -GRIPPER_LIMIT, dtype=np.float64)
gripper_upper = np.full((2, 2), GRIPPER_LIMIT, dtype=np.float64)
base_T = np.eye(4)


def extract_openarm_fk_from_usd(stage):
    prim_by_name = {prim.GetName(): prim for prim in stage.Traverse()}
    for arm, side in enumerate(("left", "right")):
        chain = []
        for i in range(1, 8):
            joint_name = f"openarm_{side}_joint{i}"
            prim = prim_by_name.get(joint_name)
            if prim is None or not prim.IsValid():
                raise RuntimeError(f"USD joint not found: {joint_name}")
            p0 = vec3(prim.GetAttribute("physics:localPos0").Get())
            p1 = vec3(prim.GetAttribute("physics:localPos1").Get())
            R0 = gf_quat_to_rot(prim.GetAttribute("physics:localRot0").Get())
            R1 = gf_quat_to_rot(prim.GetAttribute("physics:localRot1").Get())
            axis_name = prim.GetAttribute("physics:axis").Get() or "X"
            axis = AXIS.get(str(axis_name), AXIS["X"])
            lower = prim.GetAttribute("physics:lowerLimit").Get()
            upper = prim.GetAttribute("physics:upperLimit").Get()
            if lower is not None:
                joint_lower[arm, i - 1] = float(lower)
            if upper is not None:
                joint_upper[arm, i - 1] = float(upper)
            chain.append((make_T(p0, R0), make_T(p1, R1), axis))

        for gi, joint_name in enumerate((f"openarm_{side}_finger_joint1", f"openarm_{side}_finger_joint2")):
            prim = prim_by_name.get(joint_name)
            if prim is None or not prim.IsValid():
                continue
            lower = prim.GetAttribute("physics:lowerLimit").Get()
            upper = prim.GetAttribute("physics:upperLimit").Get()
            if lower is not None:
                gripper_lower[arm, gi] = float(lower)
            if upper is not None:
                gripper_upper[arm, gi] = float(upper)
        chains[arm] = chain
    debug_log("  OpenArm USD FK chains ready")
    debug_log(f"  Left arm USD limits:  {joint_lower[0]} -> {joint_upper[0]}")
    debug_log(f"  Right arm USD limits: {joint_lower[1]} -> {joint_upper[1]}")
    debug_log(f"  Left gripper USD limits:  {gripper_lower[0]} -> {gripper_upper[0]}")
    debug_log(f"  Right gripper USD limits: {gripper_lower[1]} -> {gripper_upper[1]}")


def update_base_pose():
    global base_T
    try:
        base_T = prim_world_T(stage, BASE_LINK)
    except Exception:
        base_T = make_T(ROBOT_POS, rot_z(np.radians(ROBOT_ROT)))


def forward_kinematics(arm, q):
    T = base_T.copy()
    for i, (T0, T1, axis) in enumerate(chains[arm]):
        T = T @ T0 @ make_T(np.zeros(3), rot_axis(axis, q[i])) @ inv_T(T1)
    return T[:3, 3]


def live_or_fk_pos(arm, q):
    link = LEFT_LINK if arm == 0 else RIGHT_LINK
    try:
        T = prim_world_T(stage, link)
        if np.linalg.norm(T[:3, 3]) > 1e-9:
            return T[:3, 3]
    except Exception:
        pass
    return forward_kinematics(arm, q)


def solve_ik(arm, target, q0):
    q = q0.copy().astype(np.float64)
    best_q = q.copy()
    best_err = float("inf")
    n_ik = 4
    lower = joint_lower[arm]
    upper = joint_upper[arm]
    for _ in range(IK_MAX_ITER):
        ee = forward_kinematics(arm, q)
        ev = target - ee
        err = np.linalg.norm(ev)
        if err < best_err:
            best_err = err
            best_q = q.copy()
        if err < IK_TOL:
            return q
        J = np.zeros((3, n_ik), dtype=np.float64)
        for j in range(n_ik):
            qp = q.copy(); qm = q.copy()
            qp[j] += IK_FD_EPS; qm[j] -= IK_FD_EPS
            J[:, j] = (forward_kinematics(arm, qp) - forward_kinematics(arm, qm)) / (2.0 * IK_FD_EPS)
        damping = max(1e-4, 0.02 * err)
        dq = np.linalg.solve(J.T @ J + damping * np.eye(n_ik), J.T @ ev)
        dq_norm = np.linalg.norm(dq)
        if dq_norm > IK_MAX_DQ:
            dq *= IK_MAX_DQ / dq_norm
        q[:n_ik] += dq
        q[:n_ik] = np.clip(q[:n_ik], lower[:n_ik], upper[:n_ik])
    return best_q


def arm_indices(arm):
    return LEFT_ARM_INDICES if arm == 0 else RIGHT_ARM_INDICES


def gripper_indices(arm):
    return LEFT_GRIPPER_INDICES if arm == 0 else RIGHT_GRIPPER_INDICES


def logical_gripper_to_isaac(arm, logical_value):
    """Convert logical gripper amount to Isaac v2 driven finger_joint1 only."""
    amount = np.clip(abs(float(logical_value)) / OPENARM_LOGICAL_GRIPPER_LIMIT, 0.0, 1.0)
    value = gripper_lower[arm, 0] + amount * (gripper_upper[arm, 0] - gripper_lower[arm, 0])
    return np.array([value], dtype=np.float64)


def trigger_to_isaac_gripper(arm, trigger):
    # Quest trigger: 0=open/rest, 1=closed/grip.
    amount = np.clip(float(trigger), 0.0, 1.0)
    value = gripper_lower[arm, 0] + amount * (gripper_upper[arm, 0] - gripper_lower[arm, 0])
    return np.array([value], dtype=np.float64)


def get_body_pose_by_name(stage, body_name):
    T = prim_world_T(stage, body_name)
    return T[:3, 3], rot_to_quat(T[:3, :3])


def get_body_pose_or_nan(stage, body_name):
    try:
        return get_body_pose_by_name(stage, body_name)
    except Exception as exc:
        debug_log(f"WARNING: could not read body pose {body_name}: {exc}")
        return np.full(3, np.nan, dtype=np.float64), np.full(4, np.nan, dtype=np.float64)


ROBOT_BASE_R = rot_z(np.radians(ROBOT_ROT))
ROBOT_BASE_Q = rot_to_quat(ROBOT_BASE_R)
ROBOT_BASE_Q_INV = quat_inv(ROBOT_BASE_Q)
QUEST_POS_GAIN = 1.0


def quest_relative_to_world_target(arm, pose, body_name):
    if quest_ref[arm] is None or ee_ref[arm] is None:
        cur_pos, cur_quat = get_body_pose_by_name(stage, body_name)
        quest_ref[arm] = pose.copy()
        ee_ref[arm] = (cur_pos.copy(), cur_quat.copy())
        debug_log(f"  Set {'left' if arm == 0 else 'right'} Quest/EE reference: quest={pose.tolist()} ee_pos={cur_pos.tolist()} ee_quat={cur_quat.tolist()}")

    ref_pose = quest_ref[arm]
    ref_ee_pos, ref_ee_quat = ee_ref[arm]
    dp_local = np.asarray(pose[:3] - ref_pose[:3], dtype=np.float64)
    dp_world = ROBOT_BASE_R @ dp_local

    q_now = np.asarray(pose[3:7], dtype=np.float64)
    q_ref = np.asarray(ref_pose[3:7], dtype=np.float64)
    q_delta_local = quat_mul(q_now, quat_inv(q_ref))
    q_delta_world = quat_mul(quat_mul(ROBOT_BASE_Q, q_delta_local), ROBOT_BASE_Q_INV)
    des_quat = quat_mul(q_delta_world, ref_ee_quat)
    des_quat /= max(np.linalg.norm(des_quat), 1e-12)
    des_pos = ref_ee_pos + QUEST_POS_GAIN * dp_world
    return np.array([des_pos[0], des_pos[1], des_pos[2], des_quat[0], des_quat[1], des_quat[2], des_quat[3]], dtype=np.float64)


def solve_isaac_jacobian_ik_step(robot, stage, body_name, jacobian_row, joint_indices, desired_pose, target22, dof_limits):
    current = np.asarray(robot.get_joint_positions(), dtype=np.float64)
    cur_pos, cur_quat = get_body_pose_by_name(stage, body_name)
    des_pos = np.asarray(desired_pose[:3], dtype=np.float64)
    des_quat = np.asarray(desired_pose[3:7], dtype=np.float64)
    des_quat /= max(np.linalg.norm(des_quat), 1e-12)

    pos_err = des_pos - cur_pos
    pos_norm = np.linalg.norm(pos_err)
    if pos_norm > JAC_IK_POS_STEP:
        pos_err *= JAC_IK_POS_STEP / pos_norm

    q_err = quat_mul(des_quat, quat_inv(cur_quat))
    rot_err = quat_to_rotvec(q_err)
    rot_norm = np.linalg.norm(rot_err)
    if rot_norm > JAC_IK_ROT_STEP:
        rot_err *= JAC_IK_ROT_STEP / rot_norm

    jac = np.asarray(robot._articulation_view.get_jacobians(), dtype=np.float64)[0]
    J = jac[jacobian_row, :, :][:, joint_indices]
    err = np.concatenate([pos_err, JAC_IK_ORIENTATION_GAIN * rot_err])
    A = J @ J.T + (JAC_IK_DAMPING ** 2) * np.eye(6)
    dq = J.T @ np.linalg.solve(A, err)
    dq_norm = np.linalg.norm(dq)
    if dq_norm > JAC_IK_MAX_DQ:
        dq *= JAC_IK_MAX_DQ / dq_norm

    q = current[joint_indices] + dq
    limits = dof_limits[joint_indices]
    q = np.clip(q, limits[:, 0], limits[:, 1])
    target22[joint_indices] = q
    return pos_err, rot_err, dq


def apply_targets(robot, target22):
    robot.apply_action(ArticulationAction(joint_positions=target22.astype(np.float32)))


# ── scene setup ───────────────────────────────────────────────────────────────


debug_log("[2/4] Setting up scene...")
usd_context = omni.usd.get_context()
usd_context.new_stage()
simulation_app.update(); simulation_app.update()
stage = usd_context.get_stage()
# Self-contained PackingBench background (bench at origin, surface 0.994,
# lights baked in -- no extra streaming lights needed).
stage.DefinePrim("/Root", "Xform")
background = stage.DefinePrim("/Root/Background", "Xform")
background.GetReferences().AddReference(BACKGROUND_USD)
simulation_app.update()
debug_log(f"  Referenced PackingBench background: {BACKGROUND_USD}")

robot_prim = stage.DefinePrim(ROBOT_ROOT, "Xform")
robot_prim.GetReferences().AddReference(ROBOT_USD)
set_xform(robot_prim, ROBOT_POS, ROBOT_ROT)

box = stage.DefinePrim(BOX_ROOT, "Xform")
box.GetReferences().AddReference(BOX_USD)
# Let the reference load, then apply the small ArtVIP carton-specific spawn fix.
simulation_app.update()
randomize_carton_pose(stage, setup_physics=True)

def place_pick_items_usd():
    for item_name, _item_usd, item_pos, item_rot, _root, item_scale in ITEM_ASSETS:
        prim = stage.GetPrimAtPath(f"/Root/{item_name}")
        if prim.IsValid():
            set_item_pose(prim, item_pos, item_rot)


def init_and_place_pick_item_articulations():
    item_articulations = []
    for item_name, _item_usd, item_pos, item_rot, root_name, _item_scale in ITEM_ASSETS:
        art_path = f"/Root/{item_name}/{root_name}"
        try:
            art = SingleArticulation(prim_path=art_path, name=f"art_{item_name}")
            art.initialize()
            q = rot_to_quat(rot_z(np.radians(item_rot)))
            p = np.asarray(item_pos, dtype=np.float64)
            art.set_default_state(position=p, orientation=q)
            art.set_world_pose(position=p, orientation=q)
            item_articulations.append(art)
            debug_log(f"  Placed item articulation {item_name}: root={art_path}, pos={p.tolist()}, quat={q.tolist()}")
        except Exception as exc:
            debug_log(f"  WARNING: could not place item articulation {item_name} at {art_path}: {exc}")
    return item_articulations


for item_name, item_usd, item_pos, item_rot, _root, item_scale in ITEM_ASSETS:
    item_prim = stage.DefinePrim(f"/Root/{item_name}", "Xform")
    item_prim.GetReferences().AddReference(item_usd)
    simulation_app.update()
    initial_item_pos = randomized_item_pos(item_pos)
    item_root_path = f"/Root/{item_name}"
    rigid_lock_artvip_tool(stage, item_root_path, initial_item_pos, item_rot, item_scale)
    debug_log(f"  Added rigid-locked pick/place item {item_name}: {item_usd} at {initial_item_pos}, scale={item_scale}")

settings = carb.settings.get_settings()
settings.set("/physics/updateToUsd", True)
settings.set("/physics/updateVelocitiesToUsd", True)

world = World(stage_units_in_meters=1.0)
simulation_app.update()
world.reset()
simulation_app.update()
randomize_pick_items(stage)
world.step(render=True)
simulation_app.update()

robot = SingleArticulation(prim_path=ROBOT_ROOT, name="openarm_bimanual")
robot.initialize()
world.step(render=True)

debug_log(f"  OpenArm articulation path: {ROBOT_ROOT}")
debug_log(f"  OpenArm num DOF: {robot.num_dof}")
dof_names = list(getattr(robot, 'dof_names', []))
debug_log(f"  OpenArm DOF names: {dof_names}")
for idx, name in enumerate(dof_names):
    debug_log(f"  DOF[{idx:02d}] = {name}")
body_names = list(robot._articulation_view.body_names)
debug_log(f"  OpenArm body names: {body_names}")
for idx, name in enumerate(body_names):
    debug_log(f"  BODY[{idx:02d}] = {name}")
debug_log(f"  LEFT_ARM_INDICES={LEFT_ARM_INDICES.tolist()}")
debug_log(f"  RIGHT_ARM_INDICES={RIGHT_ARM_INDICES.tolist()}")
debug_log(f"  LEFT_GRIPPER_INDICES={LEFT_GRIPPER_INDICES.tolist()}")
debug_log(f"  RIGHT_GRIPPER_INDICES={RIGHT_GRIPPER_INDICES.tolist()}")
if robot.num_dof < 18:
    raise RuntimeError(f"Expected OpenArm v2-ish articulation with >=18 DOF, got {robot.num_dof}")

extract_openarm_fk_from_usd(stage)

LEFT_IK_BODY = "openarm_left_ee_base_link"
RIGHT_IK_BODY = "openarm_right_ee_base_link"
dof_limits = np.asarray(robot._articulation_view.get_dof_limits(), dtype=np.float64)[0]
# Gripper USD joint limits are authored in degrees (e.g. +/-45), while Isaac
# articulation DOF targets/states are radians (e.g. +/-0.785). Use the live
# articulation DOF limits for commanded/recorded gripper targets so
# target_joint_pos units match joint_pos and GR00T action labels.
gripper_lower[0, 0] = dof_limits[LEFT_GRIPPER_INDICES[0], 0]
gripper_upper[0, 0] = dof_limits[LEFT_GRIPPER_INDICES[0], 1]
gripper_lower[1, 0] = dof_limits[RIGHT_GRIPPER_INDICES[0], 0]
gripper_upper[1, 0] = dof_limits[RIGHT_GRIPPER_INDICES[0], 1]
debug_log(f"  Active gripper DOF limits used for targets: left={gripper_lower[0,0]}->{gripper_upper[0,0]}, right={gripper_lower[1,0]}->{gripper_upper[1,0]}")
try:
    left_body_index = robot._articulation_view.get_body_index(LEFT_IK_BODY)
    right_body_index = robot._articulation_view.get_body_index(RIGHT_IK_BODY)
    jac_shape = robot._articulation_view.get_jacobian_shape()
    # PhysX fixed-base Jacobian commonly excludes the root link row.
    jac_body_offset = 1 if jac_shape[0] == len(body_names) - 1 else 0
    left_jacobian_row = left_body_index - jac_body_offset
    right_jacobian_row = right_body_index - jac_body_offset
    debug_log(f"  Jacobian shape: {jac_shape}, body_offset={jac_body_offset}")
    debug_log(f"  Left IK body={LEFT_IK_BODY}, body_index={left_body_index}, jacobian_row={left_jacobian_row}")
    debug_log(f"  Right IK body={RIGHT_IK_BODY}, body_index={right_body_index}, jacobian_row={right_jacobian_row}")
except Exception as exc:
    left_jacobian_row = right_jacobian_row = None
    debug_log(f"  WARNING: could not initialize optional Jacobian body lookup: {exc}")
debug_log(f"  DOF limits={dof_limits.tolist()}")

try:
    controller = robot.get_articulation_controller()
    kps, kds = controller.get_gains()
    kps = np.asarray(kps, dtype=np.float32).copy() if len(kps) else np.full(robot.num_dof, 200.0, dtype=np.float32)
    kds = np.asarray(kds, dtype=np.float32).copy() if len(kds) else np.full(robot.num_dof, 30.0, dtype=np.float32)
    kps[np.concatenate([LEFT_GRIPPER_INDICES, RIGHT_GRIPPER_INDICES])] = 100.0
    kds[np.concatenate([LEFT_GRIPPER_INDICES, RIGHT_GRIPPER_INDICES])] = 20.0
    controller.set_gains(kps=kps, kds=kds)
except Exception as exc:
    debug_log(f"  WARNING: could not configure articulation gains: {exc}")

record_camera = UsdGeom.Camera.Define(stage, RECORD_CAMERA_PATH)
record_camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
record_camera.CreateFocalLengthAttr(18.0)
set_camera_xform(record_camera.GetPrim(), RECORD_CAMERA_EYE, RECORD_CAMERA_TARGET)

# In streaming/headless mode, drive the streamed viewport from an explicit USD
# camera. Using /OmniverseKit_Persp can produce a black stream because that GUI
# perspective camera is not reliably created in the streaming experience.
main_viewport = get_active_viewport()
if main_viewport is None:
    debug_log("  WARNING: no active viewport found for streaming camera")
# NOTE: the streamed viewport is bound to the FRONT dataset camera inside
# setup_dataset_cameras() -- one shared render product serves both the
# stream (what you teleop from) and the recorded front view. This halves
# the per-frame render load vs a separate 1280x720 viewport camera.

record_render_product = None
record_rgb_annotator = None
if args.record_video:
    record_render_product = rep.create.render_product(RECORD_CAMERA_PATH, VIDEO_RESOLUTION)
    record_rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    record_rgb_annotator.attach([record_render_product])
    debug_log(f"  Recording source locked to render product camera: {RECORD_CAMERA_PATH}")

record_path = None
record_writer = None
record_process = None
record_frame_count = 0
record_frame_size = None


def start_video_recording():
    global record_path, record_frame_count, record_frame_size
    if record_path is not None:
        return
    VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    record_path = VIDEO_OUTPUT_DIR / f"openarm_quest_teleop_{timestamp}.mp4"
    record_frame_size = None
    record_frame_count = 0
    debug_log(f"  Recording started: {record_path}")


def start_ffmpeg_writer(width, height):
    global record_process, record_writer, record_frame_size
    cmd = [
        "ffmpeg", "-y", "-loglevel", "warning", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(VIDEO_FPS), "-i", "-", "-an", "-c:v",
        "h264_nvenc", "-preset", "p4", "-pix_fmt", "yuv420p", str(record_path),
    ]
    record_process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    record_writer = record_process.stdin
    record_frame_size = (width, height)


def stop_video_recording():
    global record_writer, record_process, record_path, record_frame_count, record_frame_size
    if record_path is None:
        return
    if record_writer is not None:
        record_writer.close(); record_writer = None
    if record_process is not None:
        record_process.wait(timeout=10); record_process = None
    duration = record_frame_count / VIDEO_FPS
    debug_log(f"  Recording saved: {record_path} ({record_frame_count} frames, {duration:.1f}s)")
    record_path = None; record_frame_count = 0; record_frame_size = None


def capture_video_frame():
    global record_frame_count, record_writer
    if record_path is None or record_rgb_annotator is None:
        return
    try:
        rgb_data = record_rgb_annotator.get_data()
        if rgb_data is None:
            return
        frame = np.asarray(rgb_data, dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] < 3:
            return
        frame = frame[:, :, :3]
        height, width = frame.shape[:2]
        if record_writer is None:
            start_ffmpeg_writer(width, height)
        record_writer.write(frame.tobytes())
        record_frame_count += 1
    except Exception as exc:
        debug_log(f"  WARNING: could not record frame: {exc}")


def annotator_rgb(ann, width, height):
    try:
        data = ann.get_data()
        if isinstance(data, dict):
            data = data.get("data")
        if data is None:
            return np.zeros((height, width, 4), dtype=np.uint8)
        arr = np.asarray(data, dtype=np.uint8)
        # Return the FULL contiguous RGBA buffer (Isaac's rgb annotator is
        # H x W x 4). Slicing to [:, :, :3] made a non-contiguous view whose
        # tobytes() had to strided-gather 3 of every 4 bytes (~13 ms/frame on
        # the loop). ffmpeg is told -pix_fmt rgba and drops alpha itself, so
        # the loop just does a fast contiguous copy.
        if arr.ndim == 3 and arr.shape[2] == 4:
            return np.ascontiguousarray(arr)
        # Fallback: something that isn't RGBA -> pad/keep as-is contiguous.
        return np.ascontiguousarray(arr[:, :, :4] if arr.ndim == 3 else arr)
    except Exception:
        return np.zeros((height, width, 4), dtype=np.uint8)



def setup_dataset_cameras(stage):
    resolution = (int(args.camera_width), int(args.camera_height))
    cameras = {}
    # Render products we own (front is None: it shares the viewport's product,
    # which must keep rendering every frame for teleop). The recorder toggles
    # these on/off so the extra cameras only render when a capture is due.
    render_products = {}

    stage.DefinePrim("/Root/DatasetCameras", "Xform")
    fixed_specs = {
        "front": (tuple(FRONT_CAMERA_EYE.tolist()), tuple(FRONT_CAMERA_TARGET.tolist())),
        "high_opposite": (tuple(HIGH_CAMERA_EYE.tolist()), tuple(FRONT_CAMERA_TARGET.tolist())),
    }
    for name, (position, look_at) in fixed_specs.items():
        cam_path = f"/Root/DatasetCameras/{name}"
        cam = UsdGeom.Camera.Define(stage, cam_path)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
        cam.CreateHorizontalApertureAttr(33.61)  # ~70 deg horizontal FOV with 24 mm focal length
        cam.CreateFocalLengthAttr(24.0)
        set_camera_view(eye=np.asarray(position), target=np.asarray(look_at), camera_prim_path=cam_path)
        if name == "front" and main_viewport is not None:
            viewport_res = (int(args.viewport_width), int(args.viewport_height))
            main_viewport.camera_path = Sdf.Path(cam_path)
            if viewport_res == resolution:
                # Same size -> share ONE render product (cheapest): the viewport
                # IS the front dataset render.
                try:
                    main_viewport.resolution = resolution
                except Exception as exc:
                    debug_log(f"WARNING: could not set viewport resolution: {exc}")
                ann = rep.AnnotatorRegistry.get_annotator("rgb")
                ann.attach([main_viewport.render_product_path])
                cameras[name] = ann
                render_products[name] = None
                debug_log(f"Dataset camera {name}: {cam_path} SHARED with viewport at {resolution}")
                continue
            # Separate resolutions: the viewport renders the front viewpoint at
            # the (larger) teleop resolution for the human, while the front
            # DATASET camera gets its own 640x360 render product below. The
            # front viewpoint is thus rendered twice -- the extra cost is the
            # viewport's pixels, spent on the spare GPU headroom.
            try:
                main_viewport.resolution = viewport_res
            except Exception as exc:
                debug_log(f"WARNING: could not set viewport resolution: {exc}")
            debug_log(f"Streaming viewport -> {cam_path} at {viewport_res} (separate from {resolution} dataset render)")
        rp = rep.create.render_product(cam_path, resolution)
        ann = rep.AnnotatorRegistry.get_annotator("rgb")
        ann.attach([rp])
        cameras[name] = ann
        render_products[name] = rp
        debug_log(f"Dataset camera {name}: {cam_path} eye={position} target={look_at}")

    for name, link_name in (("wrist_left", LEFT_LINK), ("wrist_right", RIGHT_LINK)):
        parent_path = prim_path_by_name(stage, link_name)
        if parent_path is None:
            debug_log(f"WARNING: dataset wrist camera parent not found: {link_name}")
            continue
        cam_path = f"{parent_path}/Camera_{name}"
        cam = UsdGeom.Camera.Define(stage, cam_path)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
        focal_length = 24.0
        aperture = 2.0 * focal_length * np.tan(np.radians(45.0))
        cam.CreateHorizontalApertureAttr(float(aperture))
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.ClearXformOpOrder()
        if name == "wrist_left":
            xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.02, 0.018, -0.105))
            xf.AddRotateYXZOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(-40.0, -20.0, -90.0))
        else:
            xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.02, -0.018, -0.105))
            xf.AddRotateYXZOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(-40.0, 20.0, -90.0))
        rp = rep.create.render_product(cam_path, resolution)
        ann = rep.AnnotatorRegistry.get_annotator("rgb")
        ann.attach([rp])
        cameras[name] = ann
        render_products[name] = rp
        debug_log(f"Dataset camera {name}: {cam_path}")

    return cameras, render_products


def _save_episode_thread(ep_dir, frames, meta, video_processes=None, temp_video_dir=None,
                         writer_threads=None):
    try:
        # First drain the per-camera writer threads (they flush every queued
        # frame to ffmpeg and close its stdin), THEN wait for ffmpeg to
        # finalize. Done off the teleop loop so episode-end never hitches it.
        for name, th in (writer_threads or {}).items():
            try:
                th.join(timeout=60)
            except Exception as exc:
                debug_log(f"WARNING: writer thread join failed for {name}: {exc}")
        for name, proc in (video_processes or {}).items():
            try:
                debug_log(f"Waiting for video finalize: camera={name}, pid={proc.pid}")
                rc = proc.wait(timeout=30)
                debug_log(f"Video finalize complete: camera={name}, returncode={rc}")
            except Exception as exc:
                debug_log(f"WARNING: video finalize failed for {name}: {exc}")
        ep_dir = Path(ep_dir)
        ep_dir.mkdir(parents=True, exist_ok=True)
        if temp_video_dir is not None:
            temp_video_dir = Path(temp_video_dir)
            if temp_video_dir.exists():
                final_video_dir = ep_dir / "videos"
                if final_video_dir.exists():
                    shutil.rmtree(final_video_dir)
                shutil.move(str(temp_video_dir), str(final_video_dir))
        for key, values in frames.items():
            np.save(ep_dir / f"{key}.npy", np.asarray(values))
        with open(ep_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)
        debug_log(f"Saved dataset episode: {ep_dir} frames={meta['num_frames']}")
    except Exception as exc:
        debug_log(f"WARNING: failed saving episode {ep_dir}: {exc}")


class RawDatasetRecorder:
    def __init__(self, run_dir, camera_annotators, camera_render_products=None):
        self.run_dir = Path(run_dir)
        self.episodes_dir = self.run_dir / "episodes"
        self.camera_annotators = camera_annotators
        self.camera_names = list(camera_annotators.keys())
        self._capture_due = False
        # PROF accumulators (clean per-stage timing, summarized every 30 frames)
        self._prof_state = 0.0
        self._prof_read = 0.0
        self._prof_tobytes = 0.0
        self._prof_put = 0.0
        self._prof_n = 0
        self.recording = False
        existing = sorted(self.episodes_dir.glob("episode_*")) if self.episodes_dir.exists() else []
        existing_indices = []
        for ep in existing:
            try:
                existing_indices.append(int(ep.name.split("_")[-1]))
            except Exception:
                pass
        self.episode_index = (max(existing_indices) + 1) if existing_indices else 0
        self.frames = None
        self._next_capture_time = 0.0
        self.save_threads = []
        self.current_ep_dir = None
        self.temp_ep_dir = None
        self.video_dir = None
        self.video_processes = {}
        self.video_writers = {}
        self.video_frame_sizes = {}
        # Background encoding: each camera has a bounded queue and a worker
        # thread that writes raw frames to its ffmpeg pipe. The teleop loop
        # only copies bytes and enqueues (sub-ms) -- the blocking pipe write
        # (~14 ms) moves off the critical path. The queue is bounded so it
        # applies backpressure (never drops a frame -> video stays index-
        # aligned with the state arrays) if the encoder ever falls behind.
        self.frame_queues = {}
        self.writer_threads = {}
        self.record_warmup_remaining = 0
        self.recorded_frame_count = 0
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.run_dir / "run_meta.json"
        if meta_path.exists():
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
            except Exception:
                meta = {}
        else:
            meta = {"created_at": datetime.now().isoformat()}
        meta.update({
            "updated_at": datetime.now().isoformat(),
            "script": Path(__file__).name,
            "fps": args.record_fps,
            "camera_width": args.camera_width,
            "camera_height": args.camera_height,
            "cameras": self.camera_names,
            "task": TASK_PROMPT,
            "format": "raw_numpy_states_with_mp4_images_for_offline_lerobot_conversion",
            "image_storage": "mp4_per_camera_per_episode",
        })
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        debug_log(f"Dataset run dir: {self.run_dir}; next episode={self.episode_index:06d}")

    def _new_buffers(self):
        return {
            "timestamp": [],
            "frame_counter": [],
            "joint_pos": [],
            "target_joint_pos": [],
            "left_ee_pos": [],
            "left_ee_quat_wxyz": [],
            "right_ee_pos": [],
            "right_ee_quat_wxyz": [],
            "left_trigger": [],
            "right_trigger": [],
            "left_active": [],
            "right_active": [],
        }

    def start_new_episode(self):
        self.close_video_writers(wait=True)
        self.current_ep_dir = self.episodes_dir / f"episode_{self.episode_index:06d}"
        self.temp_ep_dir = self.run_dir / f"_tmp_recording_episode_{self.episode_index:06d}"
        if self.temp_ep_dir.exists():
            shutil.rmtree(self.temp_ep_dir)
        self.video_dir = self.temp_ep_dir / "videos"
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.frames = self._new_buffers()
        self.recording = True
        self._next_capture_time = 0.0
        self.record_warmup_remaining = DATASET_RECORD_WARMUP_FRAMES
        self.recorded_frame_count = 0
        debug_log(f"Recording started: episode_{self.episode_index:06d}; ep_dir={self.current_ep_dir}; temp_dir={self.temp_ep_dir}; cameras={self.camera_names}; warmup_frames={self.record_warmup_remaining}")

    def _ensure_video_writer(self, name, width, height):
        # Returns the camera's frame QUEUE (the capture site enqueues to it);
        # the worker thread owns the ffmpeg stdin.
        if name in self.frame_queues:
            return self.frame_queues[name]
        if self.video_dir is None:
            raise RuntimeError("video_dir not initialized")
        path = self.video_dir / f"{name}.mp4"
        # h264_nvenc: GPU encoder frees the CPU cores that libx264 was taking
        # from the sim/teleop loop (cq 26 ~ visually equivalent to libx264
        # crf 23).
        cmd = [
            "ffmpeg", "-y", "-loglevel", "warning",
            "-f", "rawvideo", "-pix_fmt", "rgba",
            "-s", f"{width}x{height}", "-r", str(args.record_fps), "-i", "-",
            "-an", "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr",
            "-cq", "26", "-b:v", "0",
            "-pix_fmt", "yuv420p", str(path),
        ]
        debug_log(f"Starting ffmpeg writer for camera={name}: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        debug_log(f"Started ffmpeg writer for camera={name}: pid={proc.pid}, path={path}")
        self.video_processes[name] = proc
        self.video_writers[name] = proc.stdin
        self.video_frame_sizes[name] = (width, height)
        # Bounded queue (~8 s of buffer at 30 fps) + worker thread feeding the
        # ffmpeg pipe off the teleop loop.
        q = queue.Queue(maxsize=240)
        self.frame_queues[name] = q
        th = threading.Thread(
            target=self._writer_loop, args=(name, q, proc.stdin), daemon=True
        )
        th.start()
        self.writer_threads[name] = th
        debug_log(f"Video writer started: {path} size={width}x{height}")
        return q

    def _writer_loop(self, name, q, stdin):
        """Worker: drain queued raw frames into ffmpeg via os.write() on the raw
        pipe fd. os.write releases the GIL for each syscall with minimal Python
        overhead (vs BufferedWriter). A None sentinel means 'finish' -> close
        the fd so ffmpeg gets EOF and finalizes the mp4.

        Also accumulates the true ffmpeg write time (how long the worker is
        blocked pushing bytes into the pipe) so we can tell GIL starvation from
        ffmpeg-CPU saturation: reported every 30 frames."""
        fd = stdin.fileno()
        prof_write = 0.0
        prof_n = 0
        _pt = time.perf_counter
        while True:
            item = q.get()
            if item is None:
                break
            try:
                _w0 = _pt()
                mv = memoryview(item)
                while mv:
                    written = os.write(fd, mv)
                    mv = mv[written:]
                prof_write += _pt() - _w0
                prof_n += 1
                if prof_n >= 30:
                    debug_log(
                        f"PROF worker[{name}] ffmpeg write avg over {prof_n}: "
                        f"{prof_write / prof_n * 1000:.1f}ms  qdepth={q.qsize()}"
                    )
                    prof_write = 0.0
                    prof_n = 0
            except Exception as exc:
                debug_log(f"WARNING: pipe write failed for {name}: {exc}")
                break
        try:
            stdin.close()
        except Exception:
            pass

    def detach_video_writers_for_save(self):
        # Signal each worker to flush its queue and close ffmpeg's stdin. The
        # threads (and procs) are handed to the save thread, which joins them
        # off the teleop loop -- no stdin.close() here (the worker owns it).
        for _name, q in list(self.frame_queues.items()):
            try:
                q.put(None)
            except Exception:
                pass
        procs = dict(self.video_processes)
        threads = dict(self.writer_threads)
        self.video_writers.clear()
        self.video_processes.clear()
        self.video_frame_sizes.clear()
        self.frame_queues.clear()
        self.writer_threads.clear()
        return procs, threads

    def close_video_writers(self, wait=True):
        # Stop the workers (drain-and-close via sentinel), then join and reap.
        for name, q in list(self.frame_queues.items()):
            try:
                q.put(None)
            except Exception:
                pass
        for name, th in list(self.writer_threads.items()):
            try:
                th.join(timeout=20 if wait else 3)
            except Exception as exc:
                debug_log(f"WARNING: writer thread join failed for {name}: {exc}")
        self.frame_queues.clear()
        self.writer_threads.clear()
        self.video_writers.clear()
        for name, proc in list(self.video_processes.items()):
            try:
                if wait:
                    proc.wait(timeout=20)
                else:
                    proc.kill()
            except Exception as exc:
                debug_log(f"WARNING: video writer close failed for {name}: {exc}")
        self.video_processes.clear()
        self.video_frame_sizes.clear()

    def save_current_async(self):
        if not self.recording or self.frames is None or len(self.frames["timestamp"]) == 0:
            self.close_video_writers(wait=True)
            self.recording = False
            return
        video_processes, writer_threads = self.detach_video_writers_for_save()
        ep_idx = self.episode_index
        ep_dir = self.current_ep_dir or (self.episodes_dir / f"episode_{ep_idx:06d}")
        frames = self.frames
        meta = {
            "episode_index": ep_idx,
            "num_frames": len(frames["timestamp"]),
            "fps": args.record_fps,
            "task": TASK_PROMPT,
            "camera_names": self.camera_names,
            "image_storage": "mp4",
            "videos": {name: f"videos/{name}.mp4" for name in self.camera_names},
            "saved_at": datetime.now().isoformat(),
        }
        temp_video_dir = self.video_dir
        thread = threading.Thread(target=_save_episode_thread, args=(ep_dir, frames, meta, video_processes, temp_video_dir, writer_threads), daemon=True)
        thread.start()
        self.save_threads.append(thread)
        self.episode_index += 1
        self.recording = False
        self.frames = None
        self.current_ep_dir = None
        self.temp_ep_dir = None
        self.video_dir = None

    def discard_current(self):
        n = 0 if self.frames is None else len(self.frames["timestamp"])
        self.close_video_writers(wait=False)
        temp_dir = self.temp_ep_dir
        if temp_dir is not None and temp_dir.exists():
            try:
                shutil.rmtree(temp_dir)
            except Exception as exc:
                debug_log(f"WARNING: failed removing discarded temp episode {temp_dir}: {exc}")
        debug_log(f"Discarded episode_{self.episode_index:06d} frames={n}")
        self.recording = False
        self.frames = None
        self.current_ep_dir = None
        self.temp_ep_dir = None
        self.video_dir = None

    def pre_step(self):
        """Call BEFORE world.step(): decides whether this frame is a capture
        frame, so maybe_record_frame() only pays the 4x get_data() GPU
        readback + video-write cost on due frames. NOTE: do NOT toggle the
        render products' hydra updates here -- re-enabling resets the
        renderer's temporal accumulation (visible blur/jitter on all extra
        cameras) and the resync costs more than the skipped renders save."""
        if not self.recording:
            self._capture_due = False
            return False
        if self.record_warmup_remaining > 0:
            self._capture_due = True
            return True
        # Capture EVERY physics step while recording. On this machine the loop
        # never exceeds ~40 fps (< 60), so the old fixed-rate scheduler already
        # captured every step in practice; making it unconditional removes any
        # chance of skipping a frame in a fast window and guarantees frame
        # count == physics-step count deterministically (so every episode --
        # past and future -- has the identical capture density). The mp4 and
        # metadata are stamped at args.record_fps (the label/playback rate),
        # decoupled from the capture density above.
        self._capture_due = True
        return True

    def maybe_record_frame(self, frame_counter, msg, active):
        if not self.recording:
            return
        if self.record_warmup_remaining > 0:
            if self.record_warmup_remaining == DATASET_RECORD_WARMUP_FRAMES:
                debug_log(f"Recorder warmup started at sim frame={frame_counter}")
            self.record_warmup_remaining -= 1
            if self.record_warmup_remaining == 0:
                debug_log(f"Recorder warmup complete at sim frame={frame_counter}")
            return
        if not self._capture_due:
            return
        self._capture_due = False
        now = time.time()
        debug_this_frame = self.recorded_frame_count < 5 or self.recorded_frame_count % 30 == 0
        # PROF: clean per-stage timing (no debug_log noise inside the measured
        # regions). Accumulated and summarized every 30 recorded frames.
        _pt = time.perf_counter
        _t_state0 = _pt()
        left_pos, left_quat = get_body_pose_or_nan(stage, LEFT_LINK)
        right_pos, right_quat = get_body_pose_or_nan(stage, RIGHT_LINK)
        self.frames["timestamp"].append(now)
        self.frames["frame_counter"].append(frame_counter)
        self.frames["joint_pos"].append(np.asarray(robot.get_joint_positions(), dtype=np.float32).copy())
        self.frames["target_joint_pos"].append(np.asarray(target[:robot.num_dof], dtype=np.float32).copy())
        self.frames["left_ee_pos"].append(left_pos.astype(np.float32))
        self.frames["left_ee_quat_wxyz"].append(left_quat.astype(np.float32))
        self.frames["right_ee_pos"].append(right_pos.astype(np.float32))
        self.frames["right_ee_quat_wxyz"].append(right_quat.astype(np.float32))
        self.frames["left_trigger"].append(np.float32(msg.get("lt", np.nan) if msg else np.nan))
        self.frames["right_trigger"].append(np.float32(msg.get("rt", np.nan) if msg else np.nan))
        self.frames["left_active"].append(bool(active[0]))
        self.frames["right_active"].append(bool(active[1]))
        _t_state = _pt() - _t_state0

        # Images are streamed directly to MP4. They are not kept in RAM and are
        # not saved as giant *_images.npy files. Frame i in every video matches
        # row i in the .npy state/action arrays above.
        _t_read = 0.0
        _t_tobytes = 0.0
        _t_put = 0.0
        for name, ann in self.camera_annotators.items():
            try:
                _r0 = _pt()
                frame = annotator_rgb(ann, args.camera_width, args.camera_height)
                _t_read += _pt() - _r0
                height, width = frame.shape[:2]
                q = self._ensure_video_writer(name, width, height)
                # tobytes() copies the transient GPU buffer into an immutable
                # bytes the worker owns; put() enqueues it. Timed separately so
                # we can tell CPU-copy cost (tobytes) from GIL/backpressure
                # (put). Worker does the blocking ffmpeg write off the loop.
                _b0 = _pt()
                payload = frame.tobytes()
                _t_tobytes += _pt() - _b0
                _p0 = _pt()
                q.put(payload)
                _t_put += _pt() - _p0
            except Exception as exc:
                debug_log(f"WARNING: could not write video frame for {name}: {exc}")
        _t_write = _t_tobytes + _t_put
        self.recorded_frame_count += 1

        # PROF: accumulate and report a clean stage breakdown every 30 frames.
        self._prof_state += _t_state
        self._prof_read += _t_read
        self._prof_tobytes += _t_tobytes
        self._prof_put += _t_put
        self._prof_n += 1
        if self._prof_n >= 30:
            n = self._prof_n
            debug_log(
                f"PROF capture stages (avg of {n} frames): "
                f"state={self._prof_state / n * 1000:.1f}ms  "
                f"readback={self._prof_read / n * 1000:.1f}ms  "
                f"tobytes={self._prof_tobytes / n * 1000:.1f}ms  "
                f"put={self._prof_put / n * 1000:.1f}ms  "
                f"total={(self._prof_state + self._prof_read + self._prof_tobytes + self._prof_put) / n * 1000:.1f}ms"
            )
            self._prof_state = self._prof_read = self._prof_tobytes = self._prof_put = 0.0
            self._prof_n = 0


# ── teleop state ──────────────────────────────────────────────────────────────


debug_log("[2.5/4] Setting up dataset cameras...")
dataset_cameras, dataset_render_products = setup_dataset_cameras(stage)

# OPENARM_IDLE_CAMERA_GATING=1: stop rendering the extra dataset camera
# products while NOT recording (the front camera shares the teleop
# viewport and always renders). Rendering — not just readback — is what
# the extra products cost per tick. The temporal-accumulation resync on
# re-enable (the reason this was previously rejected) lands inside the
# recorder's discarded warmup frames, so recorded data is unaffected.
# Annotators stay attached throughout (detach/attach cycles leaked
# memory in older Isaac versions); only hydra updates toggle.
_CAM_GATING = os.environ.get("OPENARM_IDLE_CAMERA_GATING", "0") == "1"
_gated_products = [
    rp for rp in dataset_render_products.values() if rp is not None
]


def _set_dataset_cameras_enabled(enabled: bool) -> None:
    for _rp in _gated_products:
        try:
            _rp.hydra_texture.set_updates_enabled(enabled)
        except Exception as _exc:  # noqa: BLE001
            debug_log(f"WARNING: camera gating failed: {_exc}")


if _CAM_GATING and _gated_products:
    _set_dataset_cameras_enabled(False)
    debug_log(
        f"IDLE CAMERA GATING active: {len(_gated_products)} dataset "
        f"render products disabled until recording starts"
    )
for _ in range(10):
    world.step(render=True)
    simulation_app.update()
recorder = RawDatasetRecorder(DATASET_RUN_DIR, dataset_cameras, dataset_render_products)


debug_log("[3/4] Resetting OpenArm and starting Quest receiver...")
receiver = JsonUdpReceiver(args.udp_host, args.udp_port)

debug_log("  Using the openarm_control MuJoCo IK solver")
try:
    from argparse import Namespace
    from openarm_control import Kinematics, IKParams, setup_from_args
    import mujoco

    # The MuJoCo model ships with the openarm_mujoco package (installed from
    # upstream, see requirements.txt), so let the package locate it.
    import openarm_mujoco.v2 as openarm_mujoco_v2

    ik_xml = Path(os.environ.get("OPENARM_MJCF") or openarm_mujoco_v2.openarm_cell_xml())
    ik_setup = setup_from_args(Namespace(
        xml=str(ik_xml),
        keyframe="home",
        mode="bimanual",
        frame_right="right_ee_control_point",
        frame_type_right="site",
        frame_left="left_ee_control_point",
        frame_type_left="site",
        # openarm_control grew origin_frame args after this script was
        # written; setup_from_args reads them unconditionally, so pass
        # upstream's own defaults (config._DEFAULT_ORIGIN_FRAME*).
        origin_frame="arm_origin",
        origin_frame_type="site",
    ))
    openarm_ik = Kinematics(
        ik_setup,
        # Measured 26 ms/tick at max_iters=10 — the largest single cost
        # in the teleop loop. Warm-started solves usually converge in
        # 2-3 iterations; OPENARM_IK_MAX_ITERS tunes the cap.
        IKParams(max_iters=int(os.environ.get("OPENARM_IK_MAX_ITERS", "10")),
                 dt=0.1, damping=0.1, posture_cost=0.01, lm_damping=0.01),
    )
    debug_log("  OpenArm official IK ready")
    debug_log(f"  IK XML: {ik_xml}")
    debug_log(f"  IK sides: {ik_setup.sides}")
    debug_log(f"  IK frame_ids: {ik_setup.frame_ids}")
    debug_log(f"  IK frame_types: {ik_setup.frame_types}")
    for side in ("left", "right"):
        for i in range(1, 8):
            jname = f"openarm_{side}_joint{i}"
            jid = mujoco.mj_name2id(ik_setup.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                debug_log(
                    f"  IK MuJoCo {jname}: jid={jid}, qposadr={ik_setup.model.jnt_qposadr[jid]}, "
                    f"range={ik_setup.model.jnt_range[jid].tolist()}"
                )
except Exception as exc:
    raise RuntimeError(
        "Could not initialise the openarm_control IK. Install the dependencies with:\n"
        "    /path/to/isaac-sim/python.sh -m pip install -r requirements.txt"
    ) from exc

target = np.zeros(max(robot.num_dof, 22), dtype=np.float64)
target[:min(robot.num_dof, 22)] = HOME_22[:min(robot.num_dof, 22)]
zero = np.zeros(robot.num_dof, dtype=np.float32)
for _ in range(60):
    robot.set_joint_positions(target[:robot.num_dof].astype(np.float32))
    robot.set_joint_velocities(zero)
    apply_targets(robot, target[:robot.num_dof])
    world.step(render=True)
    simulation_app.update()

update_base_pose()
arm_targets = np.zeros((2, 7), dtype=np.float64)
ee_targets = np.zeros((2, 3), dtype=np.float64)
gripper_targets = np.zeros((2, 1), dtype=np.float64)
for arm in (0, 1):
    arm_targets[arm] = target[arm_indices(arm)]
    ee_targets[arm] = live_or_fk_pos(arm, arm_targets[arm])
    gripper_targets[arm] = target[gripper_indices(arm)]
debug_log(f"  Initial EE targets: left={ee_targets[0]}, right={ee_targets[1]}")

quest_ref = [None, None]
ee_ref = [None, None]
last_msg_time = 0.0
frame_counter = 0
ik_success_counter = 0
last_debug_time = 0.0
prev_a_button = False
prev_b_button = False
last_active = [False, False]


def reset_scene_state():
    global quest_ref, ee_ref, target
    debug_log("Quest button pressed: soft-resetting OpenArm pick/place scene")
    quest_ref = [None, None]
    ee_ref = [None, None]
    try:
        world.reset()
        simulation_app.update(); simulation_app.update()
        robot.initialize()
        # Randomize carton pose on reset, but only move the already-configured root.
        # Do not re-run ArtVIP physics/joint setup after world.reset().
        randomize_carton_pose(stage)
        randomize_pick_items(stage)
        for _ in range(3):
            world.step(render=True)
            simulation_app.update()
    except Exception as exc:
        debug_log(f"WARNING: world reset/reinitialize failed: {exc}")

    target[:] = 0.0
    target[:min(robot.num_dof, 22)] = HOME_22[:min(robot.num_dof, 22)]
    zero = np.zeros(robot.num_dof, dtype=np.float32)
    for _ in range(60):
        robot.set_joint_positions(target[:robot.num_dof].astype(np.float32))
        robot.set_joint_velocities(zero)
        apply_targets(robot, target[:robot.num_dof])
        world.step(render=True)
        simulation_app.update()
    update_base_pose()
    debug_log("Soft reset complete")


debug_log("[4/4] Quest teleoperation active! Close the Isaac window or Ctrl-C to quit.")
if args.record_video:
    start_video_recording()

class _AsyncIkWorker:
    """Runs openarm_control IK in a background thread so the sim loop
    never blocks on the ~26 ms solve (measured at max_iters=10).

    Latest-value slots on both sides — no queues: the newest controller
    target overwrites the pending input, and the sim loop consumes the
    newest completed joint solution. The worker owns the ik object
    exclusively after construction (set_target/solve are not
    thread-safe), so the main loop must only call submit()/latest().
    """

    def __init__(self, ik) -> None:
        self._ik = ik
        self._lock = threading.Lock()
        self._input = None
        self._result = None
        self.result_stamp = 0.0
        self.solves = 0
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="ik-worker")
        self._thread.start()

    def submit(self, pose_right, pose_left, grip_right, grip_left):
        with self._lock:
            self._input = (pose_right, pose_left, grip_right, grip_left)

    def latest(self):
        with self._lock:
            return None if self._result is None else self._result.copy()

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            with self._lock:
                inp, self._input = self._input, None
            if inp is None:
                time.sleep(0.002)
                continue
            pose_right, pose_left, grip_right, grip_left = inp
            try:
                if pose_right is not None:
                    self._ik.set_target("right", pose_right)
                if pose_left is not None:
                    self._ik.set_target("left", pose_left)
                if grip_right is not None:
                    self._ik.set_gripper("right", grip_right)
                if grip_left is not None:
                    self._ik.set_gripper("left", grip_left)
                result = self._ik.solve()
            except Exception as exc:  # noqa: BLE001
                debug_log(f"WARNING: async IK solve failed: {exc}")
                continue
            if result is not None:
                arr = np.asarray(result, dtype=np.float64)
                with self._lock:
                    self._result = arr
                    self.result_stamp = time.perf_counter()
                    self.solves += 1


# OPENARM_PHASE_TIMING=1: decompose the tick into phases and log rolling
# means every 300 frames. The decomposed path replaces
# world.step(render=True) with world.step(render=False) +
# simulation_app.update() — one physics step + ONE render pass, same as
# the combined call (the historical double-render bug was an EXTRA
# update on top of render=True).
_PHASE_TIMING = os.environ.get("OPENARM_PHASE_TIMING", "0") == "1"
_phase_acc: dict = {}
_last_recording_state = False

# OPENARM_IK_ASYNC=1: solve IK in a background thread (see
# _AsyncIkWorker). After construction the worker owns openarm_ik;
# the sim loop only calls submit()/latest().
_ik_worker = None
if os.environ.get("OPENARM_IK_ASYNC", "0") == "1":
    _ik_worker = _AsyncIkWorker(openarm_ik)
    debug_log("ASYNC IK worker active — sim loop no longer blocks on solve")

# OPENARM_LATENCY_CLOCK=1: burn a live millisecond counter into the app
# window (composited into the WebRTC capture). Film the stream next to
# a local clock to measure true glass-to-glass latency.
_clock_label = None
if os.environ.get("OPENARM_LATENCY_CLOCK", "0") == "1":
    try:
        import omni.ui as _ui
        _clock_win = _ui.Window(
            "latency_clock", width=300, height=80,
            position_x=8, position_y=8,
        )
        with _clock_win.frame:
            _clock_label = _ui.Label(
                "", style={"font_size": 48, "color": 0xFF00FF00})
        debug_log("LATENCY CLOCK overlay active")
    except Exception as _exc:  # noqa: BLE001
        debug_log(f"WARNING: latency clock unavailable: {_exc}")

# OPENARM_MJPEG_BYPASS=1: serve the streamed viewport as MJPEG on
# tcp/8790 — no jitter buffer, no frames in flight, newest frame only.
# The decisive A/B against Isaac's WebRTC path: same content, same
# network, minimal buffering. Costs a per-tick GPU->host readback +
# JPEG encode in the sim loop (measured as phase "mjpeg").
_mjpeg_state = None
if os.environ.get("OPENARM_MJPEG_BYPASS", "0") == "1":
    import io as _io
    from http.server import (
        BaseHTTPRequestHandler as _BHRH,
        ThreadingHTTPServer as _THS,
    )
    from PIL import Image as _PILImage

    _mjpeg_state = {"jpeg": None, "version": 0, "lock": threading.Lock(),
                    "ann": None}
    try:
        _bypass_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        _bypass_ann.attach([main_viewport.render_product_path])
        _mjpeg_state["ann"] = _bypass_ann
    except Exception as _exc:  # noqa: BLE001
        debug_log(f"WARNING: MJPEG bypass annotator failed: {_exc}")
        _mjpeg_state = None

    def _mjpeg_capture_tick():
        ann = _mjpeg_state["ann"]
        data = ann.get_data()
        if data is None or getattr(data, "size", 0) == 0:
            return
        buf = _io.BytesIO()
        _PILImage.fromarray(data[..., :3]).save(buf, "JPEG", quality=70)
        with _mjpeg_state["lock"]:
            _mjpeg_state["jpeg"] = buf.getvalue()
            _mjpeg_state["version"] += 1

    class _MjpegHandler(_BHRH):
        def log_message(self, *_a):  # noqa: A003
            return

        def do_GET(self):  # noqa: N802
            if self.path not in ("/", "/stream"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_v = -1
            try:
                while True:
                    with _mjpeg_state["lock"]:
                        v = _mjpeg_state["version"]
                        jpeg = (_mjpeg_state["jpeg"]
                                if v != last_v else None)
                    if jpeg is None:
                        time.sleep(0.005)
                        continue
                    last_v = v
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(
                        f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return

    if _mjpeg_state is not None:
        _mjpeg_srv = _THS(("0.0.0.0", 8790), _MjpegHandler)
        _mjpeg_srv.daemon_threads = True
        threading.Thread(
            target=_mjpeg_srv.serve_forever, daemon=True,
            name="mjpeg-bypass").start()
        debug_log("MJPEG BYPASS serving on tcp/8790 (/stream)")


def _phase(name: str, t0: float) -> float:
    t1 = time.perf_counter()
    _phase_acc[name] = _phase_acc.get(name, 0.0) + (t1 - t0)
    return t1


# OPENARM_LOOP_CAP_HZ: hold the sim loop at a fixed rate (python-side
# sleep; the kit runLoops rate limiter does not engage for a manually
# driven update loop). Purpose: keep the served frame rate strictly
# below the viewer's drain rate so its jitter/display buffer cannot
# accumulate stale frames.
_LOOP_CAP_HZ = float(os.environ.get("OPENARM_LOOP_CAP_HZ", "0") or 0)
_loop_budget = (1.0 / _LOOP_CAP_HZ) if _LOOP_CAP_HZ > 0 else 0.0
_loop_next = time.perf_counter()

try:
    _fps_window_start = time.time()
    _fps_window_frame = 0
    while simulation_app.is_running():
        if _loop_budget > 0.0:
            _now_cap = time.perf_counter()
            if _now_cap < _loop_next:
                time.sleep(_loop_next - _now_cap)
            _loop_next = max(_loop_next + _loop_budget,
                             time.perf_counter() - _loop_budget)
        frame_counter += 1
        # Periodic loop-rate report: the wall fps here is the number that sets
        # the human->sim speed ratio (60 / wall_fps).
        if frame_counter - _fps_window_frame >= 300:
            _now = time.time()
            _fps = (frame_counter - _fps_window_frame) / max(_now - _fps_window_start, 1e-6)
            debug_log(f"LOOP FPS: {_fps:.1f} (frames {_fps_window_frame}..{frame_counter})")
            if _PHASE_TIMING and _phase_acc:
                _n = 300.0
                debug_log("PHASE ms/frame: " + "  ".join(
                    f"{k}={v * 1000.0 / _n:.1f}"
                    for k, v in sorted(_phase_acc.items(),
                                       key=lambda kv: -kv[1])))
                _phase_acc.clear()
            _fps_window_start = _now
            _fps_window_frame = frame_counter
        if _CAM_GATING and recorder.recording != _last_recording_state:
            _last_recording_state = recorder.recording
            _set_dataset_cameras_enabled(_last_recording_state)
            debug_log(
                f"CAMERA GATING: dataset renders "
                f"{'ENABLED' if _last_recording_state else 'DISABLED'} "
                f"(recording={_last_recording_state})"
            )
        if _clock_label is not None:
            _clock_label.text = (
                f"{(time.perf_counter() * 1000.0) % 100000.0:07.1f}")
        _t = time.perf_counter() if _PHASE_TIMING else 0.0
        msg = receiver.latest()
        if msg is not None and _PHASE_TIMING:
            _phase_acc["pose_age_ms"] = _phase_acc.get(
                "pose_age_ms", 0.0) + (
                time.perf_counter() - receiver.latest_arrival)
        if msg is not None:
            last_msg_time = time.time()
            try:
                a_button = bool(msg.get("a", False))
                b_button = bool(msg.get("b", False))
                if a_button and not prev_a_button:
                    recorder.save_current_async()
                    reset_scene_state()
                    recorder.start_new_episode()
                if b_button and not prev_b_button:
                    recorder.discard_current()
                    reset_scene_state()
                    recorder.start_new_episode()
                prev_a_button = a_button
                prev_b_button = b_button

                v_left = int(msg.get("vl", msg.get("v", 0)))
                v_right = int(msg.get("vr", msg.get("v", 0)))
                pose_right, pose_left = quest_poses(msg)

                # Previous working path: Dora/OpenArm full-pose target -> openarm_control IK.
                # Only validity 0 is active; 1=STALE and 2=INVALID are ignored.
                right_active = pose_right is not None and v_right == 0
                left_active = pose_left is not None and v_left == 0
                last_active = [left_active, right_active]

                # Match Dora: do not continuously sync IK from simulator state.
                # The IK backend maintains its own MuJoCo/OpenArm state.
                # (async mode: the worker owns openarm_ik — targets go
                # through _ik_worker.submit() below instead)
                if _ik_worker is None:
                    if right_active:
                        openarm_ik.set_target("right", pose_right.astype(np.float32))
                    if left_active:
                        openarm_ik.set_target("left", pose_left.astype(np.float32))

                if _ik_worker is None:
                    if "rt" in msg:
                        openarm_ik.set_gripper("right", map_trigger_to_gripper(msg["rt"], "right"))
                    if "lt" in msg:
                        openarm_ik.set_gripper("left", map_trigger_to_gripper(msg["lt"], "left"))

                if _ik_worker is not None:
                    # Async path: hand the newest targets to the worker
                    # and consume its newest completed solution — the
                    # sim loop never waits on the ~26 ms solve.
                    if ENABLE_QUEST_IK and (right_active or left_active):
                        _ik_worker.submit(
                            pose_right.astype(np.float32) if right_active else None,
                            pose_left.astype(np.float32) if left_active else None,
                            map_trigger_to_gripper(msg["rt"], "right") if "rt" in msg else None,
                            map_trigger_to_gripper(msg["lt"], "left") if "lt" in msg else None,
                        )
                    result = _ik_worker.latest()
                    if result is not None and _PHASE_TIMING:
                        _phase_acc["ik_result_age_ms"] = _phase_acc.get(
                            "ik_result_age_ms", 0.0) + (
                            time.perf_counter() - _ik_worker.result_stamp)
                    if result is not None:
                        ik_success_counter += 1
                        result = np.asarray(result, dtype=np.float64)
                        right = result[:8]
                        left = result[8:16]
                        if right_active:
                            target[RIGHT_ARM_INDICES] = right[:7]
                        if left_active:
                            target[LEFT_ARM_INDICES] = left[:7]
                        target[RIGHT_GRIPPER_INDICES] = logical_gripper_to_isaac(1, right[7])
                        target[LEFT_GRIPPER_INDICES] = logical_gripper_to_isaac(0, left[7])
                elif ENABLE_QUEST_IK and openarm_ik.ready() and (right_active or left_active):
                    result = openarm_ik.solve()
                    if result is not None:
                        ik_success_counter += 1
                        result = np.asarray(result, dtype=np.float64)
                        right = result[:8]
                        left = result[8:16]
                        if right_active:
                            target[RIGHT_ARM_INDICES] = right[:7]
                        if left_active:
                            target[LEFT_ARM_INDICES] = left[:7]
                        target[RIGHT_GRIPPER_INDICES] = logical_gripper_to_isaac(1, right[7])
                        target[LEFT_GRIPPER_INDICES] = logical_gripper_to_isaac(0, left[7])

                        now_dbg = time.time()
                        if ik_success_counter <= 10 or now_dbg - last_debug_time > 1.0:
                            last_debug_time = now_dbg
                            current = np.asarray(robot.get_joint_positions(), dtype=np.float64)
                            debug_log("--- OPENARM_CONTROL IK DEBUG SAMPLE ---")
                            debug_log(f"frame={frame_counter} ik_success={ik_success_counter}")
                            debug_log(f"valid L/R={v_left}/{v_right} active L/R={left_active}/{right_active} triggers lt/rt={msg.get('lt')}/{msg.get('rt')}")
                            debug_log(f"pose_left={None if pose_left is None else pose_left.tolist()}")
                            debug_log(f"pose_right={None if pose_right is None else pose_right.tolist()}")
                            debug_log(f"IK result right[8]={right.tolist()}")
                            debug_log(f"IK result left[8]={left.tolist()}")
                            debug_log(f"APPLY right arm idx {RIGHT_ARM_INDICES.tolist()} vals={target[RIGHT_ARM_INDICES].tolist()}")
                            debug_log(f"APPLY left arm idx {LEFT_ARM_INDICES.tolist()} vals={target[LEFT_ARM_INDICES].tolist()}")
                            debug_log(f"APPLY right grip idx {RIGHT_GRIPPER_INDICES.tolist()} vals={target[RIGHT_GRIPPER_INDICES].tolist()}")
                            debug_log(f"APPLY left grip idx {LEFT_GRIPPER_INDICES.tolist()} vals={target[LEFT_GRIPPER_INDICES].tolist()}")
                            if current.size >= robot.num_dof:
                                debug_log(f"LIVE right arm vals={current[RIGHT_ARM_INDICES].tolist()}")
                                debug_log(f"LIVE left arm vals={current[LEFT_ARM_INDICES].tolist()}")
                                debug_log(f"LIVE right grip vals={current[RIGHT_GRIPPER_INDICES].tolist()}")
                                debug_log(f"LIVE left grip vals={current[LEFT_GRIPPER_INDICES].tolist()}")
                                debug_log(f"LIVE full22={current[:robot.num_dof].tolist()}")
            except Exception as exc:
                debug_log(f"  WARNING: bad Quest/openarm_control IK update: {exc}")

        if _PHASE_TIMING:
            _t = _phase("recv_ik", _t)
        apply_targets(robot, target[:robot.num_dof])
        try:
            recorder.pre_step()
        except Exception as exc:
            debug_log(f"WARNING: recorder pre_step failed: {exc}")
        # world.step(render=True) already steps physics, renders every render
        # product once, and pumps the Kit app. The historical extra
        # simulation_app.update() here rendered ALL products a SECOND time
        # per loop (no physics in between) -- it halved the loop rate.
        if _PHASE_TIMING:
            _t = _phase("apply_prestep", _t)
            world.step(render=False)   # physics only
            _t = _phase("physics", _t)
            simulation_app.update()    # ONE render pass + encode submit
            _t = _phase("render_encode", _t)
        else:
            world.step(render=True)
        check_box_latches()
        if _PHASE_TIMING:
            _t = _phase("latches", _t)
        if _mjpeg_state is not None:
            try:
                _mjpeg_capture_tick()
            except Exception as exc:  # noqa: BLE001
                debug_log(f"WARNING: mjpeg capture failed: {exc}")
            if _PHASE_TIMING:
                _t = _phase("mjpeg", _t)
        if args.record_video:
            capture_video_frame()
        try:
            recorder.maybe_record_frame(frame_counter, msg, last_active)
        except Exception as exc:
            debug_log(f"WARNING: recorder frame failed: {exc}")
        if _PHASE_TIMING:
            _phase("record_readback", _t)

finally:
    debug_log("Shutting down")
    receiver.close()
    stop_video_recording()
    try:
        recorder.close_video_writers(wait=True)
    except Exception:
        pass
    for thread in getattr(recorder, "save_threads", []):
        try:
            thread.join(timeout=30.0)
        except Exception:
            pass
    try:
        _debug_log_file.flush()
        _debug_log_file.close()
    except Exception:
        pass
    simulation_app.close()
