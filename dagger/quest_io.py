"""Quest input path, extracted from teleop_collect_openarm_packingbench.py.

Everything here is simulator-agnostic: UDP JSON in, rectified EE poses and an
async IK worker producing 16-dim joint solutions out. The wire protocol is the
OpenArm Quest APK's (see repo README "Wire protocol"); kbm_quest_sender.py is a
keyboard stand-in speaking the same protocol.
"""
import json
import os
import select
import socket
import threading
import time
from argparse import Namespace
from pathlib import Path

import numpy as np


def log(msg):
    print(msg, flush=True)


# ── quaternions (verbatim from the teleop script) ────────────────────────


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


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ── UDP receiver ─────────────────────────────────────────────────────────


class JsonUdpReceiver:
    """Latest-value UDP JSON receiver (drains the socket, keeps newest)."""

    def __init__(self, host="0.0.0.0", port=5006, buf_size=4096):
        self._host = host
        self._port = int(port)
        self._buf_size = int(buf_size)
        self._lock = threading.Lock()
        self._latest = None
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
                    log(f"[quest] Listening on UDP {self._host}:{self._port}")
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
                    log(f"[quest] UDP bind/read failed: {exc}; retrying")
                    time.sleep(1.0)

    @staticmethod
    def _parse(data):
        try:
            line = data.decode("utf-8", errors="replace").strip()
            return json.loads(line) if line else None
        except json.JSONDecodeError:
            return None


# ── pose rectification (Unity LH -> robot frame) ─────────────────────────

_FRAME_ROT = np.array([
    [0.0, 0.0, -1.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)
_FRAME_QUAT = rot_to_quat(_FRAME_ROT)
# IK targets are ARM_ORIGIN-RELATIVE in current openarm_control (verified:
# home EE sits at rel [0.216, ∓0.154, -0.22]). This offset centers the
# operator's hand workspace there; tune via DAGGER_FRAME_OFFSET if the arm
# parks somewhere awkward on your first Quest session.
_FRAME_OFFSET_NECK = np.array(
    json.loads(os.environ.get("DAGGER_FRAME_OFFSET", "[0.25, 0.0, -0.20]")),
    dtype=np.float64,
)
_IDENTITY_REF = {"x": 0.0, "y": 0.0, "z": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}
RIGHT_EE_QUAT_FIX = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
VALID_INVALID = 2


def parse_lh_to_rh(c):
    pos = np.array([c["x"], c["y"], -c["z"]], dtype=np.float64)
    quat = np.array([c["qw"], -c["qx"], -c["qy"], c["qz"]], dtype=np.float64)
    quat /= max(np.linalg.norm(quat), 1e-12)
    return pos, quat


def map_trigger_to_gripper(trigger, side):
    # Quest trigger: 0=open/rest, 1=closed/grip.
    # v2 left finger opens at +limit, right finger opens at -limit; closed is 0
    # for both. (The Isaac script's inverted right branch was masked by its
    # logical_gripper_to_isaac re-normalization, which this port doesn't have —
    # here the value goes straight into the finger position actuator.)
    trigger = float(np.clip(trigger, 0.0, 1.0))
    if side == "right":
        return (-1.57 / 2.0) * (1.0 - trigger)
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


# ── IK ───────────────────────────────────────────────────────────────────


def make_ik(max_iters=None):
    """openarm_control bimanual IK on the packaged cell model."""
    from openarm_control import IKParams, Kinematics, setup_from_args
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
        origin_frame="arm_origin",
        origin_frame_type="site",
    ))
    ik = Kinematics(
        ik_setup,
        IKParams(
            max_iters=int(max_iters or os.environ.get("OPENARM_IK_MAX_ITERS", "10")),
            dt=0.1, damping=0.1, posture_cost=0.01, lm_damping=0.01,
        ),
    )
    _seed_home_targets(ik, ik_xml)
    log(f"[ik] openarm_control IK ready ({ik_xml})")
    return ik


import functools


@functools.lru_cache(maxsize=4)
def home_ee_poses(ik_xml_str):
    """Home-keyframe EE poses (arm_origin-relative), cached — the MJCF parse
    is expensive and callers re-seed on every episode/summon."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(ik_xml_str)
    d = mujoco.MjData(m)
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(m, d, key)
    mujoco.mj_forward(m, d)
    oid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "arm_origin")
    po = d.site_xpos[oid].copy()
    Ro = d.site_xmat[oid].reshape(3, 3).copy()
    out = {}
    for side, site in (("right", "right_ee_control_point"), ("left", "left_ee_control_point")):
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
        p_rel = Ro.T @ (d.site_xpos[sid] - po)
        q_rel = rot_to_quat(Ro.T @ d.site_xmat[sid].reshape(3, 3))
        out[side] = np.concatenate([p_rel, q_rel]).astype(np.float32)
    return out


def _seed_home_targets(ik, ik_xml):
    """Seed both EE targets with the home pose (arm_origin-relative) so the
    solver is ready() immediately and any side without live Quest input holds
    home instead of blocking solve() ('No target set for RelativeFrameTask')."""
    poses = home_ee_poses(str(ik_xml))
    for side in ("right", "left"):
        ik.set_target(side, poses[side].copy())
        ik.set_gripper(side, 0.0)


class AsyncIkWorker:
    """Background IK solves; latest-value slots both ways (from the teleop script)."""

    def __init__(self, ik):
        self._ik = ik
        self._lock = threading.Lock()
        self._input = None
        self._result = None
        self.result_stamp = 0.0
        self.solves = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ik-worker")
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
                log(f"WARNING: async IK solve failed: {exc}")
                continue
            if result is not None:
                arr = np.asarray(result, dtype=np.float64)
                with self._lock:
                    self._result = arr
                    self.result_stamp = time.perf_counter()
                    self.solves += 1


def ik_result_to_logical16(result):
    """openarm_control solve() output (right[0:8], left[8:16]) -> logical order
    [L1..L7, Lgrip, R1..R7, Rgrip] shared by state/action/converter."""
    result = np.asarray(result, dtype=np.float64)
    out = np.empty(16, dtype=np.float64)
    out[0:7] = result[8:15]   # left arm
    out[7] = result[15]       # left gripper (logical)
    out[8:15] = result[0:7]   # right arm
    out[15] = result[7]       # right gripper (logical)
    return out


def merge_targets16(prev, new, active):
    """Apply IK output per active side only; the untracked arm holds its
    previous targets instead of being steered toward home/stale IK state."""
    out = np.asarray(prev, dtype=np.float64).copy()
    left_active, right_active = active
    if new is not None:
        if left_active:
            out[0:8] = new[0:8]
        if right_active:
            out[8:16] = new[8:16]
    return out


def slew_targets16(prev, new, max_delta=0.05):
    """Per-joint rate limit (rad per control tick) so a takeover can never
    slam the position servos from the policy posture to the hand pose."""
    prev = np.asarray(prev, dtype=np.float64)
    new = np.asarray(new, dtype=np.float64)
    return prev + np.clip(new - prev, -max_delta, max_delta)


class QuestSession:
    """Bundles receiver + IK worker; tracks button edges; hand→EE anchoring.

    Anchoring: call set_anchor(ee_rel_right, ee_rel_left) with the arm's
    CURRENT arm_origin-relative EE positions (e.g. at takeover or episode
    start). The first valid hand pose per side after that latches as the hand
    reference, and later targets are ee_anchor + (hand − hand_ref): the arm
    continues from where it is instead of snapping to the operator's absolute
    hand position (the quest_ref/ee_ref logic of the original Isaac script —
    also what makes kbm_quest_sender's arbitrary rest pose usable).

    poll() returns a dict with:
        targets16   latest IK solution in logical order (or None)
        active      (left_active, right_active)
        a, b        edge-triggered button presses (True on rising edge)
        msg         raw message (or None)
    """

    def __init__(self, host="0.0.0.0", port=5006):
        self.receiver = JsonUdpReceiver(host, port)
        self.worker = AsyncIkWorker(make_ik())
        self._prev_a = False
        self._prev_b = False
        self._ee_anchor = {"right": None, "left": None}
        self._hand_ref = {"right": None, "left": None}

    def set_anchor(self, ee_rel_right=None, ee_rel_left=None):
        if ee_rel_right is not None:
            self._ee_anchor["right"] = np.asarray(ee_rel_right, dtype=np.float64)[:3]
            self._hand_ref["right"] = None
        if ee_rel_left is not None:
            self._ee_anchor["left"] = np.asarray(ee_rel_left, dtype=np.float64)[:3]
            self._hand_ref["left"] = None

    def clear_anchor(self):
        self._ee_anchor = {"right": None, "left": None}
        self._hand_ref = {"right": None, "left": None}

    def _rebase(self, side, pose):
        if pose is None or self._ee_anchor[side] is None:
            return pose
        if self._hand_ref[side] is None:
            self._hand_ref[side] = pose[:3].copy()
        pose = pose.copy()
        pose[:3] = self._ee_anchor[side] + (pose[:3] - self._hand_ref[side])
        return pose

    def poll(self):
        msg = self.receiver.latest()
        out = {"targets16": None, "active": (False, False), "a": False, "b": False, "msg": msg}
        if msg is None:
            return out
        a = bool(msg.get("a", False))
        b = bool(msg.get("b", False))
        out["a"] = a and not self._prev_a
        out["b"] = b and not self._prev_b
        self._prev_a, self._prev_b = a, b

        v_left = int(msg.get("vl", msg.get("v", 0)))
        v_right = int(msg.get("vr", msg.get("v", 0)))
        pose_right, pose_left = quest_poses(msg)
        right_active = pose_right is not None and v_right == 0
        left_active = pose_left is not None and v_left == 0
        out["active"] = (left_active, right_active)
        pose_right = self._rebase("right", pose_right) if right_active else None
        pose_left = self._rebase("left", pose_left) if left_active else None

        if right_active or left_active:
            self.worker.submit(
                pose_right.astype(np.float32) if right_active else None,
                pose_left.astype(np.float32) if left_active else None,
                map_trigger_to_gripper(msg["rt"], "right") if "rt" in msg else None,
                map_trigger_to_gripper(msg["lt"], "left") if "lt" in msg else None,
            )
        result = self.worker.latest()
        if result is not None:
            out["targets16"] = ik_result_to_logical16(result)
        return out

    def close(self):
        self.worker.stop()
        self.receiver.close()
