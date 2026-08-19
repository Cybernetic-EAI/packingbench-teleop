"""OpenArm move-puck MuJoCo environment for the DAgger rehearsal.

Physics at the model timestep, control/record at CONTROL_HZ. State/action are
16-dim logical vectors [L1..L7, Lgrip, R1..R7, Rgrip]; the lifter is held at
home. Success = puck settled on goal_a for SETTLE_S seconds.
"""
import os
from pathlib import Path

import mujoco
import numpy as np

from . import JOINT_NAMES  # noqa: F401  (shared order documented there)

CONTROL_HZ = 30
CAMERAS = ("camera_ceiling", "camera_head_right")
CAM_RES = (240, 320)  # (height, width)
GOAL_RADIUS = 0.075  # puck is 7 cm wide; center within 7.5 cm reads as on the pad
SETTLE_S = 1.0

_ARM_JOINTS = [f"openarm_left_joint{i}" for i in range(1, 8)] + ["openarm_left_finger_joint1"] \
    + [f"openarm_right_joint{i}" for i in range(1, 8)] + ["openarm_right_finger_joint1"]
_ACTUATORS = [f"left_joint{i}_ctrl" for i in range(1, 8)] + ["left_finger1_ctrl"] \
    + [f"right_joint{i}_ctrl" for i in range(1, 8)] + ["right_finger1_ctrl"]


def scene_xml_path():
    override = os.environ.get("DAGGER_SCENE_XML")
    if override:
        return Path(override)
    import openarm_mujoco.v2 as v2
    return Path(v2.openarm_cell_xml()).parent / "move_puck_cell_scene.xml"


class MovePuckEnv:
    def __init__(self, seed=0, cam_res=CAM_RES, cameras=CAMERAS):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml_path()))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.cameras = tuple(cameras)
        self._renderers = {
            cam: mujoco.Renderer(self.model, cam_res[0], cam_res[1]) for cam in self.cameras
        }
        self.substeps = max(1, round((1.0 / CONTROL_HZ) / self.model.opt.timestep))

        m = self.model
        self._qadr = np.array(
            [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in _ARM_JOINTS]
        )
        self._ctrl_idx = np.array(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in _ACTUATORS]
        )
        assert (self._ctrl_idx >= 0).all(), "actuator names changed in openarm_mujoco"
        self._lifter_ctrl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "lifter_ctrl")
        puck_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "puck")
        self._puck_qadr = m.jnt_qposadr[m.body_jntadr[puck_body]]
        self._puck_vadr = m.jnt_dofadr[m.body_jntadr[puck_body]]
        goal_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "goal_a_site")
        self._goal_site = goal_site
        self._home_key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
        self._puck_home = np.array(m.body_pos[puck_body])  # (0.485, 0.0, 1.027)
        self._settle_count = 0
        self.puck_init = self._puck_home.copy()

    # ── lifecycle ────────────────────────────────────────────────────

    def reset(self, puck_y=None, puck_x=None, puck_yaw=None):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key)
        pos = self._puck_home.copy()
        if puck_x is not None:
            pos[0] = float(puck_x)
        if puck_y is not None:
            pos[1] = float(puck_y)
        yaw = float(puck_yaw) if puck_yaw is not None else 0.0
        q = self._puck_qadr
        self.data.qpos[q:q + 3] = pos
        self.data.qpos[q + 3:q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qvel[self._puck_vadr:self._puck_vadr + 6] = 0
        # start controls at the home pose so position actuators don't yank
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[self._ctrl_idx] = self.data.qpos[self._qadr]
        if self._lifter_ctrl >= 0:
            self.data.ctrl[self._lifter_ctrl] = 0.0
        self._settle_count = 0
        self.puck_init = pos.copy()
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def sample_pose(self, band):
        """band: signed (y_min, y_max); puck y ~ U(y_min, y_max).
        The task pushes to goal_a (y=-0.16) with the RIGHT arm, so bands should
        stay on y <= ~+0.05 — far +y poses are the left arm's territory."""
        lo, hi = sorted(band)
        y = self.rng.uniform(lo, hi)
        x = self._puck_home[0] + self.rng.uniform(-0.02, 0.02)
        yaw = self.rng.uniform(-0.4, 0.4)
        return {"puck_x": x, "puck_y": y, "puck_yaw": yaw}

    # ── stepping ─────────────────────────────────────────────────────

    def step(self, targets16):
        """Apply logical 16-dim joint targets, advance one control tick."""
        self.data.ctrl[self._ctrl_idx] = np.asarray(targets16, dtype=np.float64)
        if self._lifter_ctrl >= 0:
            self.data.ctrl[self._lifter_ctrl] = 0.0
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        if self._on_goal() and self._puck_still():
            self._settle_count += 1
        else:
            self._settle_count = 0
        return self.observe()

    def hold_targets(self):
        """Current joint positions as targets (stop-and-hold posture)."""
        return self.data.qpos[self._qadr].copy()

    # ── observation / status ─────────────────────────────────────────

    def state16(self):
        return self.data.qpos[self._qadr].astype(np.float32)

    def render_cameras(self):
        frames = {}
        for cam, r in self._renderers.items():
            r.update_scene(self.data, camera=cam)
            frames[cam] = r.render()
        return frames

    def observe(self):
        return {"state": self.state16(), "images": self.render_cameras()}

    def puck_pos(self):
        return self.data.qpos[self._puck_qadr:self._puck_qadr + 3].copy()

    def ee_rel(self, side):
        """Current EE position of `side`, arm_origin-relative (the frame IK
        targets live in) — used to anchor Quest input at takeover."""
        m, d = self.model, self.data
        oid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "arm_origin")
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ee_control_point")
        po = d.site_xpos[oid]
        Ro = d.site_xmat[oid].reshape(3, 3)
        return Ro.T @ (d.site_xpos[sid] - po)

    def _on_goal(self):
        goal = self.data.site_xpos[self._goal_site]
        p = self.puck_pos()
        return (np.linalg.norm(p[:2] - goal[:2]) < GOAL_RADIUS) and (p[2] < goal[2] + 0.06)

    def _puck_still(self):
        v = self.data.qvel[self._puck_vadr:self._puck_vadr + 3]
        return float(np.linalg.norm(v)) < 0.02

    def success(self):
        return self._settle_count >= int(SETTLE_S * CONTROL_HZ)

    def puck_dropped(self):
        return self.puck_pos()[2] < 0.9  # fell off the table (top at z=1.005)

    def close(self):
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
