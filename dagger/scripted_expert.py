"""Scripted push-to-goal expert for headset-free loop runs.

Drives the RIGHT arm through openarm_control IK (the same path a Quest
operator's poses take). Two primitives:

  sweep — plan a straight push through the puck toward goal_a and execute it
          as fixed waypoints; re-plan and sweep again until the puck settles
          on the goal.
  drag  — when the puck sits too close to the robot base for a behind-the-puck
          sweep (the policy often shoves it there), straddle it with open
          fingers, cage it, and drag it into open workspace first.

Deliberately crude — it plays the role of a human operator, not an optimal
controller.

Used two ways:
  - teleop_collect --scripted     collect round-0 demos automatically
  - rollout --scripted-expert     stand-in operator for gated rollouts
"""
import os

import mujoco
import numpy as np

from .quest_io import ik_result_to_logical16, make_ik, _seed_home_targets

# Home EE orientation, arm_origin-relative (same as the parked pose).
_HOME_EE_QUAT = np.array([0.707, 0.0, -0.707, 0.0])

TRAVEL_Z = -0.20      # safe travel height (arm_origin-relative)
PUSH_Z = -0.275       # sweep height: low enough that the gripper catches the puck
BEHIND = 0.10         # sweep start standoff behind the puck
THROUGH = 0.13        # sweep length past the puck center (segment push)
STEP = 0.012          # max EE target displacement per control tick (m)
WP_TOL = 0.02
# reachable band for EE targets (rel frame) — keeps IK out of stretch poses
X_RANGE = (0.16, 0.46)
Y_RANGE = (-0.30, 0.30)
MAX_REPLANS = 20
# right gripper: open at -limit, closed at 0
GRIP_CLOSED = 0.0
GRIP_OPEN = -1.57 / 2.0
GRIP_CAGE = -0.35     # partially closed: cages the 7 cm puck between fingers
DRAG_X_MIN = 0.26     # puck rel-x below this → sweep start unreachable, drag instead
DRAG_TARGET = np.array([0.32, -0.06])  # open workspace, goal side


def _clamp(p):
    return np.array([
        np.clip(p[0], *X_RANGE), np.clip(p[1], *Y_RANGE), p[2],
    ])


def _wp(pos, grip=GRIP_CLOSED):
    return {"p": np.asarray(pos, dtype=np.float64), "grip": float(grip)}


class ScriptedPusher:
    """Emits logical-16 joint targets per control tick, like QuestSession."""

    def __init__(self, env):
        self.env = env
        self.ik = make_ik()
        m = env.model
        self._origin_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "arm_origin")
        self._goal_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "goal_a_site")
        self._ee_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_ee_control_point")
        self.reset()

    # Execution fix (amendment a-e2-2): the virtual EE marker used to march at
    # STEP per tick regardless of whether the slew-limited real arm followed,
    # so sweeps completed "virtually" without real contact (1/190 from-scratch
    # successes on the held-out band). The marker now advances only while the
    # real EE is within TRACK_TOL, and a real arm that stops making progress
    # for STUCK_TICKS lifts clear and replans instead of pressing forever.
    TRACK_TOL = 0.05    # m: max virtual-vs-real EE divergence before holding
    STUCK_TICKS = 45    # ticks (1.5 s) without real-EE motion -> lift + replan

    def reset(self):
        self._ee = None
        self._grip = GRIP_CLOSED
        self._plan = []
        self._replans = 0
        self.finished = False
        self._last_real = None
        self._still = 0
        import openarm_mujoco.v2 as v2
        _seed_home_targets(self.ik, os.environ.get("OPENARM_MJCF") or v2.openarm_cell_xml())

    # ── frames ───────────────────────────────────────────────────────

    def _origin(self):
        d = self.env.data
        return (d.site_xpos[self._origin_id].copy(),
                d.site_xmat[self._origin_id].reshape(3, 3).copy())

    def _to_rel(self, p_world):
        po, Ro = self._origin()
        return Ro.T @ (np.asarray(p_world, dtype=np.float64) - po)

    # ── planning ─────────────────────────────────────────────────────

    def _replan(self):
        self._replans += 1
        if self._replans > MAX_REPLANS:
            self.finished = True
            self._plan = [_wp(_clamp(np.array([*self._ee[:2], TRAVEL_Z])))]
            return
        puck = self._to_rel(self.env.puck_pos())
        goal = self._to_rel(self.env.data.site_xpos[self._goal_id])

        if puck[0] < DRAG_X_MIN:
            # puck jammed near the base: cage it and drag it into the open
            over = _clamp(np.array([puck[0], puck[1], TRAVEL_Z]))
            down = np.array([over[0], over[1], PUSH_Z])
            out = _clamp(np.array([*DRAG_TARGET, PUSH_Z]))
            self._plan = [
                _wp(over, GRIP_OPEN),                     # travel over the puck, fingers open
                _wp(down, GRIP_OPEN),                     # descend, straddle
                _wp(down, GRIP_CAGE),                     # cage
                _wp(out, GRIP_CAGE),                      # drag into open workspace
                _wp(np.array([*out[:2], TRAVEL_Z]), GRIP_OPEN),  # release + lift
            ]
            return

        direction = goal[:2] - puck[:2]
        dist = float(np.linalg.norm(direction))
        direction /= max(dist, 1e-6)
        start = _clamp(np.array([*(puck[:2] - direction * BEHIND), TRAVEL_Z]))
        end = _clamp(np.array([*(puck[:2] + direction * min(THROUGH, dist)), PUSH_Z]))
        self._plan = [
            _wp(start),                                   # travel over the start point
            _wp(np.array([*start[:2], PUSH_Z])),          # descend
            _wp(end),                                     # sweep through the puck
            _wp(np.array([*end[:2], TRAVEL_Z])),          # lift clear
        ]

    # ── control ──────────────────────────────────────────────────────

    def targets16(self):
        """One control tick: advance EE target, solve IK, return logical 16."""
        if self._ee is None:
            self._ee = self._to_rel(self.env.data.site_xpos[self._ee_id])
        if self.env.success():
            self.finished = True
            self._plan = [_wp(np.array([*self._ee[:2], TRAVEL_Z]))]

        real = self._to_rel(self.env.data.site_xpos[self._ee_id])
        if self._last_real is not None and np.linalg.norm(real - self._last_real) < 0.002:
            self._still += 1
        else:
            self._still = 0
        self._last_real = real.copy()
        if self._still >= self.STUCK_TICKS and not self.finished:
            # real arm pinned (e.g. fist resting on the puck): lift clear from
            # where the arm actually is, then replan the sweep.
            self._still = 0
            self._ee = real.copy()
            self._plan = [_wp(_clamp(np.array([real[0], real[1], TRAVEL_Z])), GRIP_OPEN)]

        if not self._plan:
            if self.finished:
                return None
            self._replan()
        way = self._plan[0]
        delta = way["p"] - self._ee
        n = np.linalg.norm(delta)
        self._grip = way["grip"]
        if np.linalg.norm(real - self._ee) > self.TRACK_TOL:
            pass  # hold the current virtual target until the real arm catches up
        elif n < WP_TOL:
            self._plan.pop(0)
        else:
            self._ee = self._ee + (delta / n) * min(STEP, n)

        pose = np.concatenate([self._ee, _HOME_EE_QUAT]).astype(np.float32)
        self.ik.set_target("right", pose)
        self.ik.set_gripper("right", self._grip)
        result = self.ik.solve()
        if result is None:
            return None
        return ik_result_to_logical16(result)

    def done(self):
        return self.finished and (self.env.success() or self._replans > MAX_REPLANS)
