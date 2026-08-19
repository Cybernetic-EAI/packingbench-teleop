"""DAgger loop rehearsal (RaaS Phase A+B): SmolVLA in MuJoCo, Meta Quest expert.

Modules:
    quest_io        Quest UDP receiver, pose rectification, async IK worker
    scene           OpenArm move-puck MuJoCo environment
    recorder        Raw episode recorder with the RaaS Phase A schema
    gate            Uncertainty gate (STAC MMD, summon-only)
    policy_adapter  SmolVLA inference + N-sample chunk scoring
    teleop_collect  Round-0 demo collection (CLI)
    rollout         Policy-driven rollouts with gated human takeover (CLI)
    convert_v3      Raw episodes -> LeRobot v3.0 dataset
    aggregate       Union of triaged rounds -> training dataset (CLI)
    calibrate       Per-checkpoint gate threshold calibration (CLI)
    triage          Intervention review / reason-code confirmation (CLI)
    metrics         Interventions per cell-hour, gate precision/recall (CLI)
"""

REASON_CODES = ("policy_error", "environment_fault", "operator_precaution", "hardware_fault")
PROMPT = "move the orange puck onto the green goal marker"

# Logical 16-dim joint order shared by state, action, and the converter
# (matches convert_openarm_to_groot.py JOINT_NAMES).
JOINT_NAMES = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", "left_joint7", "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4",
    "right_joint5", "right_joint6", "right_joint7", "right_gripper",
]
