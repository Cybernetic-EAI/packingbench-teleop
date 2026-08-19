"""Policy-driven rollouts with uncertainty-gated human takeover.

Flow per the RaaS design doc:
  policy drives → gate score at each chunk boundary → past threshold: STOP AND
  HOLD + summon (console bell) → operator presses A to take control (Quest→IK)
  → operator presses B to release → reason-code prompt (1-4) → policy resumes.
Operator can also press A at any time (manual precautionary takeover).
Every rollout is recorded, clean or intervened.

Modes:
  --calibrate     gate off, scores collected; writes gate_calibration.json
                  next to the checkpoint at the end.
  (default)       gated rollout using the checkpoint's gate_calibration.json.

Usage:
  MUJOCO_GL=egl python -m dagger.rollout --checkpoint <ckpt_dir> \
      --out data/dagger/round1 --band 0.08 0.16 --episodes 30
  ... --calibrate --band 0.0 0.03 --episodes 15
"""
import argparse
import sys
import time

import numpy as np

from . import PROMPT, REASON_CODES
from .gate import OPERATOR, POLICY, SummonGate, load_calibration, save_calibration
from .quest_io import QuestSession, log, merge_targets16, slew_targets16
from .recorder import EpisodeRecorder
from .scene import CAMERAS, CONTROL_HZ, MovePuckEnv

DEFAULT_MAX_S = 60


def prompt_reason():
    codes = dict(enumerate(REASON_CODES, start=1))
    log("[triage] reason code? " + "  ".join(f"{k}={v}" for k, v in codes.items()))
    while True:
        try:
            choice = input("[triage] 1-4 > ").strip()
        except EOFError:
            return "operator_precaution"
        if choice in {"1", "2", "3", "4"}:
            return codes[int(choice)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--band", nargs=2, type=float, required=True)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--udp-port", type=int, default=5006)
    ap.add_argument("--site", default="sim-local")
    ap.add_argument("--cell", default="cell-0")
    ap.add_argument("--task-id", default="move_puck_goal_a")
    ap.add_argument("--eval-poses", default=None,
                    help="JSON file with a fixed list of {puck_x,puck_y,puck_yaw} (overrides --band sampling)")
    ap.add_argument("--no-teleop", action="store_true",
                    help="no operator available: summons are logged, episode ends at failure")
    ap.add_argument("--scripted-expert", action="store_true",
                    help="scripted push expert answers summons instead of a Quest operator "
                         "(headset-free loop rehearsal; releases with reason=policy_error)")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=DEFAULT_MAX_S,
                    help="episode time cap (sim seconds)")
    ap.add_argument("--layer1-timeout", type=float, default=None,
                    help="Layer-1 safety predicate: summon if the task is not done "
                         "after this many sim seconds (cycle time exceeding nominal). "
                         "Catches confidently-wrong failures the uncertainty gate misses.")
    args = ap.parse_args()

    from .policy_adapter import SmolVLAAdapter  # deferred: needs torch

    policy = SmolVLAAdapter(args.checkpoint)
    calib = None if args.calibrate else load_calibration(args.checkpoint)
    if not args.calibrate and calib is None:
        sys.exit(f"No gate_calibration.json in {args.checkpoint} — run --calibrate first.")

    gate = SummonGate(
        exec_horizon=policy.n_action_steps,
        threshold=None if args.calibrate else calib["threshold"],
        window=args.window, patience=args.patience, calibrating=args.calibrate,
    )
    env = MovePuckEnv(seed=int(time.time()) % 2**31)
    recorder = EpisodeRecorder(
        args.out, fps=CONTROL_HZ, task=PROMPT, cameras=CAMERAS,
        raas_meta={
            "site_id": args.site, "cell_id": args.cell, "task_id": args.task_id,
            "checkpoint_id": str(args.checkpoint),
            "gate": None if args.calibrate else {
                "threshold": calib["threshold"],
                "handback_threshold": calib.get("handback_threshold"),
                "calibration_id": calib.get("calibration_id"),
            },
        },
    )
    scripted = None
    if args.scripted_expert:
        quest = None
    elif args.no_teleop:
        quest = None
    else:
        quest = QuestSession(port=args.udp_port)

    poses = None
    if args.eval_poses:
        import json as _json
        poses = _json.loads(open(args.eval_poses).read())

    viewer = None
    if args.view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)

    all_scores = []
    results = []
    for ep in range(args.episodes):
        pose = poses[ep % len(poses)] if poses else env.sample_pose(tuple(args.band))
        obs = env.reset(**pose)
        policy.reset()
        gate.finish_episode()
        recorder.start_episode(
            episode_kind="clean",
            object_pose_init=[pose["puck_x"], pose["puck_y"], pose.get("puck_yaw", 0.0)],
        )
        log(f"[rollout] ep {ep + 1}/{args.episodes} puck y={pose['puck_y']:+.3f} "
            f"({'CALIBRATE' if args.calibrate else f'gamma={gate.threshold:.4f}'})")

        intervened = False
        targets = env.hold_targets()
        hold = False
        step = 0
        expert_steps = 0
        max_steps = int(args.max_seconds * CONTROL_HZ)
        while step < max_steps:
            q = quest.poll() if quest else {"targets16": None, "a": False, "b": False,
                                            "active": (False, False)}

            if gate.controller == POLICY:
                if hold:
                    # summoned: hold posture until an operator takes control
                    if args.scripted_expert:
                        if scripted is None:
                            from .scripted_expert import ScriptedPusher
                            scripted = ScriptedPusher(env)
                        scripted.reset()
                        gate.take()
                        recorder.begin_intervention()
                        intervened = True
                        hold = False
                        expert_steps = 0
                        log("[rollout] SCRIPTED EXPERT HAS CONTROL")
                    elif q["a"]:
                        gate.take()
                        quest.set_anchor(env.ee_rel("right"), env.ee_rel("left"))
                        recorder.begin_intervention()
                        intervened = True
                        hold = False
                        log("[rollout] OPERATOR HAS CONTROL — press B to release")
                elif q["a"]:  # manual precautionary takeover (no summon pending)
                    gate.take()
                    quest.set_anchor(env.ee_rel("right"), env.ee_rel("left"))
                    recorder.begin_intervention()
                    intervened = True
                    log("[rollout] MANUAL TAKEOVER")
                else:
                    action, boundary, chunks = policy.act_and_score(obs, n_samples=args.n_samples)
                    targets = action
                    if boundary:
                        score, summon = gate.observe_chunks(chunks)
                        if summon:
                            if args.no_teleop:
                                log(f"[rollout] gate fired (score={score:.4f}) — no operator, continuing")
                            else:
                                gate.summon()
                                hold = True
                                targets = env.hold_targets()
                                print("\a", end="", flush=True)  # audible summon
                                log(f"[rollout] SUMMON (score={score:.4f}) — press A to take over")
                    # Layer-1 predicate (cycle time exceeded nominal): summons
                    # even when the uncertainty gate is confidently wrong
                    if (not hold and args.layer1_timeout is not None
                            and not args.no_teleop and not args.calibrate
                            and not env.success()):
                        px, py, _ = env.puck_pos()
                        out_of_envelope = not (0.40 <= px <= 0.75 and abs(py) <= 0.26)
                        if step > args.layer1_timeout * CONTROL_HZ:
                            gate.summon(); hold = True; targets = env.hold_targets()
                            log(f"[rollout] LAYER-1 SUMMON (cycle time > {args.layer1_timeout:.0f}s)")
                        elif out_of_envelope and step > 2 * CONTROL_HZ:
                            gate.summon(); hold = True; targets = env.hold_targets()
                            log(f"[rollout] LAYER-1 SUMMON (object outside pose envelope: "
                                f"x={px:.2f} y={py:.2f})")
            else:  # operator driving
                if args.scripted_expert and scripted is not None:
                    t = scripted.targets16()
                    if t is not None:
                        targets = t
                    expert_steps += 1
                    if env.success() or scripted.done() or expert_steps > 30 * CONTROL_HZ:
                        # only a correction that actually reached the goal is a
                        # usable expert demonstration
                        recorder.end_intervention(
                            "policy_error" if env.success() else "operator_precaution")
                        gate.release()
                        policy.reset()
                        log("[rollout] scripted expert released — policy resumes")
                else:
                    merged = merge_targets16(targets, q["targets16"], q["active"])
                    targets = slew_targets16(targets, merged)
                    if q["b"]:
                        reason = prompt_reason()
                        recorder.end_intervention(reason)
                        gate.release()
                        quest.clear_anchor()
                        policy.reset()  # flush stale chunk queue
                        log(f"[rollout] released (reason={reason}) — policy resumes")

            # record (s_t, a_t): the observation the action was computed FROM,
            # then step. Recording post-step obs would bake a one-tick lag
            # into every dataset.
            recorder.record_step(
                state16=obs["state"], target16=targets, images=obs["images"],
                control_owner="operator" if gate.controller == OPERATOR else "policy",
                gate_score=gate.last_score,
            )
            obs = env.step(targets)
            if viewer is not None:
                viewer.sync()
            step += 1
            if env.success():
                break
            if env.puck_dropped():
                if gate.controller == OPERATOR:
                    recorder.end_intervention("environment_fault")
                    gate.release()
                    if quest:
                        quest.clear_anchor()
                log("[rollout] puck dropped — episode over")
                break

        success = env.success()
        # success can land while the operator still holds control (settle is
        # detected after env.step, release checks run before it) — close the
        # intervention with its true outcome, not the auto 'operator_precaution'
        if gate.controller == OPERATOR:
            if args.scripted_expert or args.no_teleop:
                reason = "policy_error" if success else "operator_precaution"
            else:
                reason = prompt_reason()
            recorder.end_intervention(reason)
            gate.release()
            if quest:
                quest.clear_anchor()
        recorder.save_episode(success=success)
        # re-tag kind if there was an intervention (recorder wrote 'clean')
        _fix_kind(recorder, intervened)
        all_scores.extend(gate.finish_episode())
        results.append({"episode": ep, "success": success, "intervened": intervened,
                        "pose": pose, "steps": step})
        log(f"[rollout]   -> success={success} intervened={intervened} steps={step}")

    if args.calibrate:
        save_calibration(args.checkpoint, scores=all_scores, window=args.window,
                         extra={"n_samples": args.n_samples, "band": list(args.band),
                                "episodes": args.episodes})
    _write_summary(args.out, results)
    recorder.discard_episode()  # clean any half-open dir (crash/interrupt safety)
    if quest:
        quest.close()
    env.close()


def _fix_kind(recorder, intervened):
    """Recorder starts every rollout as 'clean'; upgrade after the fact."""
    if not intervened:
        return
    import json
    ep_dir = recorder.episodes_dir / f"episode_{recorder._ep_index - 1:06d}"
    meta_path = ep_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta["episode_kind"] = "intervened"
        meta_path.write_text(json.dumps(meta, indent=2))


def _write_summary(out_dir, results):
    import json
    from pathlib import Path
    n = len(results)
    summary = {
        "episodes": n,
        "successes": sum(r["success"] for r in results),
        "interventions": sum(r["intervened"] for r in results),
        "results": results,
    }
    Path(out_dir, "rollout_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"[rollout] summary: {summary['successes']}/{n} success, "
        f"{summary['interventions']}/{n} intervened")


if __name__ == "__main__":
    main()
