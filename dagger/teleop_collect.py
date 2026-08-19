"""Round-0 teleop demo collection in MuJoCo (no policy).

Quest buttons: A = save episode + reset, B = discard + reset.
Works identically with kbm_quest_sender.py (no headset needed).

Usage:
  MUJOCO_GL=egl python -m dagger.teleop_collect --out data/dagger/round0_demos \
      --band 0.0 0.03 --episodes 40 [--view]
"""
import argparse
import time

from .quest_io import QuestSession, log, merge_targets16, slew_targets16
from .recorder import EpisodeRecorder
from .scene import CAMERAS, CONTROL_HZ, MovePuckEnv
from . import PROMPT


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--band", nargs=2, type=float, default=[-0.03, 0.03],
                    help="signed puck y band (min max)")
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--udp-port", type=int, default=5006)
    ap.add_argument("--site", default="sim-local")
    ap.add_argument("--cell", default="cell-0")
    ap.add_argument("--task-id", default="move_puck_goal_a")
    ap.add_argument("--view", action="store_true", help="open a live viewer window")
    ap.add_argument("--scripted", action="store_true",
                    help="use the scripted push expert instead of the Quest (headset-free demos)")
    args = ap.parse_args()

    env = MovePuckEnv(seed=int(time.time()) % 2**31)
    recorder = EpisodeRecorder(
        args.out, fps=CONTROL_HZ, task=PROMPT, cameras=CAMERAS,
        raas_meta={
            "site_id": args.site, "cell_id": args.cell, "task_id": args.task_id,
            "checkpoint_id": None, "gate": None,
        },
    )
    if args.scripted:
        from .scripted_expert import ScriptedPusher
        expert = ScriptedPusher(env)
        quest = None
    else:
        expert = None
        quest = QuestSession(port=args.udp_port)

    viewer = None
    if args.view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)

    def new_episode():
        pose = env.sample_pose(tuple(args.band))
        obs = env.reset(**pose)
        recorder.start_episode(
            episode_kind="teleop_demo",
            object_pose_init=[pose["puck_x"], pose["puck_y"], pose["puck_yaw"]],
        )
        if quest is not None:
            # anchor the operator's hand to the arm's current EE so the first
            # valid pose continues from here instead of snapping
            quest.set_anchor(env.ee_rel("right"), env.ee_rel("left"))
        if expert is not None:
            expert.reset()
        log(f"[collect] episode {recorder.episodes_written + 1}/{args.episodes} "
            f"puck y={pose['puck_y']:+.3f}")
        return obs

    obs = new_episode()
    targets = env.hold_targets()
    period = 1.0 / CONTROL_HZ
    ep_steps = 0
    try:
        while recorder.episodes_written < args.episodes:
            t0 = time.perf_counter()
            if expert is not None:
                t = expert.targets16()
                if t is not None:
                    targets = slew_targets16(targets, t)
            else:
                q = quest.poll()
                if q["a"]:
                    recorder.save_episode(success=env.success())
                    obs = new_episode()
                    targets = env.hold_targets()
                    continue
                if q["b"]:
                    recorder.discard_episode()
                    obs = new_episode()
                    targets = env.hold_targets()
                    continue
                merged = merge_targets16(targets, q["targets16"], q["active"])
                targets = slew_targets16(targets, merged)
            # record (s_t, a_t) BEFORE stepping — post-step obs would bake a
            # one-tick lag into the dataset
            recorder.record_step(
                state16=obs["state"], target16=targets, images=obs["images"],
                control_owner="operator",
            )
            obs = env.step(targets)
            ep_steps += 1
            if expert is not None:
                # auto save/discard: scripted mode has no buttons
                if env.success() and expert.done():
                    recorder.save_episode(success=True)
                    obs = new_episode(); targets = env.hold_targets(); ep_steps = 0
                elif expert.done() or ep_steps > 45 * CONTROL_HZ:
                    log("[collect] scripted attempt failed — discarding")
                    recorder.discard_episode()
                    obs = new_episode(); targets = env.hold_targets(); ep_steps = 0
                continue  # scripted mode runs as fast as the sim allows
            if env.success():
                log("[collect] success detected — press A to save (or B to discard)")
            if viewer is not None:
                viewer.sync()
            dt = time.perf_counter() - t0
            if dt < period:
                time.sleep(period - dt)
    except KeyboardInterrupt:
        log("[collect] interrupted")
    finally:
        # always drop the open (unfinished) episode dir — a metadata-less
        # orphan would crash every downstream CLI
        recorder.discard_episode()
        if quest is not None:
            quest.close()
        env.close()
    log(f"[collect] done: {recorder.episodes_written} episodes in {args.out}")


if __name__ == "__main__":
    main()
