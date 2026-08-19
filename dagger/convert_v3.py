"""Raw DAgger episodes -> LeRobot v3.0 dataset (lerobot 0.6.0 native).

Selection rules (DAgger semantics):
  teleop_demo  : all frames (successful episodes only, unless --keep-failed).
  intervened   : requires triage.json (see triage.py); only frames where the
                 OPERATOR drove, from interventions confirmed as policy_error
                 and train-eligible. Policy-driven frames are never imitated.
  clean        : skipped (they are gate-evaluation data, not imitation data).

Usage:
  python -m dagger.convert_v3 --raw data/dagger/round0_demos --raw data/dagger/round1 \
      --out data/dagger/train_r1 --repo-id local/dagger_r1
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import JOINT_NAMES
from .scene import CAM_RES, CAMERAS
from .policy_adapter import CAM_KEY


def _features():
    feats = {
        "observation.state": {"dtype": "float32", "shape": (16,), "names": list(JOINT_NAMES)},
        "action": {"dtype": "float32", "shape": (16,), "names": list(JOINT_NAMES)},
    }
    for cam in CAMERAS:
        feats[f"observation.images.{CAM_KEY[cam]}"] = {
            "dtype": "video",
            "shape": (CAM_RES[0], CAM_RES[1], 3),
            "names": ["height", "width", "channels"],
        }
    return feats


def _episode_frame_ranges(ep_dir, keep_failed):
    """Yield (start, end) frame ranges eligible for training from one episode."""
    meta = json.loads((ep_dir / "metadata.json").read_text())
    kind = meta.get("episode_kind", "clean")
    n = int(meta["num_frames"])

    if kind == "teleop_demo":
        if meta.get("success") or keep_failed:
            yield 0, n
        return

    if kind != "intervened":
        return
    triage_path = ep_dir / "triage.json"
    if not triage_path.exists():
        print(f"  ! {ep_dir.name}: intervened but untriaged — skipped (run dagger.triage)")
        return
    triage = json.loads(triage_path.read_text())
    owner = np.load(ep_dir / "control_owner.npy")
    for entry in triage.get("interventions", []):
        if not entry.get("train_eligible") or entry.get("reason_code") != "policy_error":
            continue
        s, e = int(entry["start_frame"]), int(entry["end_frame"])
        e = min(e, n)
        # only the operator-driven frames carry expert labels
        mask = owner[s:e] == 1
        if not mask.any():
            continue
        idx = np.flatnonzero(mask) + s
        # contiguous runs
        splits = np.flatnonzero(np.diff(idx) > 1)
        for run in np.split(idx, splits + 1):
            if run.size >= 8:  # ignore sub-quarter-second slivers
                yield int(run[0]), int(run[-1]) + 1


def _video_frames(ep_dir, cam, start, end):
    import imageio.v2 as imageio
    reader = imageio.get_reader(str(ep_dir / "videos" / f"{cam}.mp4"))
    try:
        for i in range(start, end):
            yield np.asarray(reader.get_data(i), dtype=np.uint8)
    finally:
        reader.close()


def build_dataset(out_root, repo_id, sources, *, keep_failed=False, fps=30):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset.create(
        repo_id=repo_id, fps=fps, features=_features(), root=str(out_root),
        robot_type="openarm_v2_bimanual",
        # this box has no system FFmpeg libs; torchcodec can't load — pyav
        # ships its own, so pin it end to end (see train_round.sh too)
        video_backend="pyav",
    )
    total_eps, total_frames = 0, 0
    for src in sources:
        src = Path(src)
        for ep_dir in sorted((src / "episodes").glob("episode_*")):
            if not (ep_dir / "metadata.json").exists():
                print(f"  ! {ep_dir} has no metadata.json (interrupted run?) — skipped")
                continue
            meta = json.loads((ep_dir / "metadata.json").read_text())
            task = meta.get("task", "")
            state = np.load(ep_dir / "joint_pos.npy").astype(np.float32)
            action = np.load(ep_dir / "target_joint_pos.npy").astype(np.float32)
            for start, end in _episode_frame_ranges(ep_dir, keep_failed):
                readers = {
                    cam: _video_frames(ep_dir, cam, start, end) for cam in CAMERAS
                }
                wrote = 0
                for i in range(start, end):
                    frame = {
                        "observation.state": state[i],
                        "action": action[i],
                        "task": task,
                    }
                    ok = True
                    for cam in CAMERAS:
                        try:
                            frame[f"observation.images.{CAM_KEY[cam]}"] = next(readers[cam])
                        except StopIteration:
                            ok = False
                            break
                    if not ok:
                        break
                    ds.add_frame(frame)
                    wrote += 1
                if wrote:
                    ds.save_episode()
                    total_eps += 1
                    total_frames += wrote
                    print(f"  {src.name}/{ep_dir.name} [{start}:{end}] -> {wrote} frames")
    ds.finalize()
    print(f"[convert] {total_eps} training episodes, {total_frames} frames -> {out_root}")
    return total_eps, total_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", action="append", required=True, help="raw run dir (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--keep-failed", action="store_true")
    args = ap.parse_args()
    build_dataset(args.out, args.repo_id, args.raw, keep_failed=args.keep_failed)


if __name__ == "__main__":
    main()
