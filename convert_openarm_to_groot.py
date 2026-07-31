#!/usr/bin/env python3
"""Convert raw OpenArm bimanual teleop episodes -> GR00T-flavored LeRobot v2.

Reproduces the layout of
  converted_datasets/openarm_dataset_1_groot_lerobot_fixed_gripper
so it can be validated byte-for-byte against that reference, then reused to
convert new collections (e.g. openarm_packingbench_dataset_1).

KEY CORRECTNESS POINT — gripper stays in RADIANS end to end. The original
converter wrote the gripper *action* in degrees (+-45) while state/everything
else was radians (+-0.785), a 57.3x unit mismatch that broke the gripper at
inference. Here state and action are both sliced straight from the raw radian
joint arrays, so the bug cannot recur. See finetuning/GRIPPER_FIX.md.

Raw episode layout (per episode_XXXXXX/):
  joint_pos.npy         (N,18) float32  radians   -> observation.state
  target_joint_pos.npy  (N,18) float32  radians   -> action
  timestamp.npy         (N,)   float64  wall clock -> timestamp (copied as-is)
  videos/{front,high_opposite,wrist_left,wrist_right}.mp4  (N frames each)
  metadata.json         {task, num_frames, ...}

Output (GR00T LeRobot v2):
  meta/{info,tasks,episodes,modality,stats}.json(l)
  data/chunk-000/episode_XXXXXX.parquet
  videos/chunk-000/observation.images.<cam>/episode_XXXXXX.mp4
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# raw 18-dim joint vector -> 16-dim [L_arm x7, L_grip, R_arm x7, R_grip].
# From teleop_collect_openarm_packingbench.py:
#   LEFT_ARM=[0,2,4,6,8,10,12] LEFT_GRIPPER=[14]
#   RIGHT_ARM=[1,3,5,7,9,11,13] RIGHT_GRIPPER=[16]   (15,17 are finger mimics)
STATE_IDX = [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 16]

JOINT_NAMES = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", "left_joint7", "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4",
    "right_joint5", "right_joint6", "right_joint7", "right_gripper",
]
CAMERAS = ["front", "high_opposite", "wrist_left", "wrist_right"]
IMG_H, IMG_W = 360, 640
CHUNK = 0
QUANTS = [0.01, 0.10, 0.50, 0.90, 0.99]
QKEYS = ["q01", "q10", "q50", "q90", "q99"]


def _ffprobe_fps(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True).stdout.strip()
    num, den = out.split("/")
    return float(num) / float(den)


def _nb_frames(path: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True).stdout.strip()
    return int(out)


def reencode_video(src: Path, dst: Path, out_fps: float, n_expected: int):
    """Re-encode src -> dst at out_fps CFR, preserving EVERY source frame.

    Scales presentation timestamps by src_fps/out_fps so source frame k lands at
    k/out_fps, then samples CFR at out_fps -> exactly the same N frames, just
    relabeled. Asserts the frame count is preserved (index alignment with state).
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_fps = _ffprobe_fps(src)
    scale = src_fps / out_fps
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-vf", f"setpts={scale:.10f}*PTS", "-r", f"{out_fps:g}",
         "-fps_mode", "cfr", "-an",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", str(dst)],
        check=True)
    n_out = _nb_frames(dst)
    if n_out != n_expected:
        raise RuntimeError(
            f"video frame count mismatch {src.name}: got {n_out}, expected {n_expected}")


def per_dim_stats(arr: np.ndarray) -> dict:
    """arr (N, D) -> LeRobot stats dict with per-dim lists (len D)."""
    arr = np.asarray(arr, dtype=np.float64)
    n = arr.shape[0]
    st = {
        "min": arr.min(0).tolist(),
        "max": arr.max(0).tolist(),
        "mean": arr.mean(0).tolist(),
        "std": arr.std(0).tolist(),
        "count": [n] * arr.shape[1],
    }
    q = np.quantile(arr, QUANTS, axis=0)  # (5, D)
    for i, qk in enumerate(QKEYS):
        st[qk] = q[i].tolist()
    return st


def load_episode(ep_dir: Path):
    jp = np.load(ep_dir / "joint_pos.npy").astype(np.float32)
    tp = np.load(ep_dir / "target_joint_pos.npy").astype(np.float32)
    ts = np.load(ep_dir / "timestamp.npy").astype(np.float64).ravel()
    state = jp[:, STATE_IDX]          # radians
    action = tp[:, STATE_IDX]         # radians  (gripper NOT converted -> the fix)
    n = min(len(state), len(action), len(ts))
    meta = json.loads((ep_dir / "metadata.json").read_text())
    task = meta.get("task", "")
    return state[:n], action[:n], ts[:n], task


def write_parquet(path: Path, state, action, ts, ep_idx, task_idx, global_start):
    n = len(state)
    path.parent.mkdir(parents=True, exist_ok=True)
    state_col = pa.array([row.tolist() for row in state.astype(np.float32)],
                         type=pa.list_(pa.float32()))
    action_col = pa.array([row.tolist() for row in action.astype(np.float32)],
                          type=pa.list_(pa.float32()))
    tbl = pa.table({
        "observation.state": state_col,
        "action": action_col,
        "timestamp": pa.array(ts, type=pa.float64()),
        "frame_index": pa.array(np.arange(n, dtype=np.int64)),
        "episode_index": pa.array(np.full(n, ep_idx, dtype=np.int64)),
        "index": pa.array(np.arange(global_start, global_start + n, dtype=np.int64)),
        "task_index": pa.array(np.full(n, task_idx, dtype=np.int64)),
    })
    pq.write_table(tbl, path)


def build_info(total_episodes, total_frames, train_count, fps):
    def vec_feature():
        return {"dtype": "float32", "shape": [16], "names": JOINT_NAMES}

    def scalar(dtype):
        return {"dtype": dtype, "shape": [1], "names": None}

    features = {
        "observation.state": vec_feature(),
        "action": vec_feature(),
        "timestamp": scalar("float64"),
        "frame_index": scalar("int64"),
        "episode_index": scalar("int64"),
        "index": scalar("int64"),
        "task_index": scalar("int64"),
    }
    for cam in CAMERAS:
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": [IMG_H, IMG_W, 3],
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": float(fps),
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }
    return {
        "codebase_version": "v2.0",
        "robot_type": "openarm_v2_bimanual",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": len(CAMERAS),
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": float(fps),
        "splits": {"train": f"0:{train_count}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
        "raw_action_note": (
            "Converted from raw 18-DOF Isaac order to logical 16-DOF order; "
            "passive mimic finger joints raw[15], raw[17] excluded."
        ),
        "raw_to_logical_indices": list(STATE_IDX),
    }


def build_modality():
    block = {
        "left_arm": {"start": 0, "end": 7},
        "left_gripper": {"start": 7, "end": 8},
        "right_arm": {"start": 8, "end": 15},
        "right_gripper": {"start": 15, "end": 16},
    }
    return {
        "state": block,
        "action": {k: dict(v) for k, v in block.items()},
        "video": {cam: {"original_key": f"observation.images.{cam}"} for cam in CAMERAS},
        "annotation": {"human.action.task_description": {"original_key": "task_index"}},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", required=True,
                    help="dir containing episodes/ (raw teleop dataset root)")
    ap.add_argument("--out-dir", required=True, help="output GR00T LeRobot dataset dir")
    ap.add_argument("--fps", type=float, default=30.0, help="output/label fps")
    ap.add_argument("--max-episodes", type=int, default=None,
                    help="convert only the first N episodes (default: all)")
    ap.add_argument("--train-count", type=int, default=None,
                    help="splits.train = 0:train_count (default: all episodes)")
    ap.add_argument("--no-video", action="store_true",
                    help="skip video re-encode (parquet/meta only; for fast validation)")
    args = ap.parse_args()

    raw_root = Path(args.raw_dir)
    episodes_dir = raw_root / "episodes" if (raw_root / "episodes").exists() else raw_root
    out = Path(args.out_dir)
    (out / "meta").mkdir(parents=True, exist_ok=True)

    ep_dirs = sorted(p for p in episodes_dir.glob("episode_*")
                     if p.name.split("_")[-1].isdigit())
    if args.max_episodes is not None:
        ep_dirs = ep_dirs[:args.max_episodes]
    if not ep_dirs:
        raise SystemExit(f"no episodes found under {episodes_dir}")

    tasks_list, task_to_idx = [], {}
    episodes_meta, all_state, all_action, all_ts = [], [], [], []
    frame_idx_all, ep_idx_all, task_idx_all = [], [], []
    global_index = 0

    for out_idx, ep_dir in enumerate(ep_dirs):
        state, action, ts, task = load_episode(ep_dir)
        n = len(state)
        if task not in task_to_idx:
            task_to_idx[task] = len(tasks_list)
            tasks_list.append(task)
        t_idx = task_to_idx[task]

        write_parquet(out / "data" / f"chunk-{CHUNK:03d}" / f"episode_{out_idx:06d}.parquet",
                      state, action, ts, out_idx, t_idx, global_index)

        if not args.no_video:
            for cam in CAMERAS:
                reencode_video(ep_dir / "videos" / f"{cam}.mp4",
                               out / "videos" / f"chunk-{CHUNK:03d}"
                               / f"observation.images.{cam}" / f"episode_{out_idx:06d}.mp4",
                               args.fps, n)

        episodes_meta.append({"episode_index": out_idx, "tasks": [task], "length": n})
        all_state.append(state); all_action.append(action); all_ts.append(ts)
        frame_idx_all.append(np.arange(n)); ep_idx_all.append(np.full(n, out_idx))
        task_idx_all.append(np.full(n, t_idx))
        global_index += n
        print(f"[{out_idx+1}/{len(ep_dirs)}] {ep_dir.name} -> episode_{out_idx:06d} "
              f"({n} frames, task_idx={t_idx})")

    total_frames = global_index
    train_count = args.train_count if args.train_count is not None else len(ep_dirs)

    # meta/info.json
    (out / "meta" / "info.json").write_text(
        json.dumps(build_info(len(ep_dirs), total_frames, train_count, args.fps), indent=4))
    # meta/tasks.jsonl
    with open(out / "meta" / "tasks.jsonl", "w") as f:
        for i, t in enumerate(tasks_list):
            f.write(json.dumps({"task_index": i, "task": t}) + "\n")
    # meta/episodes.jsonl
    with open(out / "meta" / "episodes.jsonl", "w") as f:
        for em in episodes_meta:
            f.write(json.dumps(em) + "\n")
    # meta/modality.json
    (out / "meta" / "modality.json").write_text(json.dumps(build_modality(), indent=2))
    # meta/stats.json
    S = np.concatenate(all_state); A = np.concatenate(all_action)
    TS = np.concatenate(all_ts).reshape(-1, 1)
    FI = np.concatenate(frame_idx_all).reshape(-1, 1)
    EI = np.concatenate(ep_idx_all).reshape(-1, 1)
    IDX = np.arange(total_frames).reshape(-1, 1)
    TI = np.concatenate(task_idx_all).reshape(-1, 1)
    stats = {
        "observation.state": per_dim_stats(S),
        "action": per_dim_stats(A),
        "timestamp": per_dim_stats(TS),
        "frame_index": per_dim_stats(FI),
        "episode_index": per_dim_stats(EI),
        "index": per_dim_stats(IDX),
        "task_index": per_dim_stats(TI),
    }
    (out / "meta" / "stats.json").write_text(json.dumps(stats, indent=4))
    print(f"\nDone: {len(ep_dirs)} episodes, {total_frames} frames -> {out}")


if __name__ == "__main__":
    main()
