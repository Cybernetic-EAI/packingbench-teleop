"""Raw episode recorder with the RaaS Phase A schema.

Layout mirrors the Isaac teleop recorder (episodes/episode_%06d/ with per-key
.npy files, videos/<cam>.mp4, metadata.json) plus the Phase A additions:

per-step arrays:
    control_owner  uint8   0=policy 1=operator
    gate_score     float32 windowed gate score (NaN when not computed)
metadata.json:
    raas: {site_id, cell_id, task_id, checkpoint_id,
           gate: {threshold, handback_threshold, calibration_id}}
    interventions: [{start_frame, end_frame, reason_code}]
    episode_kind: clean | intervened | teleop_demo
    success, object_pose_init, num_frames, task

The GR00T converter only reads joint_pos / target_joint_pos / timestamp /
metadata.task, so these additions are backwards compatible.
"""
import json
import logging
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class EpisodeRecorder:
    def __init__(self, run_dir, *, fps, task, raas_meta, cameras):
        self.run_dir = Path(run_dir)
        self.episodes_dir = self.run_dir / "episodes"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.task = task
        self.raas_meta = dict(raas_meta)
        self.cameras = tuple(cameras)
        self.episodes_written = 0
        self._ep_index = self._next_index()
        self._reset()
        self._write_run_meta()

    def _next_index(self):
        existing = sorted(self.episodes_dir.glob("episode_*"))
        return int(existing[-1].name.split("_")[-1]) + 1 if existing else 0

    def _reset(self):
        self._active = False
        self._buf = {k: [] for k in (
            "timestamp", "frame_counter", "joint_pos", "target_joint_pos",
            "control_owner", "gate_score",
        )}
        self._frames = {cam: None for cam in self.cameras}
        self._writers = {}
        self._vid_counts = {}
        self._interventions = []
        self._open_intervention = None
        self._meta_extra = {}

    # ── episode lifecycle ────────────────────────────────────────────

    def start_episode(self, *, episode_kind, object_pose_init=None):
        self._reset()
        self._active = True
        self._ep_dir = self.episodes_dir / f"episode_{self._ep_index:06d}"
        (self._ep_dir / "videos").mkdir(parents=True, exist_ok=True)
        self._meta_extra = {
            "episode_kind": episode_kind,
            "object_pose_init": None if object_pose_init is None else list(map(float, object_pose_init)),
        }

    def record_step(self, *, state16, target16, images, control_owner, gate_score=None):
        if not self._active:
            return
        # Videos first: if any camera frame cannot be written, drop the whole
        # row — arrays and mp4s must never silently desync (convert_v3 pairs
        # them by raw index).
        for cam in self.cameras:
            frame = images.get(cam)
            if frame is None:
                logger.warning("missing frame for %s — dropping row", cam)
                return
            if cam not in self._writers:
                w = self._open_writer(cam, frame)
                if w is None:
                    logger.warning("no video writer for %s — dropping row", cam)
                    return
                self._writers[cam] = w
                self._vid_counts[cam] = 0
        for cam in self.cameras:
            try:
                self._writers[cam].append_data(images[cam])
                self._vid_counts[cam] += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning("frame append failed for %s (%s) — episode will be "
                               "truncated to the consistent prefix", cam, exc)
                return
        n = len(self._buf["timestamp"])
        self._buf["timestamp"].append(time.time())
        self._buf["frame_counter"].append(n)
        self._buf["joint_pos"].append(np.asarray(state16, dtype=np.float32).copy())
        self._buf["target_joint_pos"].append(np.asarray(target16, dtype=np.float32).copy())
        self._buf["control_owner"].append(1 if control_owner == "operator" else 0)
        self._buf["gate_score"].append(float("nan") if gate_score is None else float(gate_score))

    def begin_intervention(self):
        if self._open_intervention is None:
            self._open_intervention = {"start_frame": len(self._buf["timestamp"])}

    def end_intervention(self, reason_code):
        if self._open_intervention is not None:
            self._open_intervention["end_frame"] = len(self._buf["timestamp"])
            self._open_intervention["reason_code"] = reason_code
            self._interventions.append(self._open_intervention)
            self._open_intervention = None

    def save_episode(self, *, success):
        if not self._active:
            return None
        if self._open_intervention is not None:  # episode ended mid-takeover
            self.end_intervention("operator_precaution")
        for w in self._writers.values():
            try:
                w.close()
            except Exception:
                pass
        n = len(self._buf["timestamp"])
        if self._vid_counts:
            n_vid = min(self._vid_counts.values())
            if n_vid != n:
                logger.warning("array rows (%d) != video frames (%d): truncating to %d",
                               n, n_vid, min(n, n_vid))
                n = min(n, n_vid)
        if n == 0:
            self._active = False
            return None
        ep = self._ep_dir
        np.save(ep / "timestamp.npy", np.asarray(self._buf["timestamp"][:n], dtype=np.float64))
        np.save(ep / "frame_counter.npy", np.asarray(self._buf["frame_counter"][:n], dtype=np.int64))
        np.save(ep / "joint_pos.npy", np.stack(self._buf["joint_pos"][:n]))
        np.save(ep / "target_joint_pos.npy", np.stack(self._buf["target_joint_pos"][:n]))
        np.save(ep / "control_owner.npy", np.asarray(self._buf["control_owner"][:n], dtype=np.uint8))
        np.save(ep / "gate_score.npy", np.asarray(self._buf["gate_score"][:n], dtype=np.float32))
        meta = {
            "task": self.task,
            "num_frames": n,
            "fps": self.fps,
            "success": bool(success),
            "raas": self.raas_meta,
            "interventions": self._interventions,
            **self._meta_extra,
        }
        (ep / "metadata.json").write_text(json.dumps(meta, indent=2))
        self.episodes_written += 1
        self._ep_index += 1
        self._active = False
        self._write_run_meta()
        logger.info("saved %s (%d frames, %d interventions, success=%s)",
                    ep.name, n, len(self._interventions), success)
        return ep

    def discard_episode(self):
        if not self._active:
            return
        for w in self._writers.values():
            try:
                w.close()
            except Exception:
                pass
        import shutil
        shutil.rmtree(self._ep_dir, ignore_errors=True)
        self._active = False

    # ── helpers ──────────────────────────────────────────────────────

    def _open_writer(self, cam, frame):
        try:
            import imageio.v2 as imageio
            return imageio.get_writer(
                str(self._ep_dir / "videos" / f"{cam}.mp4"),
                fps=self.fps, codec="libx264", quality=None,
                output_params=["-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
                macro_block_size=1,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("cannot open video writer for %s: %s", cam, exc)
            return None

    def _write_run_meta(self):
        meta = {
            "format": "dagger_raas_v1",
            "fps": self.fps,
            "task": self.task,
            "cameras": list(self.cameras),
            "episodes": self._ep_index,
            "raas": self.raas_meta,
        }
        (self.run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
