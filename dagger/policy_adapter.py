"""SmolVLA inference adapter: obs packing, chunk queue, N-sample gate scoring.

Loads a lerobot 0.6.0 SmolVLA checkpoint plus its pre/post processor pipelines.
Actions are 16-dim logical joint targets (same order as training data).
"""
import logging
from collections import deque

import numpy as np
import torch

from . import PROMPT

logger = logging.getLogger(__name__)

# Dataset camera-key names for each MuJoCo camera. Generic names on purpose:
# lerobot/smolvla_base was pretrained with observation.images.camera{1,2,3},
# and keeping a subset of those names lets us finetune from it with no
# rename_map and roll out with camera3 simply absent (SmolVLA masks it).
CAM_KEY = {"camera_ceiling": "camera1", "camera_head_right": "camera2"}


class SmolVLAAdapter:
    def __init__(self, checkpoint_dir, *, n_action_steps=None, device="cuda", task=PROMPT):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self.device = device
        self.task = task
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint_dir)
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=self.policy.config, pretrained_path=str(checkpoint_dir)
        )
        cfg = self.policy.config
        self.chunk_size = int(getattr(cfg, "chunk_size", 50))
        self.n_action_steps = int(n_action_steps or getattr(cfg, "n_action_steps", 50))
        # STAC needs overlap between consecutive chunks: with SmolVLA's default
        # n_action_steps == chunk_size the overlap is zero and every gate score
        # degenerates to 0 (calibration then yields gamma=0). Cap execution at
        # half the chunk so each re-plan overlaps the previous one.
        self.n_action_steps = min(self.n_action_steps, self.chunk_size // 2)
        self._queue = deque()

        # sanity: every camera we feed must be one the checkpoint knows about
        # (checkpoint may know MORE — SmolVLA masks absent cameras)
        img_features = [k for k in cfg.input_features if "image" in k]
        ours = {f"observation.images.{v}" for v in CAM_KEY.values()}
        unknown = ours - set(img_features)
        if unknown:
            raise RuntimeError(
                f"we feed {sorted(ours)} but checkpoint only knows {img_features} — "
                "train/rollout camera mismatch"
            )
        logger.info("[policy] loaded %s (chunk=%d, exec=%d, imgs=%s)",
                    checkpoint_dir, self.chunk_size, self.n_action_steps, img_features)

    # ── obs → batch ──────────────────────────────────────────────────

    def _batch(self, obs, repeat=1):
        state = torch.from_numpy(np.asarray(obs["state"], dtype=np.float32))
        batch = {"observation.state": state.unsqueeze(0).repeat(repeat, 1)}
        for cam, frame in obs["images"].items():
            key = CAM_KEY.get(cam)
            if key is None:
                continue
            img = torch.from_numpy(np.ascontiguousarray(frame))  # HWC uint8
            img = img.permute(2, 0, 1).float() / 255.0           # CHW float
            batch[f"observation.images.{key}"] = img.unsqueeze(0).repeat(repeat, 1, 1, 1)
        batch["task"] = [self.task] * repeat
        return batch

    # ── acting ───────────────────────────────────────────────────────

    @torch.no_grad()
    def _predict_chunk(self, obs, noise=None, repeat=1):
        batch = self.pre(self._batch(obs, repeat=repeat))
        actions = self.policy.predict_action_chunk(batch, noise=noise)
        # postprocessor un-normalizes actions (expects (B, ...) action tensors)
        out = []
        for b in range(actions.shape[0]):
            chunk = self.post(actions[b])  # (horizon, action_dim)
            out.append(chunk.detach().cpu().numpy())
        return np.stack(out)

    def act(self, obs):
        """Next 16-dim action; refills the internal queue at chunk boundaries.
        Returns (action, chunk_boundary: bool)."""
        boundary = False
        if not self._queue:
            chunk = self._predict_chunk(obs)[0]
            for a in chunk[: self.n_action_steps]:
                self._queue.append(np.asarray(a, dtype=np.float64))
            boundary = True
        return self._queue.popleft(), boundary

    def act_and_score(self, obs, n_samples=10):
        """Like act(), but at chunk boundaries the N gate samples and the
        executed chunk come from ONE batched forward: chunks[0] is executed
        (an equally valid draw) and the full sample set feeds the gate —
        instead of a separate 1-sample forward followed by an N-sample one.
        Returns (action, boundary, chunks | None)."""
        chunks = None
        boundary = False
        if not self._queue:
            chunks = self.sample_chunks(obs, n_samples=n_samples)
            for a in chunks[0][: self.n_action_steps]:
                self._queue.append(np.asarray(a, dtype=np.float64))
            boundary = True
        return self._queue.popleft(), boundary, chunks

    def sample_chunks(self, obs, n_samples=10):
        """N diverse chunks in one batched forward (distinct flow-matching noise).
        Noise lives in the model's PADDED action space (max_action_dim=32)."""
        noise_dim = int(getattr(self.policy.config, "max_action_dim", 32))
        noise = torch.randn(n_samples, self.chunk_size, noise_dim, device=self.device)
        return self._predict_chunk(obs, noise=noise, repeat=n_samples)

    def reset(self):
        self._queue.clear()
        self.policy.reset()
