"""Uncertainty gate: windowed STAC-MMD over the policy's own chunk samples.

Ported from the Cybernetic backend (app/dagger/gate.py + app/diagnostics/stac.py)
with the field semantics from the RaaS design doc: the gate only SUMMONS —
control returns to the policy exclusively via explicit operator release.
"""
import json
import logging
from collections import deque
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

POLICY = "policy"
OPERATOR = "operator"


# ── STAC MMD (Agia et al., CoRL 2024) ─────────────────────────────────────


def _pairwise_sq_dists(x, y):
    x_sq = np.sum(x ** 2, axis=1, keepdims=True)
    y_sq = np.sum(y ** 2, axis=1, keepdims=True)
    return np.maximum(0.0, x_sq + y_sq.T - 2 * (x @ y.T))


def compute_mmd_rbf(x, y, gamma=None):
    if len(x) < 2 or len(y) < 2:
        return 0.0
    if gamma is None:
        combined = np.vstack([x, y])
        dists = _pairwise_sq_dists(combined, combined)
        positive = dists[dists > 0]
        median = np.median(positive) if positive.size else 1.0
        gamma = 1.0 / (2.0 * max(median, 1e-10))
    k_xx = np.exp(-gamma * _pairwise_sq_dists(x, x))
    k_yy = np.exp(-gamma * _pairwise_sq_dists(y, y))
    k_xy = np.exp(-gamma * _pairwise_sq_dists(x, y))
    return max(0.0, float(k_xx.mean() + k_yy.mean() - 2 * k_xy.mean()))


def chunk_overlap_mmd(prev_chunks, curr_chunks, exec_horizon):
    """MMD between the overlapping region of consecutive chunk sample sets.
    chunks: (n_samples, horizon, action_dim)."""
    horizon = curr_chunks.shape[1]
    overlap = horizon - exec_horizon
    if overlap <= 0:
        return 0.0
    prev_flat = prev_chunks[:, exec_horizon:horizon].reshape(prev_chunks.shape[0], -1)
    curr_flat = curr_chunks[:, :overlap].reshape(curr_chunks.shape[0], -1)
    return compute_mmd_rbf(prev_flat, curr_flat)


# ── gate ──────────────────────────────────────────────────────────────────


class SummonGate:
    """Score chunk-sample disagreement; summon the operator past threshold.

    No auto-handback: release() is called by the rollout loop when the
    operator explicitly gives control back.
    """

    def __init__(self, *, exec_horizon, threshold=None, window=5, patience=2,
                 calibrating=False):
        self.exec_horizon = int(exec_horizon)
        self.threshold = threshold
        self.window = int(window)
        self.patience = int(patience)
        self.calibrating = bool(calibrating)

        self.controller = POLICY
        self.summoned = False  # summon pending, operator not yet in control
        self.last_score = None
        self._recent = deque(maxlen=self.window)
        self._prev_chunks = None
        self._over = 0
        self.summons = 0
        self.scores_this_episode = []

    def observe_chunks(self, chunks):
        """Feed a fresh (n_samples, horizon, action_dim) sample set; returns
        the windowed score and whether the gate wants to summon now."""
        chunks = np.asarray(chunks)
        if self._prev_chunks is not None and self._prev_chunks.shape == chunks.shape:
            d = chunk_overlap_mmd(self._prev_chunks, chunks, self.exec_horizon)
        else:
            d = 0.0
        self._prev_chunks = chunks
        self._recent.append(float(d))
        score = float(sum(self._recent))
        self.last_score = score
        self.scores_this_episode.append(score)

        summon = False
        if (not self.calibrating and self.controller == POLICY and not self.summoned
                and self.threshold is not None and score > self.threshold):
            self._over += 1
            if self._over >= self.patience:
                summon = True
        else:
            self._over = 0
        return score, summon

    def summon(self):
        """Queue a summon: the cell stops and holds, but the POLICY still owns
        control until the operator explicitly takes it (take())."""
        if not self.summoned and self.controller == POLICY:
            self.summoned = True
            self.summons += 1
            logger.info("[gate] SUMMON (score=%s > gamma=%s)", self.last_score, self.threshold)

    def take(self):
        """Operator takes control (answering a summon, or preemptively)."""
        self.controller = OPERATOR
        self.summoned = False

    def release(self):
        self.controller = POLICY
        self.summoned = False
        self._over = 0
        self._prev_chunks = None
        self._recent.clear()

    def finish_episode(self):
        scores = self.scores_this_episode
        self.scores_this_episode = []
        self._prev_chunks = None
        self._recent.clear()
        self._over = 0
        self.controller = POLICY
        self.summoned = False
        return scores


# ── calibration files ─────────────────────────────────────────────────────


def save_calibration(checkpoint_dir, *, scores, quantile=0.95, window, extra=None):
    scores = np.asarray(scores, dtype=np.float64)
    calib = {
        "calibration_id": f"cal-{abs(hash(scores.tobytes())) % 10**10:010d}",
        "threshold": float(np.quantile(scores, quantile)),
        "handback_threshold": float(np.quantile(scores, 0.5)),
        "quantile": quantile,
        "window": window,
        "n_scores": int(scores.size),
        **(extra or {}),
    }
    path = Path(checkpoint_dir) / "gate_calibration.json"
    path.write_text(json.dumps(calib, indent=2))
    logger.info("[gate] calibration saved: %s", calib)
    return calib


def load_calibration(checkpoint_dir):
    path = Path(checkpoint_dir) / "gate_calibration.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())
