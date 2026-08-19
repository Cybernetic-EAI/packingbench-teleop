"""E1 — shadow-mode gate validity (offline, per PREREG_shadow_ablation_r2.md).

Replays the live summon rule over gate scores recorded during --no-teleop
rollouts (gate never acted, so trajectories are gate-unaffected) and scores
the gate as a failure predictor against episode success labels.

Summon rule replayed exactly as SummonGate runs it: windowed score at chunk
boundaries (boundary every EXEC_HORIZON steps), over-counter, summon when the
score exceeds the checkpoint's calibrated threshold on >= patience
consecutive boundaries.

Usage:
  python -m dagger.shadow_gate_analysis \
      --run data/dagger/eval_r0 --run data/dagger/eval_r1 \
      --calib data/dagger/calib_r0 --calib data/dagger/calib_r1 \
      --out data/dagger/e1_gate_validity.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

CONTROL_HZ = 30
EXEC_HORIZON = 25  # SmolVLA n_action_steps after the chunk_size//2 clamp
PATIENCE = 2
N_PERMUTATIONS = 10_000
SEED = 0


def boundary_scores(ep_dir: Path) -> np.ndarray:
    """Per-boundary windowed scores: the recorded per-step score changes only
    at chunk boundaries (steps 0, H, 2H, ... in clean episodes)."""
    scores = np.load(ep_dir / "gate_score.npy")
    return scores[::EXEC_HORIZON]


def first_summon_boundary(bscores: np.ndarray, threshold: float) -> int | None:
    over = 0
    for i, s in enumerate(bscores):
        if np.isfinite(s) and s > threshold:
            over += 1
            if over >= PATIENCE:
                return i
        else:
            over = 0
    return None


def load_episode(ep_dir: Path) -> dict:
    meta = json.loads((ep_dir / "metadata.json").read_text())
    b = boundary_scores(ep_dir)
    return {
        "dir": str(ep_dir),
        "success": bool(meta["success"]),
        "num_frames": int(meta["num_frames"]),
        "checkpoint_id": meta["raas"]["checkpoint_id"],
        "threshold": float(meta["raas"]["gate"]["threshold"]),
        "boundary_scores": b,
    }


def analyze(episodes: list, threshold_of, label: str) -> dict:
    """threshold_of: episode -> threshold to replay with."""
    rows = []
    for ep in episodes:
        fs = first_summon_boundary(ep["boundary_scores"], threshold_of(ep))
        end_s = ep["num_frames"] / CONTROL_HZ
        rows.append(
            {
                "summoned": fs is not None,
                "failure": not ep["success"],
                "warning_s": (
                    end_s - fs * EXEC_HORIZON / CONTROL_HZ if fs is not None else None
                ),
                "episode_s": end_s,
            }
        )

    summoned = [r for r in rows if r["summoned"]]
    failures = [r for r in rows if r["failure"]]
    silent = [r for r in rows if not r["summoned"]]
    succ_hours = sum(r["episode_s"] for r in rows if not r["failure"]) / 3600.0

    precision = (
        sum(r["failure"] for r in summoned) / len(summoned) if summoned else None
    )
    recall = (
        sum(r["summoned"] for r in failures) / len(failures) if failures else None
    )

    # Random-trigger baseline: same number of summoned episodes, assigned
    # uniformly at random — does the gate SELECT failing episodes?
    rng = np.random.default_rng(SEED)
    perm_precisions = []
    n_summon = len(summoned)
    fail_flags = np.array([r["failure"] for r in rows])
    if 0 < n_summon <= len(rows):
        for _ in range(N_PERMUTATIONS):
            pick = rng.choice(len(rows), size=n_summon, replace=False)
            perm_precisions.append(fail_flags[pick].mean())
    perm = np.array(perm_precisions) if perm_precisions else np.array([np.nan])

    return {
        "label": label,
        "episodes": len(rows),
        "failures": len(failures),
        "summoned_episodes": n_summon,
        "precision": precision,
        "recall": recall,
        "false_summons_per_cell_hour_on_successes": (
            sum(1 for r in summoned if not r["failure"]) / succ_hours
            if succ_hours > 0 else None
        ),
        "silent_failure_rate": (
            sum(r["failure"] for r in silent) / len(silent) if silent else None
        ),
        "median_warning_s_on_failures": (
            float(np.median([r["warning_s"] for r in summoned if r["failure"]]))
            if any(r["failure"] for r in summoned) else None
        ),
        "random_trigger_baseline": {
            "n_permutations": N_PERMUTATIONS,
            "precision_mean": float(np.nanmean(perm)),
            "precision_p95": float(np.nanpercentile(perm, 95)),
            "empirical_precision_percentile": (
                float((perm < precision).mean() * 100) if precision is not None else None
            ),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="shadow (--no-teleop) rollout dir, repeatable")
    ap.add_argument("--calib", action="append", default=[],
                    help="calibration rollout dir (for the pooled fixed-threshold baseline)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    episodes = []
    for run in args.run:
        for ep_dir in sorted(Path(run).glob("episodes/episode_*")):
            episodes.append(load_episode(ep_dir))

    report = {
        "prereg": "dagger/PREREG_shadow_ablation_r2.md",
        "exec_horizon": EXEC_HORIZON,
        "patience": PATIENCE,
        "runs": args.run,
        "per_checkpoint": {},
    }

    # Pooled + per-checkpoint, each replayed with its own calibrated threshold.
    report["pooled_calibrated"] = analyze(
        episodes, lambda ep: ep["threshold"], "pooled, per-checkpoint thresholds"
    )
    for ckpt in sorted({ep["checkpoint_id"] for ep in episodes}):
        subset = [ep for ep in episodes if ep["checkpoint_id"] == ckpt]
        report["per_checkpoint"][ckpt] = analyze(
            subset, lambda ep: ep["threshold"], ckpt
        )

    # Fixed-global-threshold baseline: pooled q95 over calib boundary scores.
    if args.calib:
        calib_scores = []
        for calib in args.calib:
            for ep_dir in sorted(Path(calib).glob("episodes/episode_*")):
                calib_scores.extend(
                    s for s in boundary_scores(ep_dir) if np.isfinite(s)
                )
        pooled_q95 = float(np.quantile(np.array(calib_scores), 0.95))
        report["fixed_global_threshold"] = {
            "value": pooled_q95,
            "n_calib_scores": len(calib_scores),
            **analyze(episodes, lambda ep: pooled_q95, "pooled fixed q95"),
        }

    # Prereg decision rule.
    pooled = report["pooled_calibrated"]
    rt = pooled["random_trigger_baseline"]
    report["decision"] = {
        "rule": "precision > random-trigger p95 AND recall >= 0.5 (pooled)",
        "informative": bool(
            pooled["precision"] is not None
            and pooled["precision"] > rt["precision_p95"]
            and pooled["recall"] is not None
            and pooled["recall"] >= 0.5
        ),
    }

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
