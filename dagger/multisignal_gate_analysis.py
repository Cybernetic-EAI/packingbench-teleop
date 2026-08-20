"""E4 — multi-signal shadow gate (offline, per PREREG_multisignal_gate_e4.md).

Adds two kinematic signals (stall, tracking error) to the E1 disagreement
summon rule and replays the OR-combined gate over the five gate-untouched
eval runs. Thresholds for the kinematic signals come only from SUCCESSFUL
calibration episodes (pooled across checkpoints); the disagreement threshold
is each episode's recorded per-checkpoint calibration, exactly as in E1.

Usage:
  python -m dagger.multisignal_gate_analysis --out data/dagger/e4_multisignal_gate.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

CONTROL_HZ = 30
H = 25  # EXEC_HORIZON, boundary grid as in E1
N_PERMUTATIONS = 10_000
SEED = 0

STALL_Q = 0.01   # fire when boundary motion < this quantile of calib-success
TRACK_Q = 0.99   # fire when boundary tracking error > this quantile
PATIENCE = {"disagree": 2, "stall": 3, "track": 3}

CALIB_RUNS = ["calib_r0", "calib_r1", "calib_ablA", "calib_ablB", "calib_r2"]
EVAL_RUNS = ["eval_r0", "eval_r1", "eval_ablA", "eval_ablB", "eval_r2"]


def kinematic_boundaries(ep_dir: Path):
    """(motion_b, track_b) per boundary; NaN at boundary 0 (no history)."""
    jp = np.load(ep_dir / "joint_pos.npy")
    tp = np.load(ep_dir / "target_joint_pos.npy")
    step = np.linalg.norm(np.diff(jp, axis=0), axis=1)
    err = np.linalg.norm(tp - jp, axis=1)
    n_b = len(np.load(ep_dir / "gate_score.npy")[::H])
    motion = np.full(n_b, np.nan)
    track = np.full(n_b, np.nan)
    for b in range(1, n_b):
        t = b * H
        motion[b] = step[t - H:t].mean()  # step[i] = ||jp[i+1]-jp[i]|| covers [t-H, t)
        track[b] = err[t - H:t].mean()
    return motion, track


def calibrate_kinematics() -> dict:
    motions, tracks, n_eps = [], [], 0
    for run in CALIB_RUNS:
        for ep_dir in sorted((Path("data/dagger") / run).glob("episodes/episode_*")):
            meta = json.loads((ep_dir / "metadata.json").read_text())
            if not meta["success"]:
                continue
            n_eps += 1
            m, t = kinematic_boundaries(ep_dir)
            motions.extend(m[np.isfinite(m)])
            tracks.extend(t[np.isfinite(t)])
    return {
        "n_success_calib_episodes": n_eps,
        "n_boundaries": len(motions),
        "stall_thr": float(np.quantile(np.array(motions), STALL_Q)),
        "track_thr": float(np.quantile(np.array(tracks), TRACK_Q)),
    }


def load_episode(ep_dir: Path) -> dict:
    meta = json.loads((ep_dir / "metadata.json").read_text())
    scores = np.load(ep_dir / "gate_score.npy")[::H]
    motion, track = kinematic_boundaries(ep_dir)
    return {
        "dir": str(ep_dir),
        "success": bool(meta["success"]),
        "num_frames": int(meta["num_frames"]),
        "checkpoint_id": meta["raas"]["checkpoint_id"],
        "disagree_thr": float(meta["raas"]["gate"]["threshold"]),
        "disagree": scores,
        "motion": motion,
        "track": track,
    }


def first_summon(ep: dict, use: tuple, stall_thr: float, track_thr: float):
    """Boundary index of first summon under the OR rule, and which signal fired."""
    over = {name: (
        np.isfinite(ep["disagree"]) & (ep["disagree"] > ep["disagree_thr"])
        if name == "disagree"
        else np.isfinite(ep["motion"]) & (ep["motion"] < stall_thr)
        if name == "stall"
        else np.isfinite(ep["track"]) & (ep["track"] > track_thr)
    ) for name in use}
    counters = {name: 0 for name in use}
    n_b = len(ep["disagree"])
    for b in range(n_b):
        for name in use:
            counters[name] = counters[name] + 1 if over[name][b] else 0
            if counters[name] >= PATIENCE[name]:
                return b, name
    return None, None


def analyze(episodes, use, stall_thr, track_thr, label):
    rows = []
    for ep in episodes:
        b, sig = first_summon(ep, use, stall_thr, track_thr)
        end_s = ep["num_frames"] / CONTROL_HZ
        rows.append({
            "summoned": b is not None,
            "signal": sig,
            "failure": not ep["success"],
            "warning_s": end_s - b * H / CONTROL_HZ if b is not None else None,
            "episode_s": end_s,
        })
    summoned = [r for r in rows if r["summoned"]]
    failures = [r for r in rows if r["failure"]]
    succ_hours = sum(r["episode_s"] for r in rows if not r["failure"]) / 3600.0
    precision = (sum(r["failure"] for r in summoned) / len(summoned)
                 if summoned else None)
    recall = (sum(r["summoned"] for r in failures) / len(failures)
              if failures else None)

    rng = np.random.default_rng(SEED)
    fail_flags = np.array([r["failure"] for r in rows])
    perm = []
    if 0 < len(summoned) <= len(rows):
        for _ in range(N_PERMUTATIONS):
            pick = rng.choice(len(rows), size=len(summoned), replace=False)
            perm.append(fail_flags[pick].mean())
    perm = np.array(perm) if perm else np.array([np.nan])

    fired_by = {}
    for r in summoned:
        fired_by[r["signal"]] = fired_by.get(r["signal"], 0) + 1
    return {
        "label": label,
        "episodes": len(rows),
        "failures": len(failures),
        "summoned_episodes": len(summoned),
        "first_signal_counts": fired_by,
        "precision": precision,
        "recall": recall,
        "false_summons_per_cell_hour_on_successes": (
            sum(1 for r in summoned if not r["failure"]) / succ_hours
            if succ_hours > 0 else None),
        "median_warning_s_on_failures": (
            float(np.median([r["warning_s"] for r in summoned if r["failure"]]))
            if any(r["failure"] for r in summoned) else None),
        "random_trigger_baseline": {
            "n_permutations": N_PERMUTATIONS,
            "precision_mean": float(np.nanmean(perm)),
            "precision_p95": float(np.nanpercentile(perm, 95)),
            "empirical_precision_percentile": (
                float((perm < precision).mean() * 100)
                if precision is not None else None),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    calib = calibrate_kinematics()
    stall_thr, track_thr = calib["stall_thr"], calib["track_thr"]

    episodes = []
    for run in EVAL_RUNS:
        for ep_dir in sorted((Path("data/dagger") / run).glob("episodes/episode_*")):
            episodes.append(load_episode(ep_dir))

    combined = analyze(episodes, ("disagree", "stall", "track"),
                       stall_thr, track_thr, "multi-signal (OR)")
    disagree_only = analyze(episodes, ("disagree",),
                            stall_thr, track_thr, "disagreement only (E1 rule)")

    report = {
        "prereg": "dagger/PREREG_multisignal_gate_e4.md",
        "exec_horizon": H,
        "patience": PATIENCE,
        "eval_runs": EVAL_RUNS,
        "calibration": calib,
        "combined": combined,
        "disagree_only": disagree_only,
        "per_signal_alone": {
            name: analyze(episodes, (name,), stall_thr, track_thr, f"{name} alone")
            for name in ("stall", "track")
        },
        "per_run": {
            run: analyze([e for e in episodes if f"/{run}/" in e["dir"]],
                         ("disagree", "stall", "track"),
                         stall_thr, track_thr, run)
            for run in EVAL_RUNS
        },
    }

    rt = combined["random_trigger_baseline"]
    primary = (combined["precision"] is not None
               and combined["precision"] > rt["precision_p95"]
               and combined["recall"] is not None
               and combined["recall"] >= 0.5)
    recall_gain = (combined["recall"] or 0) - (disagree_only["recall"] or 0)
    secondary = (recall_gain >= 0.15
                 and combined["precision"] is not None
                 and combined["precision"] > rt["precision_p95"])
    report["decision"] = {
        "primary_rule": "precision > random p95 AND recall >= 0.5",
        "primary_informative": bool(primary),
        "secondary_rule": ("recall gain >= 0.15 over disagreement-only "
                           "AND precision > random p95"),
        "recall_gain_abs": recall_gain,
        "secondary_recall_bought": bool(secondary),
    }

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
