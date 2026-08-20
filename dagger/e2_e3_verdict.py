"""E2/E3 verdicts per PREREG_shadow_ablation_r2.md (run after run_e2_e3_closeout.sh).

Maps eval episodes back to their fixed grid poses (rollout assigns pose
poses[ep % 12] in order), splits the 12-pose grid into held-out
(puck_y < -0.055, 6 poses) and in-band (6 poses), and applies the
preregistered decision rules.

Usage: python -m dagger.e2_e3_verdict --out data/dagger/e2_e3_verdict.json
"""
import argparse
import json
from pathlib import Path

# Strict held-out COLLECTION band edge (corrections/demos were gathered at
# y in [-0.16, -0.08]) — 5 grid poses fall below it. The prereg described the
# grid as "6 held-out, 6 in-band", which is not how the fixed grid is actually
# laid out (it spans -0.16..+0.03 continuously); disclosed in the output, and
# the midpoint split is reported as a robustness check.
HELD_OUT_Y = -0.08
MIDPOINT_Y = -0.055

EVALS = {
    "r0": "data/dagger/eval_r0",
    "r1": "data/dagger/eval_r1",
    "ablA_corrections": "data/dagger/eval_ablA",
    "ablB_clean": "data/dagger/eval_ablB",
    "r2": "data/dagger/eval_r2",
}


def per_band(run_dir: Path, poses: list) -> dict:
    rows = []
    for i, ep_dir in enumerate(sorted(run_dir.glob("episodes/episode_*"))):
        meta = json.loads((ep_dir / "metadata.json").read_text())
        pose = poses[i % len(poses)]
        # sanity: recorded init pose must match the assigned grid pose
        rec = meta.get("object_pose_init") or [None, None]
        assert rec[1] is None or abs(rec[1] - pose["puck_y"]) < 1e-6, (
            f"{ep_dir}: pose mapping broken ({rec[1]} vs {pose['puck_y']})"
        )
        rows.append({"y": pose["puck_y"], "success": bool(meta["success"])})
    held = [r for r in rows if r["y"] < HELD_OUT_Y]
    inb = [r for r in rows if r["y"] >= HELD_OUT_Y]
    lower = [r for r in rows if r["y"] < MIDPOINT_Y]
    return {
        "episodes": len(rows),
        "success_total": sum(r["success"] for r in rows),
        "held_out": {"n": len(held), "success": sum(r["success"] for r in held)},
        "in_band": {"n": len(inb), "success": sum(r["success"] for r in inb)},
        "lower_half": {"n": len(lower), "success": sum(r["success"] for r in lower)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    poses = json.loads(Path("data/dagger/eval_poses.json").read_text())
    results = {name: per_band(Path(d), poses) for name, d in EVALS.items()}

    corr = results["ablA_corrections"]
    clean = results["ablB_clean"]
    r1, r2 = results["r1"], results["r2"]

    verdict = {
        "prereg": "dagger/PREREG_shadow_ablation_r2.md",
        "per_run": results,
        "grid_note": (
            "prereg described the grid as 6 held-out / 6 in-band; the fixed grid "
            "actually spans y=-0.16..+0.03 continuously with 5 poses inside the "
            "strict collection band (y<-0.08). Primary readout uses the strict "
            "band; the midpoint split (7/5) is reported as a robustness check."
        ),
        "E2": {
            "primary_readout": "strict held-out-band success (5 poses, y<-0.08)",
            "corrections_held_out": f'{corr["held_out"]["success"]}/{corr["held_out"]["n"]}',
            "clean_held_out": f'{clean["held_out"]["success"]}/{clean["held_out"]["n"]}',
            "robustness_lower_half": {
                "corrections": f'{corr["lower_half"]["success"]}/{corr["lower_half"]["n"]}',
                "clean": f'{clean["lower_half"]["success"]}/{clean["lower_half"]["n"]}',
            },
            "corrections_all": f'{corr["success_total"]}/{corr["episodes"]}',
            "clean_all": f'{clean["success_total"]}/{clean["episodes"]}',
            "frames_added": {"corrections": 2265, "clean": 2272},
            "corr_wins_primary": corr["held_out"]["success"] > clean["held_out"]["success"],
            "tie_primary": corr["held_out"]["success"] == clean["held_out"]["success"],
            "caveat": "a-e2-2: CLEAN used the fixed (more competent) expert — bias against CORR",
        },
        "E3": {
            "curve_success_rate": {
                "r0": f'{results["r0"]["success_total"]}/{results["r0"]["episodes"]}',
                "r1": f'{r1["success_total"]}/{r1["episodes"]}',
                "r2": f'{r2["success_total"]}/{r2["episodes"]}',
            },
            "no_regression_rule": "r2 in-band >= r1 in-band - 1",
            "r1_in_band": f'{r1["in_band"]["success"]}/{r1["in_band"]["n"]}',
            "r2_in_band": f'{r2["in_band"]["success"]}/{r2["in_band"]["n"]}',
            "no_regression_pass": r2["in_band"]["success"] >= r1["in_band"]["success"] - 1,
            "intervention_pressure": {
                "round1_human": "8 interventions / 12 held-out episodes (on record)",
                "round2_scripted": "9 interventions (6 policy_error) / 42 held-out episodes (batches A+B)",
            },
        },
    }
    Path(args.out).write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
