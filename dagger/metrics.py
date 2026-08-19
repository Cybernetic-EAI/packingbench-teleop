"""RaaS loop metrics across one or more raw runs.

Reports, per run and overall:
  - interventions per cell-hour, split by (triaged) reason code
  - mean/median takeover duration
  - gate precision: gate-preceded interventions triaged policy_error / all
    gate-preceded interventions
  - recall proxy: failed episodes with NO gate flag in the final RECALL_S
    seconds before failure / all failed episodes (the confidently-wrong count)
  - success rate

Usage:  python -m dagger.metrics --raw data/dagger/round1 [--raw ...] [--json out.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import REASON_CODES

RECALL_S = 3.0


def analyze_run(run_dir):
    run_dir = Path(run_dir)
    fps = 30
    episodes = []
    for ep_dir in sorted((run_dir / "episodes").glob("episode_*")):
        if not (ep_dir / "metadata.json").exists():
            continue
        meta = json.loads((ep_dir / "metadata.json").read_text())
        fps = meta.get("fps", 30)
        triage = None
        tp = ep_dir / "triage.json"
        if tp.exists():
            triage = {(iv["start_frame"], iv["end_frame"]): iv
                      for iv in json.loads(tp.read_text())["interventions"]}
        gate_score = np.load(ep_dir / "gate_score.npy") if (ep_dir / "gate_score.npy").exists() else None
        gate_meta = (meta.get("raas") or {}).get("gate") or {}
        episodes.append({
            "dir": ep_dir, "meta": meta, "triage": triage,
            "gate_score": gate_score, "threshold": gate_meta.get("threshold"),
        })

    total_hours = sum(e["meta"]["num_frames"] for e in episodes) / fps / 3600.0
    by_reason = {c: 0 for c in REASON_CODES}
    durations = []
    gate_preceded, gate_preceded_pe = 0, 0
    failures, silent_failures = 0, 0

    for e in episodes:
        meta, thr, scores = e["meta"], e["threshold"], e["gate_score"]
        for iv in meta.get("interventions", []):
            s, ent = iv["start_frame"], iv["end_frame"]
            code = iv.get("reason_code", "operator_precaution")
            if e["triage"] and (s, ent) in e["triage"]:
                code = e["triage"][(s, ent)]["reason_code"]
            by_reason[code] = by_reason.get(code, 0) + 1
            durations.append((ent - s) / fps)
            # was this intervention preceded by a gate flag?
            if thr is not None and scores is not None:
                look = scores[max(0, s - int(RECALL_S * fps)):s + 1]
                if np.any(look[np.isfinite(look)] > thr):
                    gate_preceded += 1
                    gate_preceded_pe += code == "policy_error"
        if meta.get("episode_kind") in ("clean", "intervened") and not meta.get("success"):
            failures += 1
            if thr is not None and scores is not None:
                tail = scores[-int(RECALL_S * fps):]
                if not np.any(tail[np.isfinite(tail)] > thr):
                    silent_failures += 1

    n_interventions = sum(by_reason.values())
    rollouts = [e for e in episodes if e["meta"].get("episode_kind") in ("clean", "intervened")]
    return {
        "run": str(run_dir),
        "episodes": len(episodes),
        "rollout_episodes": len(rollouts),
        "cell_hours": round(total_hours, 4),
        "success_rate": (
            round(sum(bool(e["meta"].get("success")) for e in rollouts) / len(rollouts), 3)
            if rollouts else None
        ),
        "interventions": n_interventions,
        "interventions_per_cell_hour": round(n_interventions / total_hours, 2) if total_hours else None,
        "interventions_by_reason": by_reason,
        "takeover_duration_s": {
            "mean": round(float(np.mean(durations)), 2) if durations else None,
            "median": round(float(np.median(durations)), 2) if durations else None,
        },
        "gate_precision": round(gate_preceded_pe / gate_preceded, 3) if gate_preceded else None,
        "gate_recall_proxy": (
            round(1.0 - silent_failures / failures, 3) if failures else None
        ),
        "silent_failures": silent_failures,
        "failures": failures,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", action="append", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    reports = [analyze_run(r) for r in args.raw]
    for rep in reports:
        print(f"\n═══ {rep['run']} ═══")
        for k, v in rep.items():
            if k != "run":
                print(f"  {k:28} {v}")
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=2))
        print(f"\n[metrics] written to {args.json}")


if __name__ == "__main__":
    main()
