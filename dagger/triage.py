"""Batch triage of interventions before aggregation.

Walks intervened episodes in a raw run, shows each intervention (video path +
frame range + operator's at-handback reason code), and asks the reviewer to
confirm or change it. Writes triage.json per episode:

  {"reviewed": true,
   "interventions": [{"start_frame": s, "end_frame": e,
                      "reason_code": "...", "train_eligible": bool}]}

Only policy_error interventions become training data (convert_v3 enforces it;
train_eligible lets a reviewer veto a policy_error segment that is unusable).

Usage:  python -m dagger.triage --raw data/dagger/round1 [--auto-accept]
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

from . import REASON_CODES


def review_episode(ep_dir, auto_accept):
    meta = json.loads((ep_dir / "metadata.json").read_text())
    interventions = meta.get("interventions", [])
    if not interventions:
        return None
    print(f"\n── {ep_dir.name}: {len(interventions)} intervention(s), "
          f"success={meta.get('success')} ──")
    out = []
    for k, iv in enumerate(interventions):
        s, e = iv["start_frame"], iv["end_frame"]
        code = iv.get("reason_code", "operator_precaution")
        secs = (e - s) / max(meta.get("fps", 30), 1)
        print(f"  [{k}] frames {s}-{e} (~{secs:.1f}s) tagged '{code}'")
        video = ep_dir / "videos" / "camera_ceiling.mp4"
        if auto_accept:
            confirmed = code
        else:
            if video.exists() and shutil.which("ffplay"):
                print(f"      playing {video} (close window to continue)")
                subprocess.run(
                    ["ffplay", "-loglevel", "error", "-autoexit",
                     "-vf", f"select=between(n\\,{s}\\,{e}),setpts=N/30/TB", str(video)],
                    check=False)
            elif video.exists():
                print(f"      review manually: {video} frames {s}-{e}")
            codes = dict(enumerate(REASON_CODES, start=1))
            ans = input(f"      confirm '{code}'? [enter=yes, 1-4=change, x=exclude] > ").strip().lower()
            if ans == "x":
                out.append({"start_frame": s, "end_frame": e, "reason_code": code,
                            "train_eligible": False})
                continue
            confirmed = codes[int(ans)] if ans in {"1", "2", "3", "4"} else code
        out.append({
            "start_frame": s, "end_frame": e, "reason_code": confirmed,
            "train_eligible": confirmed == "policy_error",
        })
    (ep_dir / "triage.json").write_text(json.dumps(
        {"reviewed": True, "interventions": out}, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--auto-accept", action="store_true",
                    help="trust the operator's at-handback tags (no interactive review)")
    ap.add_argument("--redo", action="store_true", help="re-review already-triaged episodes")
    args = ap.parse_args()

    stats = {c: 0 for c in REASON_CODES}
    eligible = 0
    for ep_dir in sorted(Path(args.raw, "episodes").glob("episode_*")):
        if not (ep_dir / "metadata.json").exists():
            continue
        meta = json.loads((ep_dir / "metadata.json").read_text())
        if meta.get("episode_kind") != "intervened":
            continue
        if (ep_dir / "triage.json").exists() and not args.redo:
            reviewed = json.loads((ep_dir / "triage.json").read_text())["interventions"]
        else:
            reviewed = review_episode(ep_dir, args.auto_accept) or []
        for iv in reviewed:
            stats[iv["reason_code"]] = stats.get(iv["reason_code"], 0) + 1
            eligible += bool(iv["train_eligible"])
    print("\n[triage] totals:", json.dumps(stats))
    print(f"[triage] train-eligible corrections: {eligible}")


if __name__ == "__main__":
    main()
