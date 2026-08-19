"""Union aggregation: base demos + all triaged correction rounds -> one v3 dataset.

Thin CLI over convert_v3.build_dataset — exists as its own entrypoint so the
round scripts read naturally (collect / triage / AGGREGATE / train / calibrate).
Refuses to run if any intervened episode in the sources is untriaged, and
reports whether the retrain gate (enough policy_error corrections) is met.

Usage:
  python -m dagger.aggregate --raw data/dagger/round0_demos --raw data/dagger/round1 \
      --out data/dagger/train_r1 --repo-id local/dagger_r1 [--min-corrections 15]
"""
import argparse
import json
import sys
from pathlib import Path

from .convert_v3 import build_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--min-corrections", type=int, default=15,
                    help="retrain gate: minimum triaged policy_error corrections")
    ap.add_argument("--force", action="store_true", help="build even below the retrain gate")
    args = ap.parse_args()

    untriaged, corrections = [], 0
    for src in args.raw:
        for ep_dir in sorted(Path(src, "episodes").glob("episode_*")):
            if not (ep_dir / "metadata.json").exists():
                continue
            meta = json.loads((ep_dir / "metadata.json").read_text())
            if meta.get("episode_kind") != "intervened":
                continue
            tp = ep_dir / "triage.json"
            if not tp.exists():
                untriaged.append(str(ep_dir))
                continue
            for iv in json.loads(tp.read_text())["interventions"]:
                corrections += bool(iv.get("train_eligible"))

    if untriaged:
        sys.exit("[aggregate] refusing: untriaged intervened episodes "
                 f"(run dagger.triage first):\n  " + "\n  ".join(untriaged))
    print(f"[aggregate] triaged policy_error corrections available: {corrections}")
    if corrections < args.min_corrections and not args.force:
        sys.exit(f"[aggregate] retrain gate not met ({corrections} < {args.min_corrections}); "
                 "collect more rounds or pass --force")

    build_dataset(args.out, args.repo_id, args.raw)


if __name__ == "__main__":
    main()
