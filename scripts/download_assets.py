"""Download the PackingBench runtime assets from Hugging Face.

The scene, carton, pickable objects, robot USD and the MuJoCo IK model are not
bundled with this repository -- they are released as a Hugging Face dataset and
pinned to an exact revision so collection matches the benchmark.

    python scripts/download_assets.py                  # -> ./assets
    python scripts/download_assets.py --dest /data/pb  # custom location

Then either keep the default location or point the collector at your copy:

    export PACKINGBENCH_ASSETS=/data/pb
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ID = "Cybernetic-Labs/packingbench-assets"
# Pin: the benchmark is only reproducible against this exact asset revision.
REVISION = "a7fad6c1d90f1de1913bde66fc17978fa59b66a0"

REQUIRED = {
    "backgrounds/packing_area_simple": "warehouse packing-area scene",
    "objects": "carton and pickable objects",
    "robots/openarm_v2_bimanual": "OpenArm v2 bimanual robot USD",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="./assets", help="where to place the assets")
    parser.add_argument("--revision", default=REVISION, help="asset repo revision to pin")
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit(
            'huggingface_hub is required:\n    pip install "huggingface_hub[cli]"'
        )

    dest = Path(args.dest).expanduser().resolve()
    print(f"downloading {REPO_ID}@{args.revision[:8]} -> {dest}")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=args.revision,
        local_dir=str(dest),
    )

    print("\nchecking expected contents:")
    missing = []
    for rel, what in REQUIRED.items():
        ok = (dest / rel).exists()
        print(f"  {'ok     ' if ok else 'MISSING'}  {rel:38s} {what}")
        if not ok:
            missing.append(rel)

    if missing:
        raise SystemExit(
            "\nThe asset release is missing components this collector needs: "
            + ", ".join(missing)
            + "\nCollection cannot run without them."
        )

    print(f"\nDone. Run the collector with:\n    export PACKINGBENCH_ASSETS={dest}")


if __name__ == "__main__":
    main()
