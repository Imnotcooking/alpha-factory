"""Recreate the documented public input fixtures and SHA-256 manifest."""

import argparse
import hashlib
import json
from pathlib import Path

from showcase.synthetic import ACCOUNT_ID, DISCLOSURE, PROJECT_ID, SEED, VERSION, generate


def export(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, frame in zip(("instruments", "prices", "fundamentals"), generate(), strict=True):
        path = directory / f"simulated_{name}.csv"
        frame.insert(0, "disclosure", DISCLOSURE)
        frame.to_csv(path, index=False, date_format="%Y-%m-%d", lineterminator="\n")
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "account_id": ACCOUNT_ID,
        "dataset_version": VERSION,
        "disclosure": DISCLOSURE,
        "project_id": PROJECT_ID,
        "seed": SEED,
        "sha256": files,
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--include-baselines", action="store_true", help="Also reproduce all factor evaluations.")
    args = parser.parse_args()
    export(args.directory)
    if args.include_baselines:
        from showcase.export_baselines import export as export_baselines

        export_baselines(args.directory)
