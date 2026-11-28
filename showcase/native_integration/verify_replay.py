"""Verify the generated native Operations feed against the canonical synthetic ledger."""

import argparse
import json
from pathlib import Path
import tempfile

from showcase.native_operations.export import export
from showcase.synthetic import DISCLOSURE


def verify(path: Path) -> int:
    with tempfile.TemporaryDirectory() as directory:
        regenerated = Path(directory) / "replay.json"
        export(regenerated)
        if regenerated.read_bytes() != path.read_bytes():
            raise ValueError("The checked-in Operations replay differs from the seeded ledger export.")

    replay = json.loads(path.read_text(encoding="utf-8"))
    if replay["disclosure"] != DISCLOSURE:
        raise ValueError("Missing synthetic disclosure.")
    if not replay["sessions"]:
        raise ValueError("The Operations replay has no sessions.")

    for session in replay["sessions"]:
        nav = session["nav"]
        cash = round(nav["cash"] * 100)
        holdings = sum(round(position["value"] * 100) for position in session["positions"])
        if round(nav["net_liquidation"] * 100) != cash + holdings:
            raise ValueError(f"Cash and holdings do not reconcile on {nav['date']}.")

    initial, triggered, filled = replay["sessions"][:3]
    if (
        initial["plan"]["filled"] != 12
        or triggered["plan"]["levels"][1]["status"] != "Triggered"
        or filled["plan"]["filled"] != 30
    ):
        raise ValueError("The guided plan did not replay through the expected two sessions.")
    return len(replay["history"]) + len(replay["sessions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, nargs="?",
        default=Path("showcase/native_operations/lib/synthetic-replay.json"),
    )
    args = parser.parse_args()
    print(f"Verified reproducible Operations replay across {verify(args.path)} snapshots.")
