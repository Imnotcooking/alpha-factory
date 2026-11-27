"""Export reproducible SIMULATED evidence without running Streamlit."""

import io
import json
from pathlib import Path
import sys
import zipfile

from showcase.synthetic import DISCLOSURE

from . import study
from .factors import FACTORS
from .panel import from_release


def run_archive(frame, source, lineage):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        members = {
            "SIMULATED-run.json": json.dumps(lineage, indent=2),
            "SIMULATED-periods.csv": frame.assign(status="SIMULATED", disclosure=DISCLOSURE).to_csv(index=False),
            "SIMULATED-factor.py": source,
            "SIMULATED-evaluator.py": Path(study.__file__).read_text(),
        }
        for name, contents in members.items():
            info = zipfile.ZipInfo(name)
            archive.writestr(info, contents, compress_type=zipfile.ZIP_DEFLATED)
    return output.getvalue()


def export_baselines(destination):
    from showcase.synthetic import generate

    _, prices, filings = generate()
    panel = from_release(prices, filings)
    dataset = study.data_digest(panel)
    with zipfile.ZipFile(destination, "x") as study_archive:
        for key in FACTORS:
            frame, _, source, lineage = study.run(panel, study.baseline(key), dataset)
            info = zipfile.ZipInfo(f"SIMULATED-{key}.zip")
            study_archive.writestr(info, run_archive(frame, source, lineage))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m showcase.research.export SIMULATED-baselines.zip")
    export_baselines(sys.argv[1])
