"""Reproduce the saved baseline evaluations for the ten simulated factors."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from showcase.research.factors import FACTORS
from showcase.research.panel import from_release
from showcase.research.study import baseline, data_digest, run
from showcase.synthetic import DISCLOSURE, PROJECT_ID, SEED, VERSION, generate


def export(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _, prices, filings = generate()
    panel = from_release(prices, filings)
    fingerprint = data_digest(panel)
    periods = []
    runs = []
    for factor_id in FACTORS:
        frame, _, _, lineage = run(panel, baseline(factor_id), fingerprint)
        periods.append(frame.assign(disclosure=DISCLOSURE, factor_id=factor_id, run_id=lineage["run_id"]))
        holdout = frame.loc[frame["split"].eq("Test")]
        runs.append({
            "lineage": lineage,
            "test_periods": len(holdout),
            "test_mean_rank_ic": round(float(holdout["rank_ic"].mean()), 10),
            "test_net_return": round(float(holdout["net"].add(1).prod() - 1), 10),
            "test_benchmark_return": round(float(holdout["benchmark"].add(1).prod() - 1), 10),
        })
    path = directory / "simulated_baseline_periods.csv"
    pd.concat(periods, ignore_index=True).to_csv(
        path, index=False, date_format="%Y-%m-%d", float_format="%.12f", lineterminator="\n"
    )
    summary = {
        "dataset_version": VERSION,
        "disclosure": DISCLOSURE,
        "periods_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "project_id": PROJECT_ID,
        "runs": runs,
        "seed": SEED,
    }
    (directory / "simulated_baseline_lineage.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
