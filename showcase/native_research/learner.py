"""Portable interpretation, run summaries and deterministic replay for native Research."""

import json

from showcase.research.study import bootstrap_mean
from showcase.synthetic import DISCLOSURE, PROJECT_ID


NOTE_SCHEMA = "alpha-factory.simulated-interpretation.v1"
MAX_NOTE = 4000


def interpretation(text, lineage):
    text = text.strip()
    if not 1 <= len(text) <= MAX_NOTE:
        raise ValueError("Write between 1 and 4,000 characters.")
    return {
        "schema": NOTE_SCHEMA,
        "disclosure": DISCLOSURE,
        "project": PROJECT_ID,
        "dataset_sha256": lineage["data_sha256"],
        "run_id": lineage["run_id"],
        "interpretation": text,
    }


def reopen_interpretation(raw, lineage):
    def unique_fields(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("Duplicate interpretation fields.")
        return values

    if len(raw) > 25_000:
        raise ValueError("Interpretation file is too large.")
    parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(parsed, dict) or type(parsed.get("interpretation")) is not str:
        raise ValueError("Expected a SIMULATED interpretation JSON file.")
    expected = interpretation(parsed["interpretation"], lineage)
    if expected != parsed:
        raise ValueError("This interpretation does not match the selected project, data and run.")
    return parsed["interpretation"]


def test_period(frame):
    return frame.loc[frame["split"].eq("Test")].sort_values("exit_date").reset_index(drop=True)


def findings(frame):
    rows = test_period(frame)
    return {
        "periods": len(rows),
        "rank_ic": rows["rank_ic"].mean(),
        "interval": bootstrap_mean(rows["rank_ic"]),
        "gross_spread": (rows["Q1"] - rows["Q5"]).mean(),
        "portfolio": (1 + rows["net"]).prod() - 1,
        "benchmark": (1 + rows["benchmark"]).prod() - 1,
        "coverage": rows["coverage"].mean(),
    }


def replay_prefix(frame, completed):
    holdout = test_period(frame)
    if type(completed) is not int or not 0 <= completed <= len(holdout):
        raise ValueError("Replay must stop at an available period boundary.")
    revealed = holdout.iloc[:completed].copy()
    curve = (1 + revealed.set_index("exit_date")[["net", "benchmark"]]).cumprod()
    curve.loc[holdout["entry_date"].iloc[0]] = 1.0
    return revealed, curve.sort_index().rename(columns={"net": "Factor portfolio", "benchmark": "Benchmark"})
