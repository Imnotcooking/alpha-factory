import json
import unittest

import pandas as pd

from showcase.native_research.learner import (
    findings, interpretation, reopen_interpretation, replay_prefix, test_period as holdout_rows,
)
from showcase.research.factors import FACTORS
from showcase.research.panel import from_release
from showcase.research.study import Config, baseline, run
from showcase.synthetic import generate


class NativeResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, prices, filings = generate()
        panel = from_release(prices, filings)
        cls.frame, _, _, cls.lineage = run(panel, baseline("momentum_12_1"))
        cls.other = run(panel, Config("momentum_12_1", 252, 25))[3]

    def test_note_reopens_only_on_its_original_run_and_dataset(self):
        payload = interpretation("Compare gross and net.", self.lineage)
        raw = json.dumps(payload).encode()
        self.assertEqual(reopen_interpretation(raw, self.lineage), "Compare gross and net.")
        with self.assertRaises(ValueError):
            reopen_interpretation(raw, self.other)
        with self.assertRaises(ValueError):
            reopen_interpretation(raw, {**self.lineage, "data_sha256": "0" * 64})
        with self.assertRaises(ValueError):
            reopen_interpretation(raw.replace(b'"schema":', b'"schema":"spoof","schema":'), self.lineage)

    def test_replay_reveals_only_actual_completed_periods(self):
        test = holdout_rows(self.frame)
        first, initial = replay_prefix(self.frame, 0)
        self.assertTrue(first.empty)
        self.assertEqual(initial.iloc[0].tolist(), [1.0, 1.0])
        for count in (1, 12, len(test)):
            rows, equity = replay_prefix(self.frame, count)
            pd.testing.assert_frame_equal(rows, test.iloc[:count])
            self.assertLessEqual(equity.index.max(), rows.iloc[-1]["exit_date"])
            self.assertAlmostEqual(equity.iloc[-1, 0], (1 + rows["net"]).prod())
            self.assertAlmostEqual(equity.iloc[-1, 1], (1 + rows["benchmark"]).prod())
        with self.assertRaises(ValueError):
            replay_prefix(self.frame, len(test) + 1)

    def test_report_matches_the_selected_saved_rows(self):
        test = holdout_rows(self.frame)
        result = findings(self.frame)
        self.assertEqual(result["periods"], 51)
        self.assertAlmostEqual(result["rank_ic"], test["rank_ic"].mean())
        self.assertAlmostEqual(result["gross_spread"], (test["Q1"] - test["Q5"]).mean())
        self.assertAlmostEqual(result["portfolio"], (1 + test["net"]).prod() - 1)
        self.assertAlmostEqual(result["benchmark"], (1 + test["benchmark"]).prod() - 1)
        self.assertEqual(len(FACTORS), 10)


if __name__ == "__main__":
    unittest.main()


def test_operations_reference_requires_a_matching_baseline_and_fictional_issuer(monkeypatch):
    from showcase.native_research import pages

    class Query(dict):
        def get_all(self, key):
            return self.get(key, [])

    query = Query(project=[pages.PROJECT_ID], factor=["ker"], record=["ker"],
                  instrument=["SIM-EQ-005"], evidence=["SIM-EVIDENCE-ker-V1"])
    monkeypatch.setattr(pages.st, "query_params", query)
    assert pages.evidence_context() == ("ker", "SIM-EQ-005")

    for key, invalid in (
        ("instrument", ["outside"]),
        ("factor", ["ker", "ker"]),
        ("record", ["momentum_12_1"]),
        ("evidence", ["SIM-EVIDENCE-momentum_12_1-V1"]),
        ("run", ["a" * 64]),
    ):
        previous = query.get(key, [])
        query[key] = invalid
        assert pages.evidence_context() is False
        query[key] = previous
