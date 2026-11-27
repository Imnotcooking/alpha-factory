import hashlib
import json
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from showcase.research.factors import FACTORS
from showcase.research.feature_set import FeatureSet
from showcase.research.panel import from_release
from showcase.research.study import Config, baseline, data_digest, export_config, import_config, run, scores
from showcase.synthetic import generate


class ResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.prices, cls.filings = generate()
        cls.panel = from_release(cls.prices, cls.filings)

    def test_ten_complete_baselines_use_verified_python(self):
        self.assertEqual(len(FACTORS), 10)
        for key in FACTORS:
            with self.subTest(factor=key):
                frame, values, source, lineage = run(self.panel, baseline(key))
                self.assertEqual(len(frame), 207)
                self.assertEqual(lineage["source_sha256"], hashlib.sha256(source.encode()).hexdigest())
                self.assertEqual(lineage["config"]["factor"], key)
                self.assertEqual(lineage["evidence_id"], f"SIM-EVIDENCE-{key}-V1")
                self.assertEqual(values.shape, (1303, 48))
                self.assertEqual(frame.loc[frame.split == "Test", "rank_ic"].count(), 51)

    def test_future_quotes_do_not_change_prior_scores(self):
        cutoff = pd.Timestamp("2025-04-02")
        altered = self.panel.copy()
        altered.loc[altered.date > cutoff, "close"] *= 8
        for key in FACTORS:
            assert_frame_equal(scores(self.panel, baseline(key)).loc[:cutoff],
                               scores(altered, baseline(key)).loc[:cutoff])

    def test_publication_lag_and_ttm(self):
        issuer = "SIM-EQ-001"
        published = self.filings[self.filings.instrument_id.eq(issuer)].sort_values("period_end")
        target = published.loc[published.period_end.eq(pd.Timestamp("2023-06-30"))].iloc[0]
        available = target.published_at
        altered = self.filings.copy()
        mask = altered.instrument_id.eq(issuer) & altered.period_end.eq(target.period_end)
        altered.loc[mask, "net_income"] += 10000
        changed = from_release(self.prices, altered)
        assert_frame_equal(self.panel.loc[self.panel.date < available], changed.loc[changed.date < available])
        just_published = self.panel.date.eq(available) & self.panel.symbol.eq(issuer)
        self.assertTrue(just_published.any())
        self.assertEqual(changed.loc[just_published, "earnings_ttm"].iloc[0]
                         - self.panel.loc[just_published, "earnings_ttm"].iloc[0], 10000)
        self.assertTrue((self.panel.available_on <= self.panel.date).all())

    def test_chronology_and_turnover_reconcile(self):
        config = baseline("momentum_12_1")
        frame, values, _, _ = run(self.panel, config)
        prices = self.panel.pivot(index="date", columns="symbol", values="close")
        for _, sample in frame.groupby("split", sort=False):
            np.testing.assert_array_equal(prices.index.get_indexer(sample.entry_date)
                                          - prices.index.get_indexer(sample.signal_date), 1)
            np.testing.assert_array_equal(prices.index.get_indexer(sample.exit_date)
                                          - prices.index.get_indexer(sample.entry_date), 5)
            self.assertEqual(sample.iloc[0].traded_fraction, 1)
        dates = prices.index
        for split, stop in (("Development", int(len(dates) * .6)), ("Validation", int(len(dates) * .8))):
            self.assertLess(frame.loc[frame.split.eq(split), "exit_date"].max(), dates[stop])
        first = frame.iloc[0]
        returns = prices.loc[first.exit_date] / prices.loc[first.entry_date] - 1
        top = values.loc[first.signal_date].sort_values(ascending=False).head(10).index
        self.assertAlmostEqual(first.gross, returns.loc[top].mean())
        np.testing.assert_allclose(frame.net, (1 - frame.traded_fraction * .001) * (1 + frame.gross) - 1)
        gross, _, _, _ = run(self.panel, Config(config.factor, config.window, 0))
        np.testing.assert_allclose(gross.net, frame.gross)
        self.assertTrue((gross.net >= frame.net).all())

    def test_strict_roundtrip_and_reproducibility(self):
        config = baseline("ker")
        fp = data_digest(self.panel)
        raw = export_config(config, fp).encode()
        self.assertEqual(import_config(raw, fp), config)
        for invalid in (raw.replace(b'"window": 20', b'"window":true'),
                        raw.replace(b'"window": 20', b'"window":20,"window":20'),
                        raw.replace(b'"cost_bps": 10', b'"cost_bps":10,"python":"print(1)"'),
                        b"[" * 5000, b"[]", raw.replace(b'SIMULATED', b'LIVE')):
            with self.assertRaises(ValueError):
                import_config(invalid, fp)
        design = FeatureSet((baseline("ker"), baseline("momentum_12_1")))
        exported = design.export(fp).encode()
        self.assertEqual(FeatureSet.reopen(exported, fp), design)
        with self.assertRaises(ValueError):
            FeatureSet.reopen(exported, "a" * 64)
        a, b = run(self.panel, config), run(self.panel, config)
        assert_frame_equal(a[0], b[0])
        self.assertEqual(a[3], b[3])
        self.assertNotEqual(a[3]["run_id"], run(self.panel, Config("ker", 40, 10))[3]["run_id"])

    def test_builder_transforms_are_point_in_time_and_versioned(self):
        sample = scores(self.panel, baseline("ker")).dropna()
        instruments, _, _ = generate()
        sectors = instruments.set_index("instrument_id")["sector"]
        design = FeatureSet((baseline("ker"),), lag=1, scale="Raw", winsor=True, sector_neutral=True)
        original = design.transform(sample, sectors)
        self.assertTrue(original.iloc[0].isna().all())
        altered = sample.copy()
        altered.iloc[-1] += 50
        assert_frame_equal(original, design.transform(altered, sectors))
        self.assertTrue(np.allclose(original.iloc[1:].T.groupby(sectors).mean(), 0, atol=1e-12))
        fp = data_digest(self.panel)
        self.assertEqual(FeatureSet.reopen(design.export(fp).encode(), fp), design)
        self.assertNotEqual(json.loads(design.export(fp))["feature_set_id"],
                            json.loads(FeatureSet(design.configs).export(fp))["feature_set_id"])
