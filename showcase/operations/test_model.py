"""Regression checks for the synthetic accounting and replay lifecycle."""
import unittest

from .fixtures import build_market, initial_replay
from .model import dcf, draft, ledger, risk


class OperationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market, cls.closes, _ = build_market()

    def test_reconciles_for_entire_replay(self):
        market = self.market
        replay = initial_replay(market, self.closes)
        while replay.cursor < len(market.days) - 1:
            replay.advance(market)
        trades = (*market.trades, *replay.trades)
        history = ledger(market, replay.cursor, replay.trades)
        for day, snapshot in enumerate(history):
            occurred = [trade for trade in trades if trade.day <= day]
            self.assertEqual(snapshot.cash, market.capital - sum(
                trade.shares * trade.price + trade.fee for trade in occurred))
            self.assertEqual(snapshot.nav, snapshot.cash + sum(
                position.shares * market.days[day].closes[position.symbol] for position in snapshot.positions))
            self.assertEqual(snapshot.nav - market.capital, snapshot.realized + snapshot.unrealized)
            for position in snapshot.positions:
                self.assertEqual(position.shares, sum(
                    trade.shares for trade in occurred if trade.symbol == position.symbol))
        drawdown, volatility = risk(history)
        self.assertTrue(all(-1 < value <= 0 for value in drawdown))
        self.assertGreater(volatility, 0)

    def test_trigger_fill_and_isolation(self):
        market = self.market
        first = initial_replay(market, self.closes)
        second = initial_replay(market, self.closes)
        seeded = first.plans[0]
        self.assertEqual(seeded.filled, 12)
        self.assertEqual(seeded.levels[1].status, "Planned")
        first.advance(market)
        self.assertEqual(seeded.levels[1].status, "Triggered")
        self.assertEqual(seeded.filled, 12)
        first.advance(market)
        level = seeded.levels[1]
        self.assertEqual(level.status, "Simulated-filled")
        self.assertGreater(level.fill.day, level.triggered)
        self.assertEqual(level.fill.price, market.days[level.fill.day].closes[seeded.evidence.symbol])
        self.assertLessEqual(level.fill.price, level.limit)
        self.assertEqual(seeded.filled, 30)
        self.assertEqual(second.plans[0].filled, 12)
        self.assertEqual(second.cursor, market.start)

    def test_validation_cash_and_dcf_units(self):
        market = self.market
        replay = initial_replay(market, self.closes)
        evidence = replay.plans[0].evidence
        with self.assertRaises(ValueError):
            draft(evidence, "Example", 10, 10, 5500, 5400)
        with self.assertRaises(ValueError):
            draft(evidence, "Example", 10, 5, 5000, 5500)
        blocked = draft(evidence, "Cash test", 10_000, 5000, 10_000, 9000)
        replay.plans.append(blocked)
        replay.advance(market)
        replay.advance(market)
        self.assertEqual(blocked.filled, 0)
        self.assertTrue(all(level.status == "Triggered" for level in blocked.levels))
        self.assertTrue(all("cash" in level.note for level in blocked.levels))
        self.assertAlmostEqual(dcf(100, 0, .1, 0, 100, 10), 90)
        with self.assertRaises(ValueError):
            dcf(100, 0, .04, .04, 100, 10)
