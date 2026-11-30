"""Export pre-replay holdings and fictional closes for the visitor ledger."""
import json
import numpy as np
from pathlib import Path

from showcase.operations.fixtures import FACTORS, GUIDED_FACTOR, initial_replay
from showcase.operations.model import ledger
from .market_adapter import build_native_market, HELD_FUND
from showcase.synthetic import PROJECT_ID


def export(destination):
    market, closes, filings = build_native_market()
    replay = initial_replay(market, closes)
    opening = ledger(market, replay.cursor, replay.trades)[-1]
    plan = replay.plans[0]
    days = market.days[replay.cursor:]
    prices = (closes.loc[:opening.date.isoformat()] * 100).round().astype(int)
    momentum = closes.shift(21) / closes.shift(252) - 1
    seed_trades = (*market.trades, *replay.trades)
    baselines = json.loads((Path(__file__).parents[1] / "fixtures" / "simulated_baseline_lineage.json").read_text())
    # Independent, deterministic synthetic USD/EUR translation series.
    combined_dates = [day.date().isoformat() for day in prices.index] + [day.date.isoformat() for day in days[1:]]
    increments = np.random.default_rng(20261128).normal(0, 0.0025, len(combined_dates))
    translation = np.exp(np.cumsum(increments))
    translation *= 0.92 / translation[len(prices) - 1]
    equities = [item for item in market.instruments if item.symbol != HELD_FUND]
    technology = [item.symbol for item in market.instruments if item.sector == "Technology"]
    comparison = (1 + closes.loc[:, technology].pct_change().mean(axis=1).fillna(0)).cumprod()
    comparison /= comparison.loc[market.days[0].date.isoformat()]
    payload = {
        "technologyBenchmark": {day.date.isoformat(): float(comparison.loc[day.date.isoformat()]) for day in market.days},
        "funds": [
            {"id": HELD_FUND, "name": "Synthetic broad equity fund",
             "holdings": [{"symbol": x.symbol, "weight": 1 / len(equities)} for x in equities]},
            {"id": "SIM-FUND-TECH", "name": "Synthetic technology fund",
             "holdings": [{"symbol": x, "weight": 1 / len(technology)} for x in technology]},
        ],
        "fxEurPerUsd": dict(zip(combined_dates, [round(float(rate), 8) for rate in translation])),
        "baselineRuns": {row["lineage"]["config"]["factor"]: {
            "runId": row["lineage"]["run_id"], "criterionVersion": row["lineage"]["factor_version"]
        } for row in baselines["runs"]},
        "baseline": next(row["lineage"] for row in baselines["runs"]
                         if row["lineage"]["config"]["factor"] == GUIDED_FACTOR),
        "benchmark": {day.date.isoformat(): day.benchmark for day in market.days},
        "dividendScenarios": [
            {"symbol": position.symbol, "date": "2026-01-09", "exDate": "2026-01-09",
             "payDate": "2026-01-23", "centsPerShare": max(1, position.close // 200)}
            for position in opening.positions if position.symbol != HELD_FUND
        ],
        "transactions": [{"date": market.days[t.day].date.isoformat(), "symbol": t.symbol,
                          "shares": t.shares, "price": t.price, "fee": t.fee} for t in seed_trades],
        "filings": {symbol: [
            {"period": row.period_end.date().isoformat(), "published": row.published_at.date().isoformat(),
             "sales": row.sales, "earnings": row.net_income, "equity": row.book_equity,
             "assets": row.total_assets, "shares": row.shares_outstanding}
            for row in rows.itertuples()] for symbol, rows in filings.groupby("instrument_id")},
        "momentum": {day.date.isoformat(): {
            symbol: round(float(value), 8)
            for symbol, value in momentum.loc[day.date.isoformat()].items() if symbol != HELD_FUND
        } for day in days},
        "version": market.version,
        "project": PROJECT_ID,
        "account": market.account,
        "eurPerUsd": 0.92,
        "capital": market.capital,
        "cash": opening.cash,
        "realized": float(opening.realized),
        "instruments": [vars(instrument) for instrument in market.instruments],
        "factors": [{"id": factor, "label": title, "evidence": f"SIM-EVIDENCE-{factor}-V1"}
                    for factor, title in FACTORS.items()],
        "positions": [{"symbol": p.symbol, "shares": p.shares, "basis": float(p.basis)} for p in opening.positions],
        "dates": [day.date.isoformat() for day in days],
        "closes": [day.closes for day in days],
        "priceHistory": {
            "dates": [day.date().isoformat() for day in prices.index],
            "closes": {column: prices[column].tolist() for column in prices},
        },
        "seedPlan": {
            "id": "seed", "symbol": plan.evidence.symbol, "factor": GUIDED_FACTOR, "reason": plan.reason,
            "levels": [
                {
                    "shares": level.shares,
                    "limit": level.limit,
                    "triggered": market.days[level.triggered].date.isoformat() if level.triggered is not None else None,
                    "fill": {"date": market.days[level.fill.day].date.isoformat(), "price": level.fill.price}
                    if level.fill else None,
                }
                for level in plan.levels
            ],
        },
    }
    destination.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    export(Path(__file__).with_name("lib") / "synthetic-market.json")
