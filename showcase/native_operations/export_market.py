"""Export pre-replay holdings and fictional closes for the visitor ledger."""
import json
from pathlib import Path

from showcase.operations.fixtures import FACTORS, GUIDED_FACTOR, build_market, initial_replay
from showcase.operations.model import ledger
from showcase.synthetic import PROJECT_ID


def export(destination):
    market, closes, _ = build_market()
    replay = initial_replay(market, closes)
    opening = ledger(market, replay.cursor, replay.trades)[-1]
    plan = replay.plans[0]
    days = market.days[replay.cursor:]
    prices = (closes.loc[:opening.date.isoformat()].tail(60) * 100).round().astype(int)
    payload = {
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
