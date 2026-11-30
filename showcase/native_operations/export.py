"""Generate the native Operations preview from the reconciled synthetic replay."""

import json
from pathlib import Path

from showcase.operations.fixtures import GUIDED_FACTOR, initial_replay
from showcase.operations.model import ledger
from .market_adapter import build_native_market
from showcase.synthetic import DISCLOSURE


def export(destination):
    market, closes, _ = build_native_market()
    replay = initial_replay(market, closes)
    initial = ledger(market, replay.cursor, replay.trades)
    previous = None
    points = []
    for snapshot in initial[:-1]:
        points.append(nav_point(snapshot, previous))
        previous = snapshot
    sessions = []
    while True:
        snapshot = ledger(market, replay.cursor, replay.trades)[-1]
        plan = replay.plans[0]
        sessions.append({
            "nav": nav_point(snapshot, previous),
            "positions": [
                {"symbol": position.symbol, "shares": position.shares, "value": position.value / 100}
                for position in snapshot.positions
            ],
            "plan": {
                "evidence": plan.evidence.id,
                "factor": GUIDED_FACTOR,
                "symbol": plan.evidence.symbol,
                "reason": plan.reason,
                "filled": plan.filled,
                "target": plan.target,
                "levels": [
                    {"shares": level.shares, "limit": level.limit / 100, "status": level.status}
                    for level in plan.levels
                ],
            },
        })
        previous = snapshot
        if replay.cursor == len(market.days) - 1:
            break
        replay.advance(market)
    destination.write_text(json.dumps({
        "disclosure": DISCLOSURE, "history": points, "sessions": sessions,
    }, indent=2) + "\n")


def nav_point(snapshot, previous):
    return {
        "date": snapshot.date.isoformat(),
        "as_of": f"{snapshot.date.isoformat()}T23:55:00Z",
        "currency": "USD",
        "net_liquidation": snapshot.nav / 100,
        "cash": snapshot.cash / 100,
        "daily_pnl": (snapshot.nav - previous.nav) / 100 if previous else None,
        "position_count": len(snapshot.positions),
    }


if __name__ == "__main__":
    export(Path(__file__).with_name("lib") / "synthetic-replay.json")
