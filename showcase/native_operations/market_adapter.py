"""Native-only synthetic fund extension to the canonical Operations ledger."""

from dataclasses import replace

from showcase.operations.fixtures import build_market
from showcase.operations.model import Instrument, Trade

HELD_FUND = "SIM-FUND-MARKET"


def build_native_market():
    market, equity_closes, filings = build_market()
    index = (1 + equity_closes.pct_change().mean(axis=1).fillna(0)).cumprod()
    first_replay = market.days[market.start].date.isoformat()
    fund_close = index / index.loc[first_replay] * 100
    closes = equity_closes.assign(**{HELD_FUND: fund_close})
    days = tuple(replace(day, closes={
        **day.closes,
        HELD_FUND: round(float(fund_close.loc[day.date.isoformat()]) * 100),
    }) for day in market.days)
    held = Instrument(HELD_FUND, "Synthetic broad equity fund", "Equity fund")
    seed_buy = Trade(market.start, HELD_FUND, 15, days[market.start].closes[HELD_FUND])
    return replace(market, instruments=(*market.instruments, held), days=days,
                   trades=(*market.trades, seed_buy)), closes, filings
