"""Map shared fictional equity fixtures to the Operations replay."""
from datetime import date
from urllib.parse import urlencode

from showcase.synthetic import ACCOUNT_ID, VERSION, generate

from .model import Day, Evidence, Instrument, Market, Replay, Trade, draft

GUIDED_SYMBOL = "SIM-EQ-001"
HELD = (GUIDED_SYMBOL, "SIM-EQ-002", "SIM-EQ-015", "SIM-EQ-023")
GUIDED_FACTOR = "momentum_12_1"
FACTORS = {
    GUIDED_FACTOR: "12–1 month momentum",
    "reversal_5d": "Five-session reversal",
    "sma_trend": "Moving-average trend",
    "ker": "Kaufman efficiency ratio",
    "low_volatility": "Low volatility",
    "liquidity": "Liquidity",
    "earnings_yield": "Earnings yield",
    "book_to_price": "Book-to-price",
    "profitability": "Profitability",
    "sales_growth": "Sales growth",
}
OPEN = date(2025, 7, 1)
PLAN_DATE = date(2025, 11, 11)
START = date(2025, 11, 13)


def momentum_at(closes, symbol, session):
    prices = closes.loc[:session.isoformat(), symbol]
    return prices.iloc[-22] / prices.iloc[-253] - 1 if len(prices) > 252 else None


def evidence_id(factor):
    return f"SIM-EVIDENCE-{factor}-V1"


def build_market():
    instruments, prices, fundamentals = generate()
    closes = prices.pivot(index="date", columns="instrument_id", values="close")
    replay_closes = closes.loc[OPEN.isoformat():]
    # Equal-weight all 48 issuer returns, rebalanced at each weekday close.
    benchmark = (1 + replay_closes.pct_change().fillna(0).mean(axis=1)).cumprod()
    cents = (replay_closes * 100).round().astype("int64")
    days = tuple(Day(day.date(), dict(zip(cents.columns, values)), float(benchmark.loc[day]))
                 for day, *values in cents.itertuples())
    descriptors = tuple(Instrument(row.instrument_id, row.issuer_name, row.sector)
                        for row in instruments.itertuples())
    evidence = tuple(
        Evidence(
            evidence_id(factor), issuer.symbol, name,
            f"Use {name.lower()} as research context for {issuer.name}. "
            "Rehearse an incremental allocation on two price pullbacks.",
            "/research?" + urlencode({
                "factor": factor, "instrument": issuer.symbol, "evidence": evidence_id(factor),
            }),
        )
        for issuer in descriptors for factor, name in FACTORS.items()
    )
    capital = 10_000_000
    opening = tuple(Trade(0, symbol, budget // days[0].closes[symbol], days[0].closes[symbol], 100)
                    for symbol, budget in zip(HELD, (1_800_000, 2_200_000, 2_000_000, 1_700_000)))
    trim_day = next(index for index, item in enumerate(days) if item.date == date(2025, 9, 15))
    trim = Trade(trim_day, HELD[1], -40, days[trim_day].closes[HELD[1]], 100)
    start = next(index for index, item in enumerate(days) if item.date == START)
    market = Market(VERSION, ACCOUNT_ID, descriptors, days, evidence, capital, (*opening, trim), start)
    return market, closes, fundamentals


def initial_replay(market, closes):
    cursor = next(index for index, item in enumerate(market.days) if item.date == PLAN_DATE)
    evidence = next(item for item in market.evidence
                    if item.symbol == GUIDED_SYMBOL and item.id == evidence_id(GUIDED_FACTOR))
    score = momentum_at(closes, GUIDED_SYMBOL, PLAN_DATE)
    reason = (f"At review, the 12–1 month price return was {score:+.1%}. The weak signal is context "
              "for a sizing experiment: stage 30 additional shares across two pullbacks to observe cash and exposure.")
    initial = draft(evidence, reason, 30, 12, 5710, 5550)
    # A hand-picked replay window makes a stage transition visible in the walkthrough.
    replay = Replay(cursor, [initial], watchlist={GUIDED_SYMBOL, *HELD[1:3]})
    while replay.cursor < market.start:
        replay.advance(market)
    return replay
