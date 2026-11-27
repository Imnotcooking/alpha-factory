"""Reproducible public fixtures. All prices and issuers are fictional."""

from functools import lru_cache

import numpy as np
import pandas as pd


VERSION = "sim-equity-v1"
SEED = 20261127
PROJECT_ID = "SIM-PROJECT-EQUITY-01"
ACCOUNT_ID = "SIM-ACCOUNT-01"
DISCLOSURE = "Simulated data · Educational demonstration"
SECTORS = ("Industrials", "Technology", "Health", "Consumer", "Energy", "Utilities")
ISSUER_PREFIXES = ("Avenloop", "Brimora", "Caldriven", "Dovemere", "Eldervale", "Farlumen", "Gaventon", "Hadrisol")


@lru_cache(maxsize=1)
def _generate():
    rng = np.random.Generator(np.random.PCG64(SEED))
    dates = pd.bdate_range("2021-01-04", "2025-12-31")
    count = 48
    ids = [f"SIM-EQ-{i:03d}" for i in range(1, count + 1)]
    instruments = pd.DataFrame({
        "instrument_id": ids,
        "issuer_name": [
            f"{ISSUER_PREFIXES[i // 6]} {sector}"
            for i, sector in enumerate(SECTORS * 8)
        ],
        "sector": SECTORS * 8,
        "currency": "USD",
    })
    volatility = rng.uniform(0.006, 0.020, count)
    market = rng.normal(0, 0.008, (len(dates), 1))
    sectors = rng.normal(0, 0.005, (len(dates), len(SECTORS)))
    innovations = rng.normal(size=(len(dates), count)) * volatility
    # Deliberate shared exposure and weak one-session reversal, with no
    # dependence on future information or factor scores.
    returns = 0.00015 + market + sectors[:, np.arange(count) % 6] + innovations
    returns[1:] -= 0.12 * innovations[:-1]
    starting_close = rng.uniform(25, 140, count)
    close = starting_close * np.exp(np.cumsum(returns, axis=0))
    daily_volume = rng.uniform(80_000, 1_500_000, count)
    volume = rng.lognormal(0, 0.45, (len(dates), count)) * daily_volume
    prices = pd.DataFrame({
        "date": dates.repeat(count),
        "instrument_id": ids * len(dates),
        "close": close.round(4).ravel(),
        "volume": volume.astype("int64").ravel(),
    })

    shares = rng.integers(4_000_000, 80_000_000, count)
    opening_cap = shares * starting_close
    sales_base = opening_cap * rng.uniform(0.08, 0.35, count)
    sales_growth = rng.uniform(-0.03, 0.05, count)
    margin = rng.uniform(-0.03, 0.22, count)
    book_base = opening_cap * rng.uniform(0.2, 1.1, count)
    asset_multiplier = rng.uniform(1.25, 2.8, count)
    rows = []
    periods = pd.period_range("2018Q1", "2025Q4", freq="Q")
    for quarter, period in enumerate(periods):
        end = period.end_time.normalize()
        sales = sales_base * np.exp(sales_growth * quarter + rng.normal(0, 0.08, count))
        income = sales * (margin + rng.normal(0, 0.025, count))
        equity = book_base * np.exp(0.012 * quarter + rng.normal(0, 0.04, count))
        lag = rng.integers(45, 64, count)
        for i, instrument in enumerate(ids):
            published = pd.offsets.BDay().rollforward(end + pd.Timedelta(days=int(lag[i])))
            rows.append((
                end, published, instrument, round(sales[i], 2), round(income[i], 2),
                round(equity[i], 2), round(equity[i] * asset_multiplier[i], 2), shares[i],
            ))
    fundamentals = pd.DataFrame(rows, columns=(
        "period_end", "published_at", "instrument_id", "sales", "net_income",
        "book_equity", "total_assets", "shares_outstanding",
    ))
    return instruments, prices, fundamentals


def generate():
    """Return independent copies of instruments, closes and financial statements."""
    return tuple(frame.copy(deep=True) for frame in _generate())
