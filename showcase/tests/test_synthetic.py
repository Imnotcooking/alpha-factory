import pandas as pd

from showcase.synthetic import generate


def test_universe_has_stable_complete_quotes():
    instruments, prices, fundamentals = generate()
    assert list(instruments.instrument_id) == [f"SIM-EQ-{i:03d}" for i in range(1, 49)]
    assert instruments.currency.eq("USD").all()
    assert not prices.duplicated(["date", "instrument_id"]).any()
    assert prices.groupby("date").size().eq(48).all()
    assert prices["date"].min() == pd.Timestamp("2021-01-04")
    assert prices["date"].max() == pd.Timestamp("2025-12-31")
    assert prices.close.gt(0).all()
    assert prices.volume.gt(0).all()
    assert set(fundamentals.instrument_id) == set(instruments.instrument_id)


def test_filings_have_explicit_publication_dates():
    _, _, fundamentals = generate()
    assert not fundamentals.duplicated(["period_end", "instrument_id"]).any()
    lag = (fundamentals.published_at - fundamentals.period_end).dt.days
    assert lag.between(45, 65).all()
    assert fundamentals.published_at.dt.dayofweek.lt(5).all()
    assert fundamentals.groupby("instrument_id").size().eq(32).all()


def test_visitors_get_independent_fixtures():
    instruments, prices, fundamentals = generate()
    assert prices.equals(generate()[1])
    prices.loc[0, "close"] = -1
    instruments.loc[0, "issuer_name"] = "visitor edit"
    fundamentals.loc[0, "sales"] = -1
    other_instruments, other_prices, other_fundamentals = generate()
    assert other_prices.loc[0, "close"] > 0
    assert other_fundamentals.loc[0, "sales"] > 0
    assert other_instruments.loc[0, "issuer_name"] != "visitor edit"
