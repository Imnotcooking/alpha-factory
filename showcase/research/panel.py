"""Convert the shared release data into point-in-time Research inputs."""

import pandas as pd

from .study import prepare


def from_release(prices, fundamentals):
    quotes = prices.rename(columns={"instrument_id": "symbol"}).assign(shares=1.0)
    filings = fundamentals.rename(columns={"instrument_id": "symbol", "published_at": "available_on"})
    filings = filings.sort_values(["symbol", "period_end"]).copy()
    grouped = filings.groupby("symbol")
    filings["earnings_ttm"] = grouped["net_income"].transform(lambda values: values.rolling(4).sum())
    filings["sales_ttm"] = grouped["sales"].transform(lambda values: values.rolling(4).sum())
    filings["sales_prior_ttm"] = filings.groupby("symbol")["sales_ttm"].shift(4)
    if (pd.to_datetime(filings["available_on"]) <= pd.to_datetime(filings["period_end"])).any():
        raise ValueError("Expected lagged synthetic financial statements.")
    if (filings.groupby("symbol")["available_on"].diff().dt.days <= 0).any():
        raise ValueError("Expected publication order to match the statement period order.")
    panel = prepare(quotes, filings)
    shares = filings.set_index(["available_on", "symbol"])["shares_outstanding"]
    panel["shares"] = shares.reindex(pd.MultiIndex.from_frame(panel[["available_on", "symbol"]])).to_numpy()
    return panel
