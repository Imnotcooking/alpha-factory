"""Version 1 of the ten prespecified SIMULATED equity signals."""

from dataclasses import dataclass
from typing import Callable

import pandas as pd


def momentum(data, window):
    return data["close"].shift(21) / data["close"].shift(window) - 1


def reversal(data, window):
    return -data["close"].pct_change(window, fill_method=None)


def trend(data, window):
    price = data["close"]
    return price / price.rolling(window).mean() - 1


def efficiency(data, window):
    price = data["close"]
    path = price.diff().abs().rolling(window).sum()
    return price.diff(window).abs() / path.where(path > 0)


def low_volatility(data, window):
    return -data["close"].pct_change(fill_method=None).rolling(window).std()


def liquidity(data, window):
    return (data["close"] * data["volume"]).rolling(window).mean()


def earnings_yield(data, window):
    return data["earnings_ttm"] / (data["close"] * data["shares"])


def book_to_price(data, window):
    return data["book_equity"] / (data["close"] * data["shares"])


def profitability(data, window):
    return data["earnings_ttm"] / data["book_equity"].where(data["book_equity"] > 0)


def sales_growth(data, window):
    return data["sales_ttm"] / data["sales_prior_ttm"].where(data["sales_prior_ttm"] > 0) - 1


@dataclass(frozen=True)
class Factor:
    name: str
    group: str
    formula: str
    interpretation: str
    windows: tuple[int, ...]
    compute: Callable


FACTORS = {
    "momentum_12_1": Factor("12–1 momentum", "Momentum", "Close 21 sessions ago ÷ close 252 sessions ago − 1",
                       "Ranks past winners while skipping the latest month.", (252,), momentum),
    "reversal_5d": Factor("5-day reversal", "Momentum", "Negative cumulative close return over five sessions",
                       "Ranks recent losers highest to test short-term reversal.", (5,), reversal),
    "sma_trend": Factor("SMA trend", "Trend", "Close ÷ trailing average close − 1",
                        "Ranks shares by how far they trade above their moving average.", (50, 100), trend),
    "ker": Factor("Kaufman efficiency ratio (KER)", "Trend", "Absolute net price change ÷ sum of absolute daily changes",
                   "Ranks direct price paths highest, regardless of direction.", (20, 40), efficiency),
    "low_volatility": Factor("Low volatility", "Volatility", "Negative sample standard deviation of daily returns",
                              "Ranks smoother shares highest.", (21, 63), low_volatility),
    "liquidity": Factor("Liquidity", "Liquidity", "Average daily close × share volume over the window",
                        "Ranks shares by approximate daily dollar trading volume.", (20, 60), liquidity),
    "earnings_yield": Factor("Earnings yield", "Fundamentals", "Published trailing earnings ÷ current market capitalisation",
                             "Ranks higher earnings relative to market price.", (0,), earnings_yield),
    "book_to_price": Factor("Book-to-price", "Fundamentals", "Published book equity ÷ current market capitalisation",
                            "Ranks higher accounting equity relative to market price.", (0,), book_to_price),
    "profitability": Factor("Profitability", "Fundamentals", "Published trailing earnings ÷ positive book equity",
                            "Ranks higher earnings per unit of accounting equity.", (0,), profitability),
    "sales_growth": Factor("Sales growth", "Fundamentals", "Published trailing sales ÷ prior-year trailing sales − 1",
                           "Ranks faster year-over-year sales expansion.", (0,), sales_growth),
}
