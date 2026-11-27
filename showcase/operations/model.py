"""Deterministic, long-only historical replay using integer USD cents."""
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
from math import sqrt
from statistics import stdev


@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    sector: str


@dataclass(frozen=True)
class Day:
    date: date
    closes: dict[str, int]
    benchmark: float


@dataclass(frozen=True)
class Evidence:
    id: str
    symbol: str
    title: str
    reason: str
    url: str


@dataclass(frozen=True)
class Trade:
    day: int
    symbol: str
    shares: int
    price: int
    fee: int = 0


@dataclass(frozen=True)
class Market:
    version: str
    account: str
    instruments: tuple[Instrument, ...]
    days: tuple[Day, ...]
    evidence: tuple[Evidence, ...]
    capital: int
    trades: tuple[Trade, ...]
    start: int


@dataclass(frozen=True)
class Position:
    symbol: str
    shares: int
    basis: Fraction
    close: int

    @property
    def value(self):
        return self.shares * self.close

    @property
    def unrealized(self):
        return self.value - self.basis


@dataclass(frozen=True)
class Snapshot:
    date: date
    cash: int
    positions: tuple[Position, ...]
    realized: Fraction

    @property
    def nav(self):
        return self.cash + sum(position.value for position in self.positions)

    @property
    def unrealized(self):
        return sum(position.unrealized for position in self.positions)


def ledger(market: Market, cursor: int, extra=()):
    """Replay signed share movements with average cost and fees in basis/P&L."""
    cash = market.capital
    quantities = {instrument.symbol: 0 for instrument in market.instruments}
    bases = dict.fromkeys(quantities, Fraction())
    realized = Fraction()
    trades_by_day = {}
    for trade in (*market.trades, *extra):
        trades_by_day.setdefault(trade.day, []).append(trade)

    history = []
    for index, day in enumerate(market.days[:cursor + 1]):
        for trade in trades_by_day.get(index, []):
            symbol = trade.symbol
            cash -= trade.shares * trade.price + trade.fee
            if trade.shares > 0:
                bases[symbol] += trade.shares * trade.price + trade.fee
            else:
                sold = -trade.shares
                if sold > quantities[symbol]:
                    raise ValueError("The replay ledger cannot sell more shares than it holds.")
                removed = bases[symbol] * Fraction(sold, quantities[symbol])
                bases[symbol] -= removed
                realized += sold * trade.price - trade.fee - removed
            quantities[symbol] += trade.shares
            if cash < 0:
                raise ValueError("The replay ledger cannot spend more cash than it holds.")
        positions = tuple(Position(symbol, shares, bases[symbol], day.closes[symbol])
                          for symbol, shares in quantities.items() if shares)
        history.append(Snapshot(day.date, cash, positions, realized))
    return history


def risk(history):
    nav = [item.nav for item in history]
    returns = [current / previous - 1 for previous, current in zip(nav, nav[1:])]
    peak = nav[0]
    drawdown = []
    for value in nav:
        peak = max(peak, value)
        drawdown.append(value / peak - 1)
    volatility = stdev(returns) * sqrt(252) if len(returns) > 1 else None
    return drawdown, volatility


@dataclass
class Level:
    shares: int
    limit: int
    triggered: int | None = None
    fill: Trade | None = None
    note: str = ""

    @property
    def status(self):
        if self.fill:
            return "Simulated-filled"
        return "Triggered" if self.triggered is not None else "Planned"


@dataclass
class Plan:
    evidence: Evidence
    reason: str
    levels: list[Level]

    @property
    def filled(self):
        return sum(level.shares for level in self.levels if level.fill)

    @property
    def target(self):
        return sum(level.shares for level in self.levels)


@dataclass
class Replay:
    cursor: int
    plans: list[Plan] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    watchlist: set[str] = field(default_factory=set)

    def advance(self, market):
        next_day = self.cursor + 1
        if next_day >= len(market.days):
            return
        cash = ledger(market, next_day, self.trades)[-1].cash
        for plan in self.plans:
            symbol = plan.evidence.symbol
            close = market.days[next_day].closes[symbol]
            for level in plan.levels:
                if level.fill or close > level.limit:
                    continue
                if level.triggered is None:
                    level.triggered = next_day
                    level.note = "Close reached the limit. Eligible from the next session."
                    continue
                cost = level.shares * close
                if cost > cash:
                    level.note = "Waiting for enough simulated cash."
                    continue
                trade = Trade(next_day, symbol, level.shares, close)
                level.fill = trade
                level.note = ""
                self.trades.append(trade)
                cash -= cost
        self.cursor = next_day


def draft(evidence, reason, target, first_shares, first_limit, second_limit):
    reason = reason.strip()
    if not reason:
        raise ValueError("Add a reason for this plan.")
    if not 0 < first_shares < target:
        raise ValueError("Allocate at least one share to each of the two levels.")
    if not first_limit > second_limit > 0:
        raise ValueError("Set two positive limits, with the second below the first.")
    return Plan(evidence, reason, [
        Level(first_shares, first_limit), Level(target - first_shares, second_limit),
    ])


def dcf(fcff, growth, discount, terminal_growth, net_debt, shares):
    """USD inputs and output, end-of-year discounting, five forecast years."""
    if not (fcff > 0 and shares > 0 and growth > -1 and discount > terminal_growth >= 0):
        raise ValueError("Use positive cash flow and shares, and a discount rate above terminal growth.")
    forecast = [fcff * (1 + growth) ** year for year in range(1, 6)]
    pv = sum(cash / (1 + discount) ** year for year, cash in enumerate(forecast, 1))
    terminal = forecast[-1] * (1 + terminal_growth) / (discount - terminal_growth)
    return (pv + terminal / (1 + discount) ** 5 - net_debt) / shares
