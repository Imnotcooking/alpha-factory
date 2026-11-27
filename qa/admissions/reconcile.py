"""Independently reconcile the public synthetic result payloads."""

import hashlib
import io
import json
import zipfile
from collections import Counter
from dataclasses import asdict

import numpy as np
import pandas as pd

from showcase.operations.fixtures import build_market, initial_replay
from showcase.operations.model import ledger
from showcase.research.factors import FACTORS
from showcase.research.panel import from_release
from showcase.research.study import Config, baseline, data_digest, run
from showcase.research.export import run_archive
from showcase.synthetic import generate


def verify_run(panel, closes, data_sha, config):
    frame, scores, source, lineage = run(panel, config, data_sha)
    assert lineage["config"] == asdict(config)
    assert lineage["data_sha256"] == data_sha
    assert hashlib.sha256(source.encode()).hexdigest() == lineage["source_sha256"]
    identity = {key: value for key, value in lineage.items() if key != "run_id"}
    assert hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() == lineage["run_id"]

    for _, sample in frame.groupby("split"):
        previous = pd.Series(0.0, index=closes.columns)
        benchmark_previous = previous.copy()
        for row in sample.itertuples():
            ranked = scores.loc[row.signal_date].dropna().sort_values(ascending=False, kind="stable")
            returns = closes.loc[row.exit_date].div(closes.loc[row.entry_date]).sub(1)
            assert closes.index.get_loc(row.entry_date) == closes.index.get_loc(row.signal_date) + 1
            assert closes.index.get_loc(row.exit_date) == closes.index.get_loc(row.entry_date) + 5
            np.testing.assert_allclose(row.coverage, len(ranked) / len(returns))
            rank_ic = ranked.rank().corr(returns.reindex(ranked.index).rank())
            np.testing.assert_allclose(row.rank_ic, rank_ic, atol=1e-12)
            groups = np.array_split(ranked.index.to_numpy(), 5)
            for position, group in enumerate(groups, start=1):
                np.testing.assert_allclose(getattr(row, f"Q{position}"), returns.loc[group].mean())
            target = previous * 0
            target.loc[groups[0]] = 1 / len(groups[0])
            benchmark_target = pd.Series(1 / len(returns), index=returns.index)
            turnover = target.sub(previous).abs().sum()
            benchmark_turnover = benchmark_target.sub(benchmark_previous).abs().sum()
            gross = returns.loc[groups[0]].mean()
            factor_net = (1 + gross) * (1 - turnover * config.cost_bps / 10000) - 1
            benchmark_net = (1 + returns.mean()) * (1 - benchmark_turnover * config.cost_bps / 10000) - 1
            np.testing.assert_allclose(
                [row.traded_fraction, row.gross, row.net, row.benchmark],
                [turnover, gross, factor_net, benchmark_net],
                atol=1e-12,
            )
            previous = target.mul(1 + returns).div(1 + gross)
            benchmark_previous = benchmark_target.mul(1 + returns).div(1 + returns.mean())

    with zipfile.ZipFile(io.BytesIO(run_archive(frame, source, lineage))) as archive:
        assert all(name.startswith("SIMULATED-") for name in archive.namelist())
        assert json.loads(archive.read("SIMULATED-run.json")) == lineage
        assert archive.read("SIMULATED-factor.py") == source.encode()
        assert hashlib.sha256(archive.read("SIMULATED-evaluator.py")).hexdigest() == lineage["evaluator_sha256"]
        data = pd.read_csv(archive.open("SIMULATED-periods.csv"))
        assert set(data["status"]) == {"SIMULATED"}
        np.testing.assert_allclose(data["net"], frame["net"], atol=1e-12)
    test = frame[frame["split"] == "Test"]
    return {
        "factor": config.factor,
        "run": lineage["run_id"],
        "source": lineage["source_sha256"],
        "periods": len(frame),
        "test_mean_rank_ic": round(float(test["rank_ic"].mean()), 3),
        "test_rank_ic_by_date": {
            row.signal_date.date().isoformat(): float(row.rank_ic)
            for row in test.itertuples() if pd.notna(row.rank_ic)
        },
        "test_net_return": float((1 + test["net"]).prod() - 1),
    }


def verify_operations():
    market, closes, _ = build_market()
    replay = initial_replay(market, closes)
    replay.advance(market)
    trades = (*market.trades, *replay.trades)
    snapshots = ledger(market, replay.cursor, replay.trades)
    benchmark = closes.loc[market.days[0].date.isoformat():]
    benchmark = (1 + benchmark.pct_change().mean(axis=1).fillna(0)).cumprod()

    for index, snapshot in enumerate(snapshots):
        day = market.days[index]
        posted = [trade for trade in trades if trade.day <= index]
        quantities = Counter()
        for trade in posted:
            quantities[trade.symbol] += trade.shares
        cash = market.capital - sum(trade.shares * trade.price + trade.fee for trade in posted)
        holdings = sum(shares * day.closes[symbol] for symbol, shares in quantities.items())
        assert snapshot.cash == cash
        assert {position.symbol: position.shares for position in snapshot.positions} == {
            symbol: shares for symbol, shares in quantities.items() if shares
        }
        assert snapshot.nav == cash + holdings
        assert snapshot.realized + snapshot.unrealized == snapshot.nav - market.capital
        np.testing.assert_allclose(day.benchmark, benchmark.loc[day.date.isoformat()])
    return {
        "sessions": len(snapshots),
        "date": snapshots[-1].date.isoformat(),
        "cash_cents": snapshots[-1].cash,
        "nav_cents": snapshots[-1].nav,
        "trades": len(trades),
    }


def main():
    _, prices, statements = generate()
    panel = from_release(prices, statements)
    published = panel["available_on"].notna()
    assert (panel.loc[published, "available_on"] <= panel.loc[published, "date"]).all()
    closes = prices.pivot(index="date", columns="instrument_id", values="close")
    data_sha = data_digest(panel)
    configurations = [baseline(factor_id) for factor_id in FACTORS]
    initial = configurations[0]
    # Repricing costs should retain source identity and produce a distinct run identity.
    configurations.append(Config(initial.factor, initial.window, 25))
    results = [verify_run(panel, closes, data_sha, config) for config in configurations]
    assert len({result["run"] for result in results}) == 11
    assert results[0]["source"] == results[-1]["source"]
    assert results[0]["test_net_return"] != results[-1]["test_net_return"]
    print(json.dumps({"research": results, "operations": verify_operations()}, indent=2))


if __name__ == "__main__":
    main()
