"""Point-in-time factor study for a single credential-free synthetic panel."""

from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

from showcase.synthetic import DISCLOSURE, PROJECT_ID, SEED, VERSION

from .factors import FACTORS


PROJECT = PROJECT_ID
SCHEMA = "alpha-factory.simulated-factor-config.v1"
HOLD = 5
COSTS = (0, 10, 25)
FUNDAMENTALS = ["earnings_ttm", "book_equity", "sales_ttm", "sales_prior_ttm"]


@dataclass(frozen=True)
class Config:
    factor: str
    window: int
    cost_bps: int

    def __post_init__(self):
        if type(self.factor) is not str or self.factor not in FACTORS:
            raise ValueError("Choose one of the ten approved factors.")
        if type(self.window) is not int or self.window not in FACTORS[self.factor].windows:
            raise ValueError("Choose a prespecified lookback for this factor.")
        if type(self.cost_bps) is not int or self.cost_bps not in COSTS:
            raise ValueError("Choose 0, 10 or 25 basis points.")


def baseline(factor_id):
    return Config(factor_id, FACTORS[factor_id].windows[0], 10)


def export_config(config, data_sha):
    return json.dumps({"schema": SCHEMA, "status": "SIMULATED", "disclosure": DISCLOSURE, "project": PROJECT,
                       "data_sha256": data_sha, "config": asdict(config)}, indent=2)


def import_config(raw, data_sha):
    def unique_fields(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON field.")
        return result

    if len(raw) > 4096:
        raise ValueError("Configuration file exceeds 4 KB.")
    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    expected = {"schema": SCHEMA, "status": "SIMULATED", "disclosure": DISCLOSURE,
                "project": PROJECT, "data_sha256": data_sha}
    if not isinstance(payload, dict) or set(payload) != {*expected, "config"}:
        raise ValueError("Unexpected configuration format.")
    if any(payload[key] != value for key, value in expected.items()):
        raise ValueError("Configuration belongs to a different project or dataset.")
    fields = payload["config"]
    if not isinstance(fields, dict) or set(fields) != {"factor", "window", "cost_bps"}:
        raise ValueError("Unexpected configuration fields.")
    return Config(**fields)


def prepare(prices, filings):
    """Keep the actual publication timestamp for each as-of observation."""
    quotes = prices[["date", "symbol", "close", "volume", "shares"]].copy()
    reports = filings[["available_on", "symbol", *FUNDAMENTALS]].copy()
    for frame, date in ((quotes, "date"), (reports, "available_on")):
        frame[date] = pd.to_datetime(frame[date])
        if frame[[date, "symbol"]].isna().any().any() or frame.duplicated([date, "symbol"]).any():
            raise ValueError("Quote and filing keys must be nonempty and unique.")
    if quotes.empty or not np.isfinite(quotes[["close", "volume", "shares"]]).all().all():
        raise ValueError("Expected a finite synthetic quote panel.")
    if (quotes[["close", "shares"]] <= 0).any().any() or (quotes["volume"] < 0).any():
        raise ValueError("Invalid price, share count or volume.")
    return pd.merge_asof(quotes.sort_values(["date", "symbol"]),
                         reports.sort_values(["available_on", "symbol"]),
                         left_on="date", right_on="available_on", by="symbol",
                         allow_exact_matches=True)


def data_digest(panel):
    return hashlib.sha256(panel.to_csv(index=False, float_format="%.17g").encode()).hexdigest()


def scores(panel, config):
    factor = FACTORS[config.factor]
    values = []
    for symbol, history in panel.groupby("symbol"):
        history = history.set_index("date").sort_index()
        values.append(factor.compute(history, config.window).rename(symbol))
    return pd.concat(values, axis=1).sort_index().replace([np.inf, -np.inf], np.nan)


def bootstrap_mean(series):
    """Deterministic circular block interval over nonoverlapping five-session ICs."""
    values = series.dropna().to_numpy()
    if len(values) < 10:
        return None
    rng = np.random.default_rng(167)
    starts = rng.integers(len(values), size=(2000, (len(values) + 3) // 4))
    blocks = (starts[..., None] + np.arange(4)) % len(values)
    draws = values[blocks.reshape(2000, -1)[:, :len(values)]].mean(axis=1)
    return tuple(float(value) for value in np.quantile(draws, [0.025, 0.975]))


def run(panel, config, dataset_sha=None):
    values = scores(panel, config)
    price = panel.pivot(index="date", columns="symbol", values="close").reindex_like(values)
    if len(price) < 350 or price.isna().any().any():
        raise ValueError("The prespecified study requires a complete daily panel of at least 350 sessions.")
    if price.shape[1] < 10:
        raise ValueError("The prespecified study requires at least ten issuers.")
    starts = (252, int(len(price) * 0.60), int(len(price) * 0.80), len(price))
    if starts[1] <= starts[0] + HOLD:
        raise ValueError("The development period must extend past the common warm-up.")

    rows = []
    for split, start, stop in zip(("Development", "Validation", "Test"), starts, starts[1:]):
        previous = pd.Series(0.0, index=price.columns)
        benchmark_previous = previous.copy()
        for idx in range(start, stop - HOLD - 1, HOLD):
            entry, exit_ = idx + 1, idx + HOLD + 1
            returns = price.iloc[exit_] / price.iloc[entry] - 1
            signal = values.iloc[idx].dropna().sort_values(ascending=False, kind="stable")
            if len(signal) < 10:
                if rows and rows[-1]["split"] == split:
                    raise ValueError("Missing scores after the portfolio has entered this split.")
                continue
            ranks = signal.rank()
            target_ranks = returns.loc[signal.index].rank()
            ic = ranks.corr(target_ranks) if ranks.nunique() > 1 and target_ranks.nunique() > 1 else np.nan
            quintiles = np.array_split(signal.index.to_numpy(), 5)
            weights = pd.Series(0.0, index=price.columns)
            weights.loc[quintiles[0]] = 1 / len(quintiles[0])
            benchmark_weights = pd.Series(1 / len(price.columns), index=price.columns)
            traded = abs(weights - previous).sum()
            benchmark_traded = abs(benchmark_weights - benchmark_previous).sum()
            gross = (weights * returns).sum()
            benchmark = returns.mean()
            row = {"split": split, "signal_date": price.index[idx], "entry_date": price.index[entry],
                   "exit_date": price.index[exit_], "coverage": len(signal) / len(returns),
                   "rank_ic": ic, "traded_fraction": traded, "gross": gross,
                   "net": (1 - traded * config.cost_bps / 10000) * (1 + gross) - 1,
                   "benchmark": (1 - benchmark_traded * config.cost_bps / 10000) * (1 + benchmark) - 1}
            for group, members in enumerate(quintiles, start=1):
                row[f"Q{group}"] = returns.loc[members].mean()
            rows.append(row)
            previous = weights * (1 + returns) / (1 + gross)
            benchmark_previous = benchmark_weights * (1 + returns) / (1 + benchmark)
    result = pd.DataFrame(rows)
    if result.empty or "Test" not in set(result["split"]):
        raise ValueError("Insufficient holdout observations.")
    source = inspect.getsource(FACTORS[config.factor].compute)
    source_sha = hashlib.sha256(source.encode()).hexdigest()
    evaluator_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    registry_sha = hashlib.sha256(Path(inspect.getfile(FACTORS[config.factor].compute)).read_bytes()).hexdigest()
    data_sha = dataset_sha or data_digest(panel)
    lineage = {"schema": "alpha-factory.simulated-factor-run.v1", "status": "SIMULATED",
               "disclosure": DISCLOSURE, "project": PROJECT, "dataset_version": VERSION,
               "seed": SEED, "config": asdict(config), "factor_version": 1,
               "source_sha256": source_sha, "registry_sha256": registry_sha,
               "evidence_id": f"SIM-EVIDENCE-{config.factor}-V1" if config == baseline(config.factor) else None,
               "evaluator_sha256": evaluator_sha, "data_sha256": data_sha,
               "numpy": np.__version__, "pandas": pd.__version__, "hold_sessions": HOLD}
    lineage["run_id"] = hashlib.sha256(json.dumps(lineage, sort_keys=True).encode()).hexdigest()
    return result, values, source, lineage
