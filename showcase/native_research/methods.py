"""Source-linked explanations of the exact public dataset and selected evaluation."""

from functools import lru_cache

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from showcase.research.factors import FACTORS
from showcase.research.panel import from_release
from showcase.research.study import HOLD
from showcase.synthetic import generate

from .learner import findings, replay_prefix, test_period


REPOSITORY = "https://github.com/Imnotcooking/alpha-factory/blob/main/"
STAGES = (
    "Inputs", "Data quality", "Publication timing", "Features", "Evaluation",
    "Accounting & costs", "Results", "Interpretation", "Simulated monitoring",
)


def source_links(*paths):
    links = " · ".join(f"[{label}]({REPOSITORY}{path})" for label, path in paths)
    st.markdown(links)


def table(frame):
    st.dataframe(frame, hide_index=True, width="stretch")


def sample_period(rows):
    return test_period(rows).iloc[0]


@lru_cache(maxsize=1)
def input_diagnostics():
    """Summarize the generated inputs and exercise rejection on teaching copies."""
    issuers, prices, filings = generate()
    registered = issuers["instrument_id"]
    price_columns = ["date", "instrument_id", "close", "volume"]
    filing_columns = ["period_end", "published_at", "instrument_id", "shares_outstanding"]
    diagnostics = pd.DataFrame([
        {
            "Input": "Issuer register",
            "Rows": len(issuers),
            "Missing required rows": int(issuers.isna().any(axis=1).sum()),
            "Extra duplicate keys": int(registered.duplicated().sum()),
            "Invalid values": int(issuers["currency"].ne("USD").sum()),
        },
        {
            "Input": "Daily quotes",
            "Rows": len(prices),
            "Missing required rows": int(prices[price_columns].isna().any(axis=1).sum()),
            "Extra duplicate keys": int(prices.duplicated(["date", "instrument_id"]).sum()),
            "Invalid values": int((~np.isfinite(prices[["close", "volume"]]).all(axis=1)
                                   | prices["close"].le(0) | prices["volume"].lt(0)).sum()),
        },
        {
            "Input": "Quarterly reports",
            "Rows": len(filings),
            "Missing required rows": int(filings.isna().any(axis=1).sum()),
            "Extra duplicate keys": int(filings.duplicated(["published_at", "instrument_id"]).sum()),
            "Invalid values": int((filings["published_at"].le(filings["period_end"])
                                   | ~np.isfinite(filings["shares_outstanding"])
                                   | filings["shares_outstanding"].le(0)).sum()),
        },
    ])
    identity = sum(int((~frame["instrument_id"].isin(registered)).sum()) for frame in (prices, filings))
    quote_sample = prices.head(2).copy()
    duplicate = pd.concat([quote_sample, quote_sample.iloc[[0]]], ignore_index=True)
    invalid = quote_sample.copy()
    invalid.loc[invalid.index[0], "close"] = -1
    failures = []
    for label, damaged in (("Duplicate date and instrument", duplicate), ("Negative close", invalid)):
        try:
            from_release(damaged, filings)
        except ValueError as error:
            failures.append({"Teaching fixture": label, "Input rows": len(damaged), "Evaluator response": str(error)})
    return diagnostics, identity, pd.DataFrame(failures)


def coverage_steps(scores, signal_date):
    availability = scores.loc[:signal_date].notna()
    current = availability.iloc[-1]
    no_prior_score = (~availability.any()).sum()
    unavailable_today = (~current).sum() - no_prior_score
    total = len(current)
    eligible = int(current.sum())
    return pd.DataFrame([
        ("Fixed universe", 0, total, total),
        ("No finite score yet", total - no_prior_score, total, -no_prior_score),
        ("Previously scored, missing now", eligible, total - no_prior_score, -unavailable_today),
        ("Scored on signal date", 0, eligible, eligible),
    ], columns=["Stage", "From", "To", "Issuer count or change"])


def gross_to_net(period, cost_bps):
    gross = float(period["gross"])
    net = float(period["net"])
    cost_fraction = float(period["traded_fraction"]) * cost_bps / 10_000
    return pd.DataFrame([
        ("Gross return", 0.0, gross, gross),
        ("Cost effect", gross, net, -cost_fraction * (1 + gross)),
        ("Net return", 0.0, net, net),
    ], columns=["Stage", "From", "To", "Return or change"])


def bridge(frame, value, fmt):
    labels = frame["Stage"].tolist()
    chart = alt.Chart(frame).mark_bar().encode(
        y=alt.Y("Stage:N", title=None, sort=labels),
        x=alt.X("From:Q", title=value, axis=alt.Axis(format=fmt)),
        x2="To:Q",
        color=alt.Color("Stage:N", legend=None, sort=labels),
        tooltip=[alt.Tooltip("Stage:N"), alt.Tooltip(f"{value}:Q", format=fmt)],
    ).properties(height=120)
    st.altair_chart(chart, width="stretch")
    table(frame[["Stage", value]].style.format({value: "{:.4%}"} if fmt == ".2%" else {}))


def dates(rows, scores):
    evaluated = (rows.groupby("split", sort=False)
                 .agg(Start=("signal_date", "min"), End=("exit_date", "max"), Periods=("split", "size"))
                 .reset_index().rename(columns={"split": "Split"}))
    warmup = pd.DataFrame([{
        "Split": "Shared warm-up", "Start": scores.index[0], "End": scores.index[251], "Periods": 0,
    }])
    bands = pd.concat([warmup, evaluated], ignore_index=True)
    chart = alt.Chart(bands).mark_bar().encode(
        y=alt.Y("Split:N", sort=bands["Split"].tolist(), title=None),
        x=alt.X("Start:T", title="Dates represented in this run"), x2="End:T",
        color=alt.Color("Split:N", legend=None),
        tooltip=["Split", alt.Tooltip("Start:T", format="%Y-%m-%d"),
                 alt.Tooltip("End:T", format="%Y-%m-%d"), "Periods"],
    ).properties(height=130)
    st.altair_chart(chart, width="stretch")
    table(bands)
    period = sample_period(rows)
    timeline = pd.DataFrame({
        "Event": ["Observe and rank", "Enter at close", "Exit at close"],
        "Date": [period["signal_date"], period["entry_date"], period["exit_date"]],
    })
    chart = alt.Chart(timeline).mark_point(filled=True, size=95).encode(
        x=alt.X("Date:T", title="First evaluated test window"),
        y=alt.Y("Event:N", title=None, sort=timeline["Event"].tolist()),
        tooltip=["Event", alt.Tooltip("Date:T", format="%Y-%m-%d")],
    ).properties(height=100)
    st.altair_chart(chart, width="stretch")
    table(timeline)


def render(panel, bundle, *, initial="Inputs", key, choices=STAGES):
    """Render one stage of the chosen evaluation without running another study."""
    rows, scores, source, lineage = bundle
    config = lineage["config"]
    factor = FACTORS[config["factor"]]
    st.subheader("How this run is built")
    st.caption(f"{lineage['dataset_version']} · Seed {lineage['seed']} · {factor.name} · "
               f"{config['window']} sessions of lookback · {config['cost_bps']} bps")
    st.code(lineage["run_id"], language=None, wrap_lines=True)
    st.caption("Inputs → quality → publication timing → features → evaluation → costs → results → interpretation → monitoring")
    stage = (st.selectbox("Pipeline stage", choices, index=choices.index(initial), key=key)
             if len(choices) > 1 else initial)
    period = sample_period(rows)
    signal_date = period["signal_date"]

    if stage == "Inputs":
        issuers, prices, filings = generate()
        st.write("Start with a seeded issuer register, daily closes in USD per share, share volume, and quarterly filings. "
                 "The same seed and generator recreate the same rows.")
        table(issuers.head(2))
        table(prices.head(2))
        table(filings[["instrument_id", "period_end", "published_at", "net_income"]].head(2))
        st.caption(f"{len(issuers)} fictional issuers · {len(prices):,} quote rows · {len(filings):,} filing rows. "
                   "The fixed universe uses weekdays including exchange holidays. It has no delistings, "
                   "corporate actions, currency conversion or provider revisions.")
        source_links(("Generator", "showcase/synthetic.py"), ("Input contract", "showcase/CONTRACT.md"))
    elif stage == "Data quality":
        diagnostics, unknown, failures = input_diagnostics()
        st.write("Inspect key integrity, missing values, units and domains before evaluating a factor. "
                 "Duplicate evaluator keys and invalid mandatory quotes stop preparation. "
                 "The identity and currency counts below are additional read-only diagnostics.")
        table(diagnostics)
        st.caption(f"{unknown:,} quote or filing rows with an unknown issuer. "
                   f"{len(panel):,} of {diagnostics.loc[1, 'Rows']:,} quotes retained after validation and alignment. "
                   f"{panel['available_on'].isna().sum():,} retained rows have no available report. "
                   f"{panel['earnings_ttm'].isna().sum():,} retained rows have no aligned trailing earnings.")
        st.write("Separate teaching fixtures exercise the actual rejection rules. No fixture rows enter this run.")
        table(failures)
        st.caption("The generated panel needs no deduplication, imputation, corporate-action adjustment or FX cleaning. "
                   "Invalid fixture input is rejected before an output panel is returned.")
        source_links(("Validation and joins", "showcase/research/study.py"), ("Adapter", "showcase/research/panel.py"),
                     ("Evaluation checks", "showcase/tests"))
    elif stage == "Publication timing":
        _, prices, filings = generate()
        issuer = scores.columns[0]
        relevant = filings.loc[filings["instrument_id"].eq(issuer)]
        before = prices.loc[prices["instrument_id"].eq(issuer) & prices["date"].eq(signal_date)]
        aligned = panel.loc[panel["symbol"].eq(issuer) & panel["date"].eq(signal_date)]
        cutoff = aligned["available_on"].iloc[0]
        reports = pd.concat([relevant.loc[relevant["published_at"].eq(cutoff)],
                             relevant.loc[relevant["published_at"].gt(signal_date)].head(1)])
        st.write("Convert dates to a common representation, sum four reported quarters for trailing earnings and sales, "
                 "and select the latest report with publication date at or before the quote date.")
        table(before)
        table(reports[["period_end", "published_at", "net_income"]])
        table(aligned[["date", "symbol", "close", "available_on", "earnings_ttm", "shares"]])
        st.caption(f"{int(panel['available_on'].gt(panel['date']).sum()):,} joined quotes use future publications. "
                   "The later filing shown above is unavailable at the sample signal. "
                   "Synthetic reporting delays illustrate as-of joins. Historical vendor revisions and intraday release times require separate evidence.")
        source_links(("Panel transformation", "showcase/research/panel.py"), ("As-of join", "showcase/research/study.py"))
    elif stage == "Features":
        st.write(f"{factor.name} · {factor.formula}. {factor.interpretation}")
        st.caption("The rule uses the selected lookback where applicable. Fundamental features use the published statements "
                   "shown in Publication timing. Non-finite feature values produce unavailable scores.")
        ranked = scores.loc[signal_date].sort_values(ascending=False, kind="stable").rename("Score").rename_axis("Issuer")
        issuer = ranked.index[0]
        issuer_rows = panel.loc[panel["symbol"].eq(issuer)].set_index("date").loc[:signal_date]
        if config["factor"] == "momentum_12_1":
            feature_inputs = issuer_rows[["close"]].iloc[[-config["window"] - 1, -22]]
        elif factor.group == "Fundamentals":
            feature_inputs = issuer_rows[["close", "available_on", "earnings_ttm", "sales_ttm",
                                          "sales_prior_ttm", "book_equity", "shares"]].tail(1)
        else:
            feature_inputs = issuer_rows[["close", "volume"]].tail(3)
        st.caption(f"Input sample for {issuer}")
        table(feature_inputs.reset_index())
        table(ranked.head().reset_index())
        bridge(coverage_steps(scores, signal_date), "Issuer count or change", "d")
        st.caption(f"Coverage on {signal_date:%Y-%m-%d} is {period['coverage']:.1%}. "
                   "The waterfall shows observed availability through that date. The evaluator also omits the first 252 sessions for shared warm-up.")
        st.code(source, language="python")
        source_links(("Factor registry", "showcase/research/factors.py"), ("Score cleanup and minimum coverage", "showcase/research/study.py"))
    elif stage == "Evaluation":
        st.write("Evaluate chronologically in development, validation and test. The fixed boundaries begin at session index 252, "
                 "then 60% and 80% of the panel. The charts show actual evaluated dates inside these boundaries.")
        dates(rows, scores)
        st.caption(f"Score at the close, enter at the next close and hold {HOLD} sessions. Each window stays within its split. "
                   "The shared warm-up and the split boundaries are the implemented timing controls. "
                   "There is no separate purge or embargo algorithm. Reserve test results for final review. "
                   "Changing assumptions creates a separately identified run on the same split dates.")
        source_links(("Window construction", "showcase/research/study.py"), ("Timing and accounting checks", "qa/admissions/reconcile.py"))
    elif stage == "Accounting & costs":
        st.write("Buy the equal-weight top score quintile in the return model. The benchmark equally weights the full universe. "
                 "At each rebalance, compare target weights with weights drifted by the prior returns. Each split starts from zero holdings.")
        st.code("traded = sum(abs(target_weight - drifted_weight))\n"
                "net_return = (1 - traded × cost_bps / 10,000) × (1 + gross_return) - 1", language=None)
        bridge(gross_to_net(period, config["cost_bps"]), "Return or change", ".2%")
        st.caption(f"First test window · turnover {period['traded_fraction']:.1%} of modeled capital · "
                   f"after-cost benchmark {period['benchmark']:.2%}. "
                   "Research uses fractional weights and compounded returns. The separate Operations replay accounts for whole shares and cash; "
                   "it does not translate the Research quintile into orders.")
        source_links(("Research weights and costs", "showcase/research/study.py"),
                     ("Operations cash and fills", "showcase/native_operations/lib/operations-replay.ts"))
    elif stage == "Results":
        summary = findings(rows)
        _, curve = replay_prefix(rows, summary["periods"])
        drawdown = (curve["Factor portfolio"] / curve["Factor portfolio"].cummax() - 1).min()
        table(pd.DataFrame([{
            "Test windows": summary["periods"], "Mean rank IC": summary["rank_ic"],
            "Average coverage": summary["coverage"], "Net portfolio": summary["portfolio"],
            "Net benchmark": summary["benchmark"], "Max drawdown": drawdown,
        }]).style.format({"Mean rank IC": "{:.4f}", "Average coverage": "{:.1%}",
                         "Net portfolio": "{:.2%}", "Net benchmark": "{:.2%}", "Max drawdown": "{:.2%}"}))
        st.write("Rank IC is a correlation between factor ranks and subsequent issuer return ranks. "
                 "Drawdown is the largest decline from a prior peak on the after-cost test path. The circular block bootstrap resamples consecutive windows to reflect local dependence.")
        interval = summary["interval"]
        if interval:
            st.caption(f"95% rank IC interval from four-window blocks and 2,000 draws: [{interval[0]:.4f}, {interval[1]:.4f}].")
        st.caption("The interval describes this simulation and does not establish robustness to other universes or market regimes.")
        with st.expander("Dataset, configuration and source identity"):
            st.json(lineage)
        source_links(("Bootstrap", "showcase/research/study.py"), ("Summary", "showcase/native_research/learner.py"))
    elif stage == "Interpretation":
        summary = findings(rows)
        st.write(f"Read rank association and portfolio performance together. In this holdout, mean rank IC was "
                 f"{summary['rank_ic']:.4f}. The portfolio compounded to {summary['portfolio']:+.2%} after modeled costs "
                 f"against {summary['benchmark']:+.2%} for the benchmark.")
        st.caption("Use the run-linked draft and study report to record observations and limitations. "
                   "Public drafts are session-only. Export a draft to keep it and reopen it against its matching run. "
                   "The private workspace manages its own persistent notes.")
        source_links(("Interpretation validation", "showcase/native_research/learner.py"),
                     ("Draft and report UI", "showcase/native_research/pages.py"))
    else:
        revealed, curve = replay_prefix(rows, 1)
        table(revealed[["entry_date", "exit_date", "net", "benchmark"]])
        st.line_chart(curve)
        st.write("Forward Studies reveals already computed test windows in order. It does not re-estimate the factor or use live prices. "
                 "The guided Operations plan is a separate historical simulation linked to curated baseline evidence.")
        st.caption(f"Evidence: {lineage['evidence_id'] or 'Session evaluation; no published plan evidence'}. Trading off.")
        source_links(("Research replay", "showcase/native_research/learner.py"),
                     ("Cross-app evidence contract", "showcase/native_integration/CONTRACT.md"))
    st.caption("Simulated data · Educational demonstration")
