"""Factor library and saved-study reader. The release shell supplies its panel."""

import hashlib
import json
from urllib.parse import urlencode

import pandas as pd
import streamlit as st

from .export import run_archive
from .factors import FACTORS
from .feature_set import FeatureSet
from .study import (
    COSTS, PROJECT, Config, baseline, bootstrap_mean, data_digest, export_config, import_config,
    run,
)


from .panel import from_release


DATA_DESCRIPTION = (
    "The generator builds market and sector shocks, issuer-specific volatility, and weak one-session "
    "reversal by subtracting 12% of the previous issuer innovation. Issuer volume has different typical "
    "levels. Fundamentals start at levels tied to opening market capitalisation, with issuer-specific "
    "growth and margins. No score is used to generate future returns. The simulation uses USD and a "
    "weekday calendar with no dividends or corporate actions. Filings lag quarter-end and roll forward "
    "to a weekday. Trailing figures require four published quarters and sales growth requires eight."
)


ROUTES = ("Start here", "Data & assumptions", "Factor library", "Compare & conclude")
GUIDED_FACTOR = "momentum_12_1"
GUIDED_INSTRUMENT = "SIM-EQ-001"


def _go(page):
    st.session_state["research_page"] = page


def _operations_link(factor_id, instrument, evidence_id):
    params = urlencode({"factor": factor_id, "instrument": instrument, "evidence": evidence_id})
    return f"/operations?{params}"


def _select_linked_evidence():
    factor = st.query_params.get("factor")
    instrument = st.query_params.get("instrument")
    evidence = st.query_params.get("evidence")
    request = (factor, instrument, evidence)
    if not any(request) or st.session_state.get("research_last_evidence_link") == request:
        return
    st.session_state["research_last_evidence_link"] = request
    _, _, sectors = _release_panel()
    if factor not in FACTORS or evidence != f"SIM-EVIDENCE-{factor}-V1" or instrument not in sectors.index:
        st.warning("This link does not identify an available factor evidence record.")
        return
    st.session_state.update(
        research_page="Factor library",
        research_factor=factor,
        research_evidence_instrument=instrument,
        research_next_run=baseline(factor),
    )


@st.cache_data(show_spinner=False)
def _study(panel, config, fingerprint):
    return run(panel, config, fingerprint)


def _percent(value):
    return f"{value:.2%}" if pd.notna(value) else "Unavailable"


def _number(value):
    return f"{value:.3f}" if pd.notna(value) else "Unavailable"


def render_reader(frame, values, source, lineage):
    """Render an already resolved run. A private adapter can supply verified source or None."""
    results, logic = st.columns([3, 2], gap="medium")
    with results:
        st.subheader("Saved results")
        split = st.radio("Evaluation period", ["Development", "Validation", "Test"],
                         index=2, horizontal=True, key="research_split")
        sample = frame.loc[frame["split"].eq(split)].set_index("signal_date")
        interval = bootstrap_mean(sample["rank_ic"])
        metrics = st.columns(2)
        metrics[0].metric("Mean Rank IC", _number(sample["rank_ic"].mean()))
        metrics[1].metric("Scored issuer coverage", _percent(sample["coverage"].mean()))
        if interval is not None:
            st.caption(f"95% block-bootstrap interval {_number(interval[0])} to {_number(interval[1])}. "
                       f"{sample['rank_ic'].count()} usable observations; four-period blocks.")
        else:
            st.caption("Too few defined Rank IC observations for the bootstrap interval.")
        st.markdown("**Rank IC over time**")
        if sample["rank_ic"].notna().any():
            st.line_chart(sample["rank_ic"])
        else:
            st.write("Rank IC is unavailable for this period.")
        st.markdown("**Average gross forward return by quintile**")
        st.bar_chart(sample[[f"Q{i}" for i in range(1, 6)]].mean().rename("Return"))
        st.caption("Q1 contains the highest scores. These are five-session diagnostic returns.")
    with logic:
        st.subheader("Original Python")
        if source is None:
            st.info("Original source is missing for this saved evaluation.")
        elif hashlib.sha256(source.encode()).hexdigest() != lineage.get("source_sha256"):
            st.error("Original source failed its saved-run integrity check.")
        else:
            st.code(source, language="python", line_numbers=True)
        st.caption("This function computes the factor score from information available at the signal date.")
        st.json(lineage["config"], expanded=True)
        st.caption(f"Run {lineage['run_id'][:16]} · Factor definition v{lineage['factor_version']}")
        with st.expander("Full run lineage"):
            st.json(lineage)
    with st.expander("Factor distribution and history"):
        selected = values.reindex(sample.index)
        observations = selected.stack()
        st.write(f"{len(observations):,} finite issuer-date scores in {split.lower()}.")
        if not observations.empty:
            bins = pd.cut(observations, bins=15).value_counts(sort=False)
            bins.index = [f"{item.mid:.4g}" for item in bins.index]
            st.bar_chart(bins.rename("Observations"), sort=False)
            issuers = list(selected.columns)
            linked_issuer = st.session_state.get("research_evidence_instrument")
            issuer = st.selectbox("Issuer score history", issuers,
                                  index=issuers.index(linked_issuer) if linked_issuer in issuers else 0)
            st.line_chart(selected[issuer].rename("Factor score"))
    with st.expander("Portfolio equity, drawdown & trading costs", expanded=True):
        st.caption("Equal-weight Q1 versus an equal-weight all-issuer benchmark. Both start at 1. "
                   "Costs apply to gross dollars traded, including initial entry. No exit fee is assumed at the boundary.")
        equity = (1 + sample[["net", "benchmark"]]).cumprod().rename(
            columns={"net": "Factor portfolio", "benchmark": "Benchmark"})
        equity.index = pd.DatetimeIndex(sample["exit_date"], name="Date")
        equity.loc[sample["entry_date"].iloc[0]] = 1.0
        equity = equity.sort_index()
        st.line_chart(equity)
        st.markdown("**Drawdown from running peak**")
        st.line_chart(equity / equity.cummax() - 1)
        st.caption(f"Average gross fraction traded per rebalance: {_percent(sample['traded_fraction'].mean())}. "
                   "It can exceed 100% when buys and sells are both counted.")
        sensitivity = {f"{cost} bps": (1 + sample["gross"]).mul(
            1 - sample["traded_fraction"] * cost / 10000).prod() - 1 for cost in COSTS}
        st.table(pd.Series({key: _percent(val) for key, val in sensitivity.items()},
                           name="Cumulative factor portfolio return").to_frame())


def _library(panel, fingerprint):
    st.header("Factor library")
    st.write("Find a factor, choose a saved evaluation, and read its Python beside the results.")
    st.button("Study inputs & timing", on_click=_go, args=("Data & assumptions",))
    search = st.text_input("Search factors", placeholder="Name, group or formula").strip().casefold()
    group = st.selectbox("Factor group", ["All groups", *dict.fromkeys(f.group for f in FACTORS.values())])
    choices = [
        key for key, f in FACTORS.items()
        if (group == "All groups" or f.group == group)
        and search in f"{key} {f.name} {f.group} {f.formula} {f.interpretation}".casefold()
    ]
    if not choices:
        st.info("No matching factors. Clear the search or choose another group.")
        return
    factor_id = st.selectbox("Factor", choices, format_func=lambda key: FACTORS[key].name, key="research_factor")
    factor = FACTORS[factor_id]
    st.write(factor.interpretation)
    st.markdown(f"**Computation** · {factor.formula}")
    variants = st.session_state.setdefault("research_variants", [])
    options = [baseline(factor_id), *[
        c for c in variants if c.factor == factor_id and c != baseline(factor_id)
    ]]
    selection_key = f"research_evaluation_{factor_id}"
    selected_run = st.session_state.pop("research_next_run", None)
    if selected_run in options:
        st.session_state[selection_key] = selected_run
    active = st.selectbox("Saved evaluation", options, format_func=lambda c:
                          f"{c.window or 'Reported'} lookback · {c.cost_bps} bps"
                          + (" · Prespecified baseline" if c == options[0] else " · Session run"),
                          key=selection_key)
    frame, values, source, lineage = _study(panel, active, fingerprint)
    render_reader(frame, values, source, lineage)
    st.download_button("Download run and original Python", run_archive(frame, source, lineage),
                       file_name=f"SIMULATED-{factor_id}-{lineage['run_id'][:12]}.zip")
    if lineage["evidence_id"]:
        instrument = st.session_state.get("research_evidence_instrument", GUIDED_INSTRUMENT)
        st.caption(f"Evidence {lineage['evidence_id']} · Fictional instrument {instrument}")
        st.link_button("Open this evidence in simulated Operations",
                       _operations_link(factor_id, instrument, lineage["evidence_id"]))
    with st.expander("Edit or reopen a configuration"):
        st.caption("Edits are drafts. Run a bounded configuration to add a session evaluation. "
                   "Configuration files carry parameters only.")
        upload = st.file_uploader("Reopen a SIMULATED JSON configuration", type=["json"])
        reopened = None
        if upload is not None:
            try:
                reopened = import_config(upload.getvalue(), fingerprint)
                if reopened.factor != factor_id:
                    st.info(f"Select {FACTORS[reopened.factor].name} to reopen this configuration.")
                    reopened = None
            except (ValueError, RecursionError) as error:
                st.error(f"Configuration could not be opened. {error}")
        base = reopened or active
        key = f"{factor_id}_{base.window}_{base.cost_bps}"
        window = st.selectbox("Lookback in sessions", factor.windows,
                              factor.windows.index(base.window), key=f"research_window_{key}",
                              format_func=lambda v: str(v) if v else "Published statements")
        cost = st.selectbox("Cost in basis points", COSTS, COSTS.index(base.cost_bps),
                            key=f"research_cost_{key}")
        draft = Config(factor_id, window, cost)
        st.download_button("Download configuration", export_config(draft, fingerprint),
                           file_name=f"SIMULATED-{factor_id}-config.json")
        if st.button("Run simulated evaluation"):
            _study(panel, draft, fingerprint)
            if draft not in options:
                variants.append(draft)
            if draft != active:
                st.session_state["research_next_run"] = draft
                st.rerun()
            st.success("Evaluation computed and displayed above.")


def _feature_builder(panel, fingerprint, sectors):
    with st.expander("Build a versioned feature set"):
        st.write("Choose evaluated or prespecified configurations, preview their rank redundancy, "
                 "then save a reusable design linked to the project and dataset.")
        uploaded = st.file_uploader("Reopen a downloaded SIMULATED feature set", type=["json"])
        if uploaded is not None and st.button("Load feature-set design"):
            try:
                restored = FeatureSet.reopen(uploaded.getvalue(), fingerprint)
            except (ValueError, RecursionError) as error:
                st.error(str(error))
            else:
                st.session_state["feature_set_saved"] = restored
                st.session_state["feature_set_factors"] = [c.factor for c in restored.configs]
                st.session_state["feature_set_lag"] = restored.lag
                st.session_state["feature_set_scale"] = restored.scale
                st.session_state["feature_set_winsor"] = restored.winsor
                st.session_state["feature_set_sector"] = restored.sector_neutral
                for config in restored.configs:
                    st.session_state[f"feature_set_config_{config.factor}"] = config
        selected = st.multiselect("Features", list(FACTORS), default=["momentum_12_1", "ker"],
                                  format_func=lambda key: FACTORS[key].name, key="feature_set_factors")
        saved = st.session_state.get("feature_set_saved")
        configs = []
        for key in selected:
            options = [Config(key, window, cost) for window in FACTORS[key].windows for cost in COSTS]
            first = baseline(key)
            configs.append(st.selectbox(
                f"{FACTORS[key].name} · configuration", options, options.index(first),
                format_func=lambda c: f"{c.window or 'Published statements'} · {c.cost_bps} bps",
                key=f"feature_set_config_{key}",
            ))
        lag = st.selectbox("Extra feature lag in sessions", [0, 1, 5], key="feature_set_lag")
        scale = st.selectbox("Cross-sectional scale", ["Percentile rank", "Z-score", "Raw"],
                             key="feature_set_scale")
        winsor = st.checkbox("Clip each date at the 5th and 95th percentiles", key="feature_set_winsor")
        neutral = st.checkbox("Subtract each issuer's sector mean", key="feature_set_sector")
        if configs:
            draft = FeatureSet(tuple(configs), lag, scale, winsor, neutral)
            if st.button("Save feature-set design"):
                st.session_state["feature_set_saved"] = saved = draft
            if st.button("Preview development-period transformations"):
                correlations = {}
                distributions = []
                for config in configs:
                    frame, values, _, _ = _study(panel, config, fingerprint)
                    dates = frame.loc[frame["split"].eq("Development"), "signal_date"]
                    name = FACTORS[config.factor].name
                    transformed = draft.transform(values, sectors).reindex(dates)
                    sample = values.reindex(dates)
                    for label, matrix in (("Raw", sample), ("Transformed", transformed)):
                        finite = matrix.stack()
                        distributions.append({"Factor": name, "Stage": label,
                                              "Missing": _percent(1 - len(finite) / matrix.size),
                                              "Median": _number(finite.median()),
                                              "5th percentile": _number(finite.quantile(.05)),
                                              "95th percentile": _number(finite.quantile(.95))})
                    correlations[name] = transformed.rank(axis=1, pct=True).stack()
                st.markdown("**Raw and transformed score distributions**")
                st.dataframe(pd.DataFrame(distributions), hide_index=True)
                st.markdown("**Transformed rank correlation**")
                st.dataframe(pd.DataFrame(correlations).corr().round(2))
            if saved != draft:
                st.caption("Draft differs from the saved design.")
        if saved is not None:
            payload = saved.export(fingerprint)
            st.caption(f"Saved design {json.loads(payload)['feature_set_id'][:16]}")
            st.download_button("Download saved feature-set design", payload,
                               file_name="SIMULATED-feature-set.json", mime="application/json")
        st.caption("This builder saves a design. The approved runner evaluates one factor at a time. "
                   "Combined-signal execution requires a separate study protocol.")


def _compare(panel, fingerprint, operations_url):
    st.header("Compare & conclude")
    st.write("Compare all ten prespecified baseline evaluations on the same holdout convention.")
    runs = {key: _study(panel, baseline(key), fingerprint)
            for key in FACTORS}
    rows = []
    ranks = {}
    for key, (frame, values, _, _) in runs.items():
        sample = frame.loc[frame["split"].eq("Test")].set_index("signal_date")
        interval = bootstrap_mean(sample["rank_ic"])
        name = FACTORS[key].name
        rows.append({"Factor": name, "Rank IC": _number(sample["rank_ic"].mean()),
                     "95% interval": " to ".join(map(_number, interval)) if interval else "Unavailable",
                     "Top–bottom return": _percent((sample["Q1"] - sample["Q5"]).mean()),
                     "Net portfolio": _percent((1 + sample["net"]).prod() - 1)})
        ranks[name] = values.reindex(sample.index).rank(axis=1, pct=True).stack()
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.markdown("**Factor rank correlation**")
    st.caption("Correlation of within-date issuer percentile ranks pooled across common test observations.")
    st.dataframe(pd.DataFrame(ranks).corr().round(2))
    st.write("The table includes every prespecified factor. Differences are descriptive and the intervals "
             "are pointwise. A factor can show positive Rank IC and still trail the benchmark after costs. "
             "Synthetic factor validity does not establish empirical alpha.")
    if operations_url:
        st.link_button("Continue to simulated Operations", operations_url)


@st.cache_data(show_spinner=False)
def _release_panel():
    from showcase.synthetic import generate

    instruments, prices, filings = generate()
    panel = from_release(prices, filings)
    return panel, data_digest(panel), instruments.set_index("instrument_id")["sector"]


def render():
    st.title("Equity factor research")
    _select_linked_evidence()
    page = st.radio("Research workflow", ROUTES, horizontal=True, key="research_page")
    panel, fingerprint, sectors = _release_panel()
    if page == "Start here":
        st.header("Do these signals rank next week’s returns?")
        st.write("Compare ten technical and fundamental factors on fictional equities. "
                 "Follow one signal from its inputs to a scored portfolio and its original Python.")
        st.write(f"**{panel.symbol.nunique()} fictional issuers** · **{panel.date.nunique():,} sessions** · **{len(FACTORS)} factors**")
        st.button("Review data & assumptions", on_click=_go, args=("Data & assumptions",))
        return
    if page == "Data & assumptions":
        st.header("Data & assumptions")
        st.write(f"{panel['symbol'].nunique()} fictional issuers · {panel['date'].nunique()} sessions · "
                 f"{panel['date'].min():%d %b %Y} to {panel['date'].max():%d %b %Y}")
        st.write(DATA_DESCRIPTION)
        st.write("Use the most recent filing published by the signal close. "
                 "Build scores at the close, enter at the following close and measure the next five "
                 "sessions. A common 252-session warm-up precedes development. Validation and Test "
                 "begin at the 60% and 80% session boundaries. Trades that would exit across a boundary are purged.")
        panel = panel.assign(filing_available=panel["available_on"].notna())
        coverage = panel.groupby("date")["filing_available"].mean().rename("Fraction with published filing")
        st.markdown("**Published filing coverage**")
        st.line_chart(coverage)
        closes = panel.pivot(index="date", columns="symbol", values="close")
        st.markdown("**Mean normalised close across all issuers**")
        st.line_chart(closes.div(closes.iloc[0]).mean(axis=1).rename("Mean normalised close"))
        calendar = closes.index
        st.caption(
            f"Development starts {calendar[252]:%d %b %Y} · Validation starts "
            f"{calendar[int(len(calendar) * .6)]:%d %b %Y} · Test starts "
            f"{calendar[int(len(calendar) * .8)]:%d %b %Y}"
        )
        st.caption(f"Project {PROJECT} · Dataset {fingerprint[:16]}")
        st.button("Open factor library", on_click=_go, args=("Factor library",))
    elif page == "Factor library":
        _library(panel, fingerprint)
        _feature_builder(panel, fingerprint, sectors)
        st.button("Compare all ten factors", on_click=_go, args=("Compare & conclude",))
    else:
        _compare(panel, fingerprint, _operations_link(
            GUIDED_FACTOR, GUIDED_INSTRUMENT, f"SIM-EVIDENCE-{GUIDED_FACTOR}-V1",
        ))
