"""Session-scoped Operations dashboard for the public showcase."""

import csv
from datetime import timedelta
from io import StringIO

import altair as alt
import pandas as pd
import streamlit as st

from showcase.synthetic import DISCLOSURE

from .fixtures import (
    FACTORS, GUIDED_FACTOR, GUIDED_SYMBOL, build_market, evidence_id, initial_replay, momentum_at,
)
from .model import dcf, draft, ledger, risk

PREFIX = "admissions_ops."
VIEWS = ["Home", "Holdings & risk", "Equity research", "Watchlist", "Plans", "Calendar & journal"]


@st.cache_data(show_spinner=False)
def _inputs():
    return build_market()


def _usd(cents):
    sign = "-" if cents < 0 else ""
    return f"{sign}${abs(float(cents)) / 100:,.2f}"


def _percent(value):
    return "Unavailable" if value is None else f"{value:.2%}"


def _curve(history, days):
    opening = history[0].nav
    data = pd.DataFrame({
        "Session": [row.date for row in history],
        "Portfolio": [100 * row.nav / opening for row in history],
        "Equal-weight benchmark": [100 * day.benchmark for day in days[:len(history)]],
    })
    data["Session"] = pd.to_datetime(data["Session"])
    data["Disclosure"] = DISCLOSURE
    lines = data.melt(["Session", "Disclosure"], var_name="Series", value_name="Indexed value")
    series = alt.Chart(lines).mark_line(strokeWidth=2).encode(
        x=alt.X("Session:T", title=None),
        y=alt.Y("Indexed value:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", legend=alt.Legend(orient="bottom", title=None)),
    )
    # A full-height target for each session makes both values reachable anywhere in the plot.
    midpoint = data["Session"] + (data["Session"].shift(-1) - data["Session"]) / 2
    data["Start"] = midpoint.shift(1).fillna(data["Session"])
    data["End"] = midpoint.fillna(data["Session"])
    targets = alt.Chart(data).mark_rect(fillOpacity=0, strokeOpacity=0, color="transparent").encode(
        x="Start:T", x2="End:T",
        tooltip=[
            alt.Tooltip("Session:T", format="%d %b %Y"),
            alt.Tooltip("Portfolio:Q", format=".2f"),
            alt.Tooltip("Equal-weight benchmark:Q", format=".2f"),
        ],
    )
    chart = (series + targets).properties(height=190, title=DISCLOSURE)
    st.altair_chart(chart, width="stretch", theme=None)
    st.caption("Indexed to 100 at replay opening. Benchmark equally weights all 48 fictional issuers, "
               "rebalances daily and excludes costs. The portfolio includes idle cash and ledger fees.")


def _table(rows):
    st.dataframe(rows, hide_index=True, width="stretch")


def _monitor(replay, market):
    if not replay.plans:
        st.info("No plans yet. Open Equity research to draft one.")
        return
    for number, plan in enumerate(replay.plans, 1):
        with st.container(border=True):
            st.markdown(f"**Plan {number} · {plan.evidence.symbol}**")
            st.write(f"{plan.filled} of {plan.target} additional shares simulated-filled")
            st.progress(plan.filled / plan.target)
            st.caption(plan.reason)
            st.markdown(f"[Research evidence · {plan.evidence.title}]({plan.evidence.url})")
            for level in plan.levels:
                dates = ""
                if level.triggered is not None:
                    dates = f" · Triggered {market.days[level.triggered].date}"
                if level.fill:
                    dates += (f" · Filled {market.days[level.fill.day].date} "
                              f"at {level.fill.price / 100:,.2f} USD/share")
                st.markdown(f"**{level.status}** · {level.shares} shares at "
                            f"{level.limit / 100:,.2f} USD/share or lower{dates}")
                if level.note:
                    st.caption(level.note)


def _home(history, market, replay):
    snapshot = history[-1]
    first, second, third = st.columns(3)
    first.metric("Portfolio NAV", _usd(snapshot.nav))
    second.metric("Cash", _usd(snapshot.cash))
    third.metric("Total P&L", _usd(snapshot.nav - market.capital))
    st.subheader("Portfolio and benchmark")
    _curve(history, market.days)
    st.subheader("Plan monitoring")
    _monitor(replay, market)


def _holdings(history, market, replay, instruments):
    snapshot = history[-1]
    st.subheader("Holdings and P&L")
    left, right = st.columns(2)
    left.metric("Realized P&L", _usd(snapshot.realized))
    right.metric("Unrealized P&L", _usd(snapshot.unrealized))
    if snapshot.positions:
        _table([{
            "Issuer": instruments[position.symbol].name,
            "Shares": position.shares,
            "Close": _usd(position.close),
            "Market value": _usd(position.value),
            "Cost basis": _usd(position.basis),
            "Unrealized P&L": _usd(position.unrealized),
        } for position in snapshot.positions])
    else:
        st.info("The portfolio holds only cash on this session.")
    st.caption("NAV is cash plus closing market value. Total P&L is NAV less opening capital. "
               "Average-cost basis includes purchase fees. USD values are rounded for display.")
    st.subheader("Portfolio risk")
    drawdown, volatility = risk(history)
    left, right = st.columns(2)
    left.metric("Max drawdown", _percent(min(drawdown)))
    right.metric("Annualized daily volatility", _percent(volatility))
    st.caption("Running peak-to-trough loss and sample standard deviation of weekday returns × √252, "
               "since opening. No external flows after initial funding.")
    exposures = {}
    for position in snapshot.positions:
        sector = instruments[position.symbol].sector
        exposures[sector] = exposures.get(sector, 0) + position.value
    exposures["Cash"] = snapshot.cash
    _table([{"Exposure": sector, "Weight in NAV": _percent(value / snapshot.nav)}
            for sector, value in sorted(exposures.items(), key=lambda item: -item[1])])
    st.subheader("Transactions")
    st.caption(f"Opening cash contribution · {market.days[0].date} · {_usd(market.capital)}")
    trades = sorted((*market.trades, *replay.trades), key=lambda trade: trade.day)
    records = [{
        "Session": market.days[trade.day].date.isoformat(), "Instrument": trade.symbol,
        "Signed shares": trade.shares, "Price (USD/share)": f"{trade.price / 100:.2f}",
        "Fee (USD)": f"{trade.fee / 100:.2f}",
        "Cash movement (USD)": f"{(-trade.shares * trade.price - trade.fee) / 100:.2f}",
    } for trade in trades if trade.day <= replay.cursor]
    _table(records)
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=["Disclosure", "Fictional account", "Dataset", *records[0]])
    writer.writeheader()
    for record in records:
        writer.writerow({"Disclosure": DISCLOSURE, "Fictional account": market.account, "Dataset": market.version,
                         **record})
    st.download_button("Download simulated trades (CSV)", output.getvalue(),
                       file_name=f"SIMULATED-{market.account}-trades.csv", mime="text/csv")


def _valuation(fundamentals, symbol, session, close):
    statements = fundamentals[(fundamentals.instrument_id == symbol)
                              & (fundamentals.published_at <= pd.Timestamp(session))]
    trailing = statements.sort_values("period_end").tail(4)
    st.subheader("Fictional DCF scenario")
    if len(trailing) != 4:
        st.info("Valuation requires four published synthetic quarters.")
        return
    sales = trailing.sales.sum()
    shares = trailing.iloc[-1].shares_outstanding
    st.write(f"Trailing sales **${sales / 1e6:,.1f}m** · Shares outstanding **{shares / 1e6:,.2f}m**")
    with st.expander("Valuation assumptions and sensitivity"):
        st.caption("This scenario estimates free cash flow to the firm from trailing sales. "
                   "Hypothetical net debt is zero. Five year-end cash flows and a perpetuity are discounted to the replay date.")
        margin = st.slider("Starting free cash flow margin (%)", 1, 25, 10, key=PREFIX + "margin")
        growth = st.slider("Five-year annual cash flow growth (%)", -5, 20, 5, key=PREFIX + "growth")
        discount = st.slider("Discount rate (%)", 5, 20, 10, key=PREFIX + "discount")
        terminal_growth = st.slider("Terminal growth (%)", 0, 4, 2, key=PREFIX + "terminal")
        value = dcf(sales * margin / 100, growth / 100, discount / 100, terminal_growth / 100, 0, shares)
        st.metric("Scenario value per share", f"${value:,.2f}")
        st.caption(f"Replay close {_usd(close)}. The scenario value changes with assumptions and does not drive fills.")


def _equity(market, replay, closes, fundamentals, instruments):
    st.subheader("Equity research")
    symbol = st.selectbox("Fictional issuer", instruments, format_func=lambda key: instruments[key].name,
                          key=PREFIX + "issuer")
    factor = st.selectbox("Research evidence", FACTORS, format_func=FACTORS.get, key=PREFIX + "factor")
    evidence = next(row for row in market.evidence if row.symbol == symbol and row.id == evidence_id(factor))
    day = market.days[replay.cursor]
    series = closes[symbol].loc[:day.date.isoformat()]
    st.write(f"**{symbol}** · {instruments[symbol].sector} · Replay close **{_usd(day.closes[symbol])}**")
    default_reason = evidence.reason
    if factor == GUIDED_FACTOR:
        momentum = momentum_at(closes, symbol, day.date)
        if momentum is not None:
            st.write(f"**{momentum:+.1%}** issuer 12–1 month price return at this replay close (252 and 21 sessions back).")
            default_reason = f"The issuer’s 12–1 month price return is {momentum:+.1%}. " + evidence.reason
    st.markdown(f"[Open {evidence.title} evaluation]({evidence.url})")
    st.caption(evidence.id)
    data = series.tail(60).rename("Close (USD/share)").reset_index()
    data["Disclosure"] = DISCLOSURE
    chart = alt.Chart(data).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("Close (USD/share):Q", scale=alt.Scale(zero=False)),
        tooltip=["date:T", alt.Tooltip("Close (USD/share):Q", format=".2f")],
    ).properties(height=155, title=DISCLOSURE)
    st.altair_chart(chart, width="stretch", theme=None)
    watch_label = "Remove from watchlist" if symbol in replay.watchlist else "Add to watchlist"
    if st.button(watch_label):
        replay.watchlist.symmetric_difference_update({symbol})
        st.rerun()
    st.subheader("Draft a staged simulation plan")
    st.caption("Review starts a historical replay plan for additional shares, with two descending buy limits in USD/share.")
    with st.form(PREFIX + "draft." + symbol + "." + factor):
        reason = st.text_area("Research reason", default_reason, max_chars=500)
        target = st.number_input("Additional shares", 2, 10_000, 20, step=1)
        first_shares = st.number_input("Shares at first level", 1, 9_999, 10, step=1)
        price = day.closes[symbol] / 100
        first = st.number_input("First limit (USD/share)", 0.01, 100_000.0, round(price * .99, 2), step=.01)
        second = st.number_input("Second limit (USD/share)", 0.01, 100_000.0, round(price * .98, 2), step=.01)
        if st.form_submit_button("Send draft to plan review", type="primary"):
            try:
                plan = draft(evidence, reason, target, first_shares, round(first * 100), round(second * 100))
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state[PREFIX + "pending"] = plan
                st.session_state[PREFIX + "next_view"] = "Plans"
                st.rerun()
    _valuation(fundamentals, symbol, day.date, day.closes[symbol])


def _open_issuer(symbol):
    st.session_state[PREFIX + "issuer"] = symbol
    st.session_state[PREFIX + "next_view"] = "Equity research"


def _watchlist(replay, market, instruments):
    st.subheader("Watchlist")
    st.caption("Changes belong to this visitor session.")
    if not replay.watchlist:
        st.info("No issuers on the watchlist. Add one from Equity research.")
    for symbol in sorted(replay.watchlist):
        issuer = instruments[symbol]
        with st.container(border=True):
            st.markdown(f"**{issuer.name}** · {symbol}")
            st.write(f"{issuer.sector} · {_usd(market.days[replay.cursor].closes[symbol])} per share")
            st.button("Open issuer research", key=PREFIX + "watch." + symbol, on_click=_open_issuer, args=(symbol,))


def _plans(replay, market):
    st.subheader("Plans")
    pending = st.session_state.get(PREFIX + "pending")
    if pending:
        with st.container(border=True):
            st.markdown(f"**Review draft · {pending.evidence.symbol}**")
            st.write(pending.reason)
            st.write(f"Additional share target **{pending.target}** · Maximum planned spend "
                     f"**{_usd(sum(level.shares * level.limit for level in pending.levels))}**")
            st.markdown(f"[Review evidence]({pending.evidence.url})")
            for level in pending.levels:
                st.write(f"{level.shares} shares at {_usd(level.limit)} or lower")
            if st.button("Add to historical replay", type="primary"):
                replay.plans.append(st.session_state.pop(PREFIX + "pending"))
                st.rerun()
            if st.button("Discard draft"):
                del st.session_state[PREFIX + "pending"]
                st.rerun()
    st.caption("A close at or below a buy limit triggers it. A later qualifying close can simulate a fill at "
               "that close if cash covers it. Replay fills exclude fees and slippage. Plans are processed in review order.")
    _monitor(replay, market)


def _calendar(replay, market, fundamentals):
    day = market.days[replay.cursor]
    news = fundamentals[(fundamentals.instrument_id == GUIDED_SYMBOL)
                        & (fundamentals.published_at <= pd.Timestamp(day.date))]
    st.subheader("Fictional calendar")
    latest = news.sort_values("published_at").iloc[-1]
    st.write(f"**{latest.published_at.date()}** · {GUIDED_SYMBOL} synthetic statement release "
             f"(period ended {latest.period_end.date()})")
    review = day.date + timedelta(days=(7 - day.date.weekday()) % 7 or 7)
    st.write(f"**{review}** · Hypothetical Monday portfolio review")
    st.subheader("Replay journal")
    st.write(f"**{market.days[0].date}** · Funded the fictional account and opened four equity positions.")
    for trade in reversed(replay.trades):
        st.write(f"**{market.days[trade.day].date}** · Simulated fill for {trade.shares} shares of "
                 f"{trade.symbol} at {_usd(trade.price)} per share.")
    st.caption("Journal activity is computed from this session's simulated fills.")


def _reset():
    for key in list(st.session_state):
        if key.startswith(PREFIX):
            del st.session_state[key]
    for key in ("factor", "instrument", "evidence"):
        if key in st.query_params:
            del st.query_params[key]


def render():
    st.title("Operations")
    try:
        market, closes, fundamentals = _inputs()
    except (KeyError, ValueError, IndexError, StopIteration):
        st.error("The synthetic Operations fixture is unavailable. Reload the showcase to try again.")
        return
    instruments = {item.symbol: item for item in market.instruments}
    if PREFIX + "replay" not in st.session_state:
        st.session_state[PREFIX + "replay"] = initial_replay(market, closes)
    replay = st.session_state[PREFIX + "replay"]

    incoming = (st.query_params.get("factor"), st.query_params.get("instrument"), st.query_params.get("evidence"))
    if incoming != st.session_state.get(PREFIX + "incoming"):
        st.session_state[PREFIX + "incoming"] = incoming
        incoming_factor, incoming_symbol, incoming_evidence = incoming
        factor = incoming_factor
        valid_reference = True
        if incoming_evidence is not None:
            factor = next((key for key in FACTORS if evidence_id(key) == incoming_evidence), None)
            valid_reference = factor is not None and incoming_factor in (None, factor)
        if valid_reference and factor in FACTORS and incoming_symbol in instruments:
            st.session_state[PREFIX + "issuer"] = incoming_symbol
            st.session_state[PREFIX + "factor"] = factor
            st.session_state[PREFIX + "next_view"] = "Equity research"
        elif any(incoming):
            st.warning("This research handoff is unavailable. Choose an issuer and evidence in Equity research.")

    st.caption(f"Fictional portfolio {market.account} · Historical replay · USD")
    at_end = replay.cursor == len(market.days) - 1
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"Replay session **{market.days[replay.cursor].date}**")
        if st.button("Advance one session", disabled=at_end):
            replay.advance(market)
            st.rerun()
        st.button("Reset demo", on_click=_reset)
    if at_end:
        st.info("End of the synthetic price series. Reset the demo to replay from the beginning.")
    if PREFIX + "next_view" in st.session_state:
        st.session_state[PREFIX + "view"] = st.session_state.pop(PREFIX + "next_view")
    view = st.radio("Operations view", VIEWS, horizontal=True, key=PREFIX + "view")
    history = ledger(market, replay.cursor, replay.trades)
    if view == "Home":
        _home(history, market, replay)
    elif view == "Holdings & risk":
        _holdings(history, market, replay, instruments)
    elif view == "Equity research":
        _equity(market, replay, closes, fundamentals, instruments)
    elif view == "Watchlist":
        _watchlist(replay, market, instruments)
    elif view == "Plans":
        _plans(replay, market)
    else:
        _calendar(replay, market, fundamentals)
