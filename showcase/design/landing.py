"""Public entry and timed walkthrough for an admissions reviewer."""

from html import escape

import streamlit as st

from .theme import ROUTES, SOURCE, panel


def render(instruments, prices, fundamentals, routes=None):
    """Render coverage from the showcase's generated frames and link to both views."""
    routes = ROUTES if routes is None else routes
    research_url = escape(routes["research"], quote=True)
    operations_url = escape(routes["operations"], quote=True)

    st.title("From factor research to portfolio decisions")
    st.write(
        "How do technical and fundamental signals rank fictional equities? "
        "Compare ten factors on the same simulated market, inspect the Python "
        "behind each result, then follow research evidence into a portfolio plan."
    )
    st.html(
        '<div class="af-actions">'
        f'<a class="af-primary" href="{research_url}">Explore Research</a>'
        f'<a href="{operations_url}">Explore Operations</a>'
        f'<a href="{SOURCE}">View source</a></div>'
    )

    if instruments.empty or prices.empty or fundamentals.empty:
        st.warning("Dataset coverage is unavailable. Load the generated showcase dataset to inspect coverage.")
    else:
        stats = (
            ("Fictional issuers", f"{instruments['instrument_id'].nunique():,}"),
            ("Trading dates", f"{prices['date'].nunique():,}"),
            ("Quarterly statements", f"{len(fundamentals):,}"),
        )
        st.html(
            '<dl class="af-stats">'
            + "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in stats)
            + "</dl>"
        )

    with panel("walkthrough"):
        st.subheader("Three-minute walkthrough")
        st.markdown(
            f"1. **Research question and inputs · 30 seconds.** Open [Research]({research_url}). "
            "Check the universe and timing assumptions, including when quarterly statements become available.\n"
            "2. **Factor, code and result · 80 seconds.** Select medium-term momentum. "
            "Read its definition beside the Python, then switch factors and compare observed results. "
            "Check the run and source identifier together with the chart.\n"
            f"3. **Decision and monitoring · 70 seconds.** Open [Operations]({operations_url}). "
            "Trace the momentum evidence into the simulated plan, then review the portfolio and what would trigger a review."
        )
    st.caption(
        "Issuers, market data and portfolio activity are fictional. "
        "Research measures describe the generated sample. Real-market effectiveness remains untested."
    )
