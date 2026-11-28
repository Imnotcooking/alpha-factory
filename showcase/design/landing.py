"""Public entry and timed walkthrough for an admissions reviewer."""

from html import escape
from urllib.parse import urlencode

import streamlit as st

from .theme import ROUTES, SOURCE, panel


def render(instruments, prices, fundamentals, routes=None):
    """Render coverage from the showcase's generated frames and link to both views."""
    routes = ROUTES if routes is None else routes
    research_url = escape(routes["research"], quote=True)
    operations_url = escape(routes["operations"], quote=True)
    guided = urlencode(
        {"factor": "momentum_12_1", "instrument": "SIM-EQ-001", "evidence": "SIM-EVIDENCE-momentum_12_1-V1"}
    )
    # Markdown opens these shareable evidence routes in a new tab.
    guided_research = f"/research?{guided}"
    guided_operations = f"/operations?{guided}"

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
        f'<a href="{SOURCE}" target="_blank" rel="noopener">View source</a></div>'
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
            "1. **Research question and inputs · 30 seconds.** Select Explore Research. "
            "Check the universe and timing assumptions, including when quarterly statements become available.\n"
            f"2. **Factor, code and result · 80 seconds.** Open [12–1 momentum]({guided_research}). "
            "Read its definition and Python beside the results, then switch factors and compare what changes. "
            "Use Full run lineage to check the source identity.\n"
            f"3. **Decision and monitoring · 70 seconds.** Open the [linked Operations evidence]({guided_operations}). "
            "Review the two price levels in Plans, then advance one session and see what changes."
        )
    st.caption(
        "Issuers, market data and portfolio activity are fictional. "
        "Research measures describe the generated sample. Real-market effectiveness remains untested."
    )
