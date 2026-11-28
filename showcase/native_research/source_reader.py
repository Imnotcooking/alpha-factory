"""Research logic pane for the exact Python used by the synthetic run."""

from hashlib import sha256
from inspect import getsource
from pathlib import Path

import streamlit as st

from showcase.research import factors, study


def render(source, lineage):
    factor_registry = Path(factors.__file__).read_bytes()
    evaluator = Path(study.__file__).read_bytes()
    verified = (
        source is not None
        and sha256(source.encode()).hexdigest() == lineage["source_sha256"]
        and sha256(factor_registry).hexdigest() == lineage["registry_sha256"]
        and sha256(evaluator).hexdigest() == lineage["evaluator_sha256"]
    )
    st.subheader("Python logic")
    if not verified:
        st.error("The selected run’s source failed verification.")
        return

    stage = st.selectbox("Follow the computation", ["Factor signal", "Portfolio evaluation"])
    scope = st.radio("Code scope", ["Focused lines", "Full source file"], horizontal=True)
    if stage == "Factor signal":
        focused, full = source, factor_registry.decode()
        description = "Computes the issuer score from observations available at the signal date."
    else:
        focused, full = getsource(study.run), evaluator.decode()
        description = "Applies the chronological windows, rebalances the portfolio, and records costs and returns."
    st.caption("Verified source used for this run")
    st.write(description)
    show_focused = scope == "Focused lines"
    st.code(focused if show_focused else full, language="python", line_numbers=True,
            wrap_lines=False, height="content" if show_focused else 350)
    st.caption("Read-only source text. Use Copy to inspect it elsewhere.")
    with st.expander("Run details · identity & source proof"):
        st.json(lineage)
