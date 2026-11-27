"""Public Streamlit entry point for the synthetic Alpha Factory showcase."""

import streamlit as st

from showcase import design
from showcase.design import landing
from showcase.operations import render as render_operations
from showcase.research import render as render_research
from showcase.synthetic import generate


def start():
    design.render_shell("start")
    landing.render(*generate())


def research():
    design.render_shell("research")
    render_research()


def operations():
    design.render_shell("operations")
    render_operations()


st.set_page_config(page_title="Alpha Factory", layout="wide")
design.setup_theme()
st.navigation(
    [
        st.Page(start, title="Start here", default=True),
        st.Page(research, title="Research", url_path="research"),
        st.Page(operations, title="Operations", url_path="operations"),
    ],
    position="hidden",
).run()
