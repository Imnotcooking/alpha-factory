"""The Research dashboard's native Streamlit navigation, backed by a fictional project."""

from html import escape
from pathlib import Path
from urllib.parse import urlencode

import streamlit as st

from showcase.synthetic import DISCLOSURE, PROJECT_ID, VERSION
from . import pages as workflow
from .architecture import architecture


PRIMARY = (
    ("Overview", "Overview", "总览", workflow.overview),
    ("Projects", "Projects & Questions", "项目与问题", workflow.projects),
    ("Data", "Data & Assumptions", "数据与假设", workflow.data),
    ("Lab", "Experiment Lab", "实验工具", workflow.lab),
    ("Results", "Results & Validation", "结果与验证", workflow.results),
    ("Forward", "Forward Studies", "前向研究", workflow.forward),
    ("Papers", "Papers & Dissertation", "论文与毕业研究", workflow.papers),
)


START = ("Start", "Start here", "从这里开始", workflow.start)
ARCHITECTURE = ("Architecture", "Research Architecture", "研究架构", architecture)
ROUTES = (*PRIMARY, START, ARCHITECTURE)


WORKFLOW_NEXT = {
    "Projects": ("Data", "Review study data", "查看研究数据"),
    "Data": ("Lab", "Open the factor library", "打开因子库"),
    "Papers": ("Forward", "Review the forward study", "查看前向研究"),
}


def render_workflow_context(ctx, route):
    """Show current study context and keep its selected factor in the next step."""
    label, translated = next((en, zh) for name, en, zh, _ in ROUTES if name == route)
    section = escape(workflow.text(ctx, label, translated))
    study = escape(workflow.text(ctx, "Equity signals", "股票因子"))
    with st.container(key="native-research-context"):
        st.html(
            '<p class="research-context">'
            f'<span>{study}</span><span aria-hidden="true">›</span>'
            f'<strong aria-current="page">{section}</strong></p>'
        )
        if route in WORKFLOW_NEXT:
            destination, en, zh = WORKFLOW_NEXT[route]
            record = st.query_params.get("record")
            params = {"record": workflow.factor_context()} if record else {}
            workflow.link(ctx, destination, workflow.text(ctx, en, zh) + " →", **params)

def _context_changed():
    st.query_params["project"] = st.session_state["wf_context_project"]
    st.query_params["lang"] = st.session_state["wf_context_language"]


def main(public_operations_url=None):
    st.set_page_config(page_title="Research workflow", layout="wide", initial_sidebar_state="auto")
    root = Path(__file__).parent
    for css in ("global.css", "workflow.css", "logic.css"):
        st.html(root / css)

    project = st.query_params.get("project", PROJECT_ID)
    if project not in ("all", PROJECT_ID):
        project = PROJECT_ID
    language = st.query_params.get("lang", "EN")
    language = language if language in ("EN", "ZH") else "EN"
    if st.session_state.get("wf_seen_url_context") != (project, language):
        st.session_state.update(
            wf_seen_url_context=(project, language),
            wf_context_project=project,
            wf_context_language=language,
        )

    ctx = {"project": project, "lang": language, "pages": {}, "public_operations_url": public_operations_url}
    for route, label, translated, render in ROUTES:
        def page(render=render, route=route):
            render_workflow_context(ctx, route)
            render(ctx)

        page.__name__ = f"workflow_{route.lower()}"
        ctx["pages"][route] = st.Page(
            page, title=label, url_path=route if route != "Overview" else "", default=route == "Overview",
        )

    pages = list(ctx["pages"].values())
    if public_operations_url:
        def legacy_research():
            if "project" not in st.query_params and "factor" in st.query_params:
                st.query_params["project"] = PROJECT_ID
            render_workflow_context(ctx, "Results")
            workflow.results(ctx)

        def legacy_operations():
            st.title("Operations")
            query = st.query_params
            keys = ("project", "factor", "instrument", "evidence")
            fields = [(key, value) for key in keys for value in query.get_all(key)]
            if fields and "project" not in query:
                fields.append(("project", PROJECT_ID))
            path = "/plan/?" + urlencode(fields) if fields else "/"
            st.link_button("Open simulated Operations", public_operations_url + path)

        pages.extend([
            st.Page(legacy_research, title="Research results", url_path="research"),
            st.Page(legacy_operations, title="Operations", url_path="operations"),
        ])
    current = st.navigation(pages, position="hidden")
    with st.sidebar:
        st.markdown("### " + workflow.text(ctx, "Research", "研究"))
        for route, label, translated, _ in PRIMARY:
            workflow.link(ctx, route, workflow.text(ctx, label, translated))
        if public_operations_url:
            st.link_button("Open simulated Operations", public_operations_url)
        st.divider()
        st.selectbox(
            workflow.text(ctx, "Project context", "项目范围"), ["all", PROJECT_ID],
            format_func=lambda value: workflow.text(ctx, "All projects", "全部项目")
            if value == "all" else workflow.PROJECT_TITLE,
            key="wf_context_project", on_change=_context_changed,
        )
        st.selectbox("Language / 语言", ["EN", "ZH"],
                     format_func={"EN": "English", "ZH": "中文"}.get,
                     key="wf_context_language", on_change=_context_changed)
        st.caption(f"{VERSION} · " + workflow.text(ctx, "Trading off", "交易关闭"))

    st.caption(DISCLOSURE)
    current.run()
