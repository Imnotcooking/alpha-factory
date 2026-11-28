"""Synthetic inputs and results for the Research dashboard workflow."""

from html import escape
import json
import os

import streamlit as st

from showcase.research.export import run_archive
from showcase.research.factors import FACTORS
from showcase.research.study import COSTS, Config, baseline
from showcase.research.ui import (
    DATA_DESCRIPTION, _compare, _feature_builder, _release_panel, _study, render_reader,
)
from showcase.synthetic import DISCLOSURE, PROJECT_ID, SEED, VERSION
from .source_reader import render as render_source


PROJECT_TITLE = "Comparing technical and fundamental equity signals"
QUESTION = "Do technical and fundamental signals rank next week’s returns in a fictional equity market?"
DEFAULT_FACTOR = "momentum_12_1"


def text(ctx, en, zh=None):
    return zh if ctx["lang"] == "ZH" and zh else en


def link(ctx, route, label, **extra):
    st.page_link(
        ctx["pages"][route], label=label, width="stretch",
        query_params={"project": ctx["project"], "lang": ctx["lang"], **extra},
    )


def cards(items):
    body = "".join(
        f"<div><span>{escape(label)}</span><strong>{escape(str(value))}</strong>"
        f"<small>{escape(note)}</small></div>" for label, value, note in items
    )
    st.html(f'<div class="oqp-workflow-metrics">{body}</div>')


def factor_context():
    factor = st.query_params.get("record", DEFAULT_FACTOR)
    return factor if factor in FACTORS else DEFAULT_FACTOR


def study_path(ctx):
    factor = factor_context()
    steps = (
        ("Lab", "1 · Protocol", "1 · 协议"),
        ("Data", "2 · Exact data", "2 · 精确数据"),
        ("Results", "3 · Results & review", "3 · 结果与解读"),
        ("Papers", "4 · Paper note", "4 · 论文笔记"),
    )
    st.caption(text(ctx, "Saved-study path", "已保存研究路径") + " · " + FACTORS[factor].name)
    for column, (route, label, translated) in zip(st.columns(4), steps):
        with column:
            link(ctx, route, text(ctx, label, translated), record=factor)


def overview(ctx):
    panel, _, _ = _release_panel()
    st.html(
        '<section class="r13-hero">'
        f"<h1>{escape(text(ctx, 'Research overview', '研究总览'))}</h1>"
        f"<p>{escape(PROJECT_TITLE)}</p></section>"
    )
    link(ctx, "Projects", text(ctx, "Continue project →", "继续项目 →"))
    cards([
        (text(ctx, "Projects", "项目"), 1, VERSION),
        (text(ctx, "Saved result records", "已保存结果"), len(FACTORS), "Prespecified baselines"),
        (text(ctx, "Fictional issuers", "虚构发行人"), panel.symbol.nunique(), "Shared synthetic universe"),
    ])
    left, right = st.container(key="r13_digest").columns([1.25, 1], gap="medium")
    with left:
        st.subheader(text(ctx, "Saved results", "已保存结果"))
        for factor in (DEFAULT_FACTOR, "ker", "earnings_yield"):
            link(ctx, "Results", FACTORS[factor].name, record=factor)
        link(ctx, "Results", text(ctx, "Browse all saved results →", "查看全部保存结果 →"))
    with right:
        st.subheader(text(ctx, "Next review", "下一步审核"))
        st.write(QUESTION)
        link(ctx, "Data", text(ctx, "Review data & assumptions →", "查看数据与假设 →"))
        link(ctx, "Lab", text(ctx, "Open Experiment Lab →", "打开实验工具 →"))


def projects(ctx):
    st.title(text(ctx, "Projects & Questions", "项目与问题"))
    st.subheader(PROJECT_TITLE)
    st.caption(PROJECT_ID)
    st.write(QUESTION)
    study_path(ctx)
    tabs = st.tabs(["Project map", "Hypothesis", "Evidence"])
    with tabs[0]:
        st.dataframe([
            {"Stage": "Question", "Record": QUESTION},
            {"Stage": "Data", "Record": VERSION},
            {"Stage": "Experiment", "Record": "Ten prespecified factor evaluations"},
            {"Stage": "Review", "Record": "Holdout Rank IC, quintiles, portfolio and costs"},
        ], hide_index=True)
    with tabs[1]:
        st.write("Estimate whether cross-sectional ranking is associated with subsequent five-session returns.")
        st.caption("A positive association alone leaves turnover, after-cost returns, and uncertainty to review.")
    with tabs[2]:
        for factor, definition in FACTORS.items():
            link(ctx, "Results", definition.name, record=factor)


def data(ctx):
    st.title(text(ctx, "Data & Assumptions", "数据与假设"))
    study_path(ctx)
    panel, fingerprint, _ = _release_panel()
    closes = panel.pivot(index="date", columns="symbol", values="close")
    cards([
        ("Fictional issuers", closes.shape[1], "USD"),
        ("Trading sessions", len(closes), f"{closes.index[0]:%Y-%m-%d} to {closes.index[-1]:%Y-%m-%d}"),
        ("Dataset", VERSION, f"Seed {SEED}"),
    ])
    st.subheader("Exact data & recorded assumptions")
    st.write(DATA_DESCRIPTION)
    st.write("Score at the close, enter at the following close, and measure five subsequent sessions. Use only filings published by the signal date.")
    st.dataframe([
        {"Window": name, "From": closes.index[index].date()}
        for name, index in (("Development", 252), ("Validation", int(len(closes)*.6)), ("Test", int(len(closes)*.8)))
    ], hide_index=True)
    st.line_chart(closes.div(closes.iloc[0]).mean(axis=1).rename("Mean normalised close"))
    with st.expander("Dataset identity and source proof"):
        st.json({"project": PROJECT_ID, "dataset_version": VERSION, "seed": SEED, "sha256": fingerprint})


def lab(ctx):
    st.title(text(ctx, "Experiment Lab", "实验工具"))
    study_path(ctx)
    st.caption("Fictional inputs · No trading")
    panel, fingerprint, sectors = _release_panel()
    tools, design = st.tabs(["Tools", "Experiment design"])
    with tools:
        st.subheader("Feature engineering & factor library")
        choice = st.selectbox("Factor definition", list(FACTORS), index=list(FACTORS).index(factor_context()),
                              format_func=lambda factor: FACTORS[factor].name)
        st.write(FACTORS[choice].interpretation)
        st.markdown(f"**Computation** · {FACTORS[choice].formula}")
        link(ctx, "Results", "Logic & results →", record=choice)
        with st.form("simulated-factor-draft"):
            window = st.selectbox("Lookback", FACTORS[choice].windows,
                                  format_func=lambda value: f"{value} sessions" if value else "Published statements")
            cost = st.selectbox("Cost in basis points", COSTS, index=COSTS.index(baseline(choice).cost_bps))
            if st.form_submit_button("Compute synthetic evaluation", type="primary"):
                config = Config(choice, window, cost)
                _study(panel, config, fingerprint)
                st.session_state.setdefault("wf_admissions_runs", set()).add(config)
                st.success("Evaluation saved for this session.")
    with design:
        _feature_builder(panel, fingerprint, sectors)


def results(ctx):
    st.title(text(ctx, "Results & Validation", "结果与验证"))
    study_path(ctx)
    panel, fingerprint, _ = _release_panel()
    ids = list(FACTORS)
    selected = st.selectbox("Saved result", ids, index=ids.index(factor_context()),
                            format_func=lambda item: FACTORS[item].name)
    base = baseline(selected)
    variants = sorted(
        (config for config in st.session_state.get("wf_admissions_runs", ())
         if config.factor == selected and config != base),
        key=lambda config: (config.window, config.cost_bps),
    )
    evaluation = st.selectbox(
        "Saved evaluation", [base, *variants],
        format_func=lambda config: ("Prespecified baseline" if config == base else
                                    f"Session evaluation · {config.window} lookback · {config.cost_bps} bps"),
    )
    record, scores, source, lineage = _study(panel, evaluation, fingerprint)
    saved, logic, compare = st.tabs(["Saved results", "Logic & results", "Compare"])
    with saved:
        st.dataframe(record.loc[record.split.eq("Test")].assign(disclosure=DISCLOSURE), hide_index=True)
        st.download_button("Download result and original Python", run_archive(record, source, lineage),
                           file_name=f"SIMULATED-{selected}.zip", mime="application/zip")
    with logic, st.container(key="r18_split"):
        render_reader(record, scores, source, lineage, source_panel=render_source)
        operations = os.environ.get("ADMISSIONS_OPERATIONS_URL")
        if operations and evaluation == baseline(DEFAULT_FACTOR):
            st.link_button("Open the linked simulated Operations plan", operations.rstrip("/") + "/plan")
        with st.expander("Draft an interpretation linked to this result"):
            note = st.text_area("Interpretation", max_chars=4000, key=f"sim-note-{lineage['run_id']}")
            if note.strip():
                st.download_button(
                    "Download interpretation",
                    json.dumps({"disclosure": DISCLOSURE, "run_id": lineage["run_id"], "interpretation": note.strip()}),
                    file_name="SIMULATED-interpretation.json", mime="application/json",
                )
    with compare:
        _compare(panel, fingerprint, None)


def forward(ctx):
    st.title(text(ctx, "Forward Studies", "前向研究"))
    study_path(ctx)
    panel, fingerprint, _ = _release_panel()
    factor = factor_context()
    record, _, _, lineage = _study(panel, baseline(factor), fingerprint)
    test = record.loc[record.split.eq("Test")].set_index("exit_date")
    st.subheader(FACTORS[factor].name)
    st.caption("Chronological holdout replay of the saved synthetic evaluation.")
    st.line_chart((1 + test[["net", "benchmark"]]).cumprod())
    st.caption(f"{len(test)} five-session evaluation periods · {lineage['run_id'][:16]}")


def papers(ctx):
    st.title(text(ctx, "Papers & Dissertation", "论文与毕业研究"))
    study_path(ctx)
    st.subheader("Synthetic equity factor comparison")
    st.write(QUESTION)
    st.write("The study compares price, volatility, liquidity and point-in-time fundamental signals. "
             "It separates rank correlation from after-cost portfolio results and records the source lineage.")
    st.caption("Educational study note")
    st.download_button(
        "Download study note",
        f"{DISCLOSURE}\n\n{PROJECT_TITLE}\n{QUESTION}\nDataset {VERSION}. Seed {SEED}.",
        file_name="SIMULATED-study-note.txt", mime="text/plain",
    )
