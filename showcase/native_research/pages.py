"""Synthetic inputs and results for the Research dashboard workflow."""

from functools import lru_cache
from html import escape
import json
import os
from urllib.parse import urlencode

import pandas as pd

import streamlit as st

from showcase.research.export import run_archive
from showcase.research.factors import FACTORS
from showcase.research.study import COSTS, Config, baseline, export_config, import_config
from showcase.research.ui import (
    DATA_DESCRIPTION, _compare, _feature_builder, _release_panel, _study, render_reader,
)
from showcase.operations.fixtures import GUIDED_SYMBOL, evidence_id
from showcase.synthetic import DISCLOSURE, PROJECT_ID, SEED, VERSION, generate
from .source_reader import render as render_source
from .methods import render as render_methods
from .learner import findings, interpretation, reopen_interpretation, replay_prefix, test_period


PROJECT_TITLE = "Comparing technical and fundamental equity signals"
QUESTION = "Do technical and fundamental signals rank next week’s returns in a fictional equity market?"
DEFAULT_FACTOR = "momentum_12_1"
OPERATIONS_EVIDENCE = {
    "project": PROJECT_ID,
    "factor": DEFAULT_FACTOR,
    "instrument": GUIDED_SYMBOL,
    "evidence": evidence_id(DEFAULT_FACTOR),
}
HANDOFF_KEYS = ("factor", "instrument", "evidence")


def text(ctx, en, zh=None):
    return zh if ctx["lang"] == "ZH" and zh else en


def link(ctx, route, label, **extra):
    context = navigation_context()
    if "run" in extra or ("record" in extra and extra["record"] != context["record"]):
        for parameter in ("run", "lookback", "cost_bps"):
            context.pop(parameter, None)
    if "run" in extra:
        context.update(run_query(extra["run"], include_incoming=extra["run"] == requested_run()))
    st.page_link(ctx["pages"][route], label=label, width="stretch",
                 query_params={"project": ctx["project"], "lang": ctx["lang"], **context, **extra})


def cards(items):
    body = "".join(
        f"<div><span>{escape(label)}</span><strong>{escape(str(value))}</strong>"
        f"<small>{escape(note)}</small></div>" for label, value, note in items
    )
    st.html(f'<div class="oqp-workflow-metrics">{body}</div>')


@lru_cache(maxsize=1)
def _fictional_issuers():
    issuers, _, _ = generate()
    return frozenset(issuers["instrument_id"])


def evidence_context():
    query = st.query_params
    if not any(query.get_all(key) for key in HANDOFF_KEYS):
        return None
    project, factor, instrument, evidence = (query.get_all(key) for key in ("project", *HANDOFF_KEYS))
    if (
        project != [PROJECT_ID]
        or len(factor) != 1
        or factor[0] not in FACTORS
        or len(instrument) != 1
        or evidence != [evidence_id(factor[0])]
        or query.get_all("record") not in ([], factor)
        or any(query.get_all(key) for key in ("run", "lookback", "cost_bps"))
    ):
        return False
    return (factor[0], instrument[0]) if instrument[0] in _fictional_issuers() else False


def factor_context():
    handoff = evidence_context()
    if handoff:
        return handoff[0]
    values = st.query_params.get_all("record")
    return values[0] if len(values) == 1 and values[0] in FACTORS else DEFAULT_FACTOR


def navigation_context():
    factor = factor_context()
    route = {"record": factor}
    run_id = requested_run()
    if run_id:
        route.update(run_query(run_id, include_incoming=True))
    return route


def requested_run():
    if evidence_context() is not None:
        return None
    values = st.query_params.get_all("run")
    return values[0] if len(values) == 1 and len(values[0]) == 64 else None


def run_query(run_id, include_incoming=False):
    known = st.session_state.get("wf_admissions_run_configs", {}).get(run_id)
    if known is not None and known != baseline(known.factor):
        return {"run": run_id, "lookback": str(known.window), "cost_bps": str(known.cost_bps)}
    if include_incoming:
        values = {key: st.query_params.get_all(key) for key in ("lookback", "cost_bps")}
        if all(len(value) == 1 and value[0].isascii() and value[0].isdecimal() and len(value[0]) <= 3
               for value in values.values()):
            return {"run": run_id, **{key: value[0] for key, value in values.items()}}
    return {"run": run_id}


def available_runs(panel, fingerprint, factor):
    base = baseline(factor)
    variants = sorted((c for c in st.session_state.get("wf_admissions_runs", set())
                       if c.factor == factor and c != base), key=lambda c: (c.window, c.cost_bps))
    runs = {}
    configs = st.session_state.setdefault("wf_admissions_run_configs", {})
    for config in [base, *variants]:
        bundle = _study(panel, config, fingerprint)
        run_id = bundle[3]["run_id"]
        runs[run_id] = bundle
        configs[run_id] = config
    incoming = requested_run()
    if factor == factor_context() and incoming and incoming not in runs:
        params = run_query(incoming, include_incoming=True)
        if "lookback" in params:
            try:
                config = Config(factor, int(params["lookback"]), int(params["cost_bps"]))
            except ValueError:
                pass
            else:
                bundle = _study(panel, config, fingerprint)
                if bundle[3]["run_id"] == incoming:
                    runs[incoming] = bundle
                    configs[incoming] = config
                    st.session_state.setdefault("wf_admissions_runs", set()).add(config)
    return runs


def run_context(panel, fingerprint, factor):
    runs = available_runs(panel, fingerprint, factor)
    requested = requested_run()
    if requested in runs:
        return runs[requested]
    if requested:
        st.info("That session evaluation is unavailable here. Reopen its configuration in Lab to reproduce it. "
                "This page is showing the prespecified baseline.")
    return next(iter(runs.values()))


def study_path(ctx, factor=None, run_id=None):
    factor = factor or factor_context()
    run_id = run_id or requested_run()
    steps = (("Projects", "Question"), ("Data", "Data & assumptions"),
             ("Lab", "Factor library"), ("Results", "Logic & results"), ("Papers", "Study report"))
    st.caption("Study path · " + FACTORS[factor].name)
    with st.container(key="native-study-path"):
        for column, (route, label) in zip(st.columns(len(steps)), steps):
            with column:
                link(ctx, route, label, record=factor, **({"run": run_id} if run_id else {}))


def review_editor(lineage):
    run_id = lineage["run_id"]
    saved = st.session_state.setdefault("wf_admissions_interpretations", {})
    key = f"wf_native_note_{run_id}"
    st.caption("Session-only interpretation. Download it to reopen the same note with the matching run later.")
    upload = st.file_uploader("Reopen a SIMULATED interpretation", type="json", key=f"{key}_upload")
    first, second = st.columns(2)
    with first:
        if st.button("Load interpretation", disabled=upload is None, key=f"{key}_load"):
            try:
                restored = reopen_interpretation(upload.getvalue(), lineage)
            except (ValueError, RecursionError) as error:
                st.error(str(error))
            else:
                saved[run_id] = restored
                st.session_state[key] = restored
    with second:
        if st.button("Clear this interpretation", key=f"{key}_clear"):
            saved.pop(run_id, None)
            st.session_state[key] = ""
    if key not in st.session_state:
        st.session_state[key] = saved.get(run_id, "")
    note = st.text_area("Interpretation", max_chars=4000, key=key)
    if st.button("Save interpretation in this session", disabled=not note.strip(), key=f"{key}_save"):
        saved[run_id] = note.strip()
        st.success("Interpretation saved for this run.")
    if saved.get(run_id):
        st.download_button("Download saved interpretation", json.dumps(interpretation(saved[run_id], lineage), indent=2),
                           file_name="SIMULATED-interpretation.json", mime="application/json", key=f"{key}_download")


def _summary_text(summary):
    interval = summary["interval"]
    uncertainty = f" Its 95% block-bootstrap interval is {interval[0]:+.3f} to {interval[1]:+.3f}." if interval else ""
    return (f"Across {summary['periods']} five-session test periods, mean Rank IC was {summary['rank_ic']:+.3f}."
            f"{uncertainty} The simulated portfolio returned {summary['portfolio']:+.2%} after costs, versus "
            f"{summary['benchmark']:+.2%} for the equal-weight all-issuer benchmark.")

def overview(ctx):
    panel, _, _ = _release_panel()
    st.html(
        '<section class="r13-hero">'
        f"<h1>{escape(text(ctx, 'Research overview', '研究总览'))}</h1>"
        f"<p>{escape(PROJECT_TITLE)}</p></section>"
    )
    link(ctx, "Start", text(ctx, "Start here", "从这里开始"))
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
        st.link_button(
            text(ctx, "Reproduce the synthetic baseline", "复现模拟基准"),
            "https://github.com/Imnotcooking/alpha-factory/blob/main/"
            "notebooks/showcase/synthetic_factor_evidence.ipynb",
        )


def start(ctx):
    st.title(text(ctx, "Start here", "从这里开始"))
    st.write("Follow one fictional equity study from a research question to an evaluated factor and a simulated portfolio plan.")
    st.markdown(
        "1. Open **Data & Assumptions** to explore the inputs, data quality and publication dates.\n"
        "2. Open the saved **12–1 momentum** result. Choose **How this run is built** to inspect "
        "the feature, time splits, coverage and costs.\n"
        "3. Read the study report, then follow the linked baseline into the Operations replay."
    )
    panel, fingerprint, _ = _release_panel()
    _, _, _, lineage = _study(panel, baseline(DEFAULT_FACTOR), fingerprint)
    link(ctx, "Data", "Explore this study’s data", record=DEFAULT_FACTOR, run=lineage["run_id"])
    link(ctx, "Results", "Open the saved momentum result", record=DEFAULT_FACTOR, run=lineage["run_id"])
    link(ctx, "Lab", "Explore all ten educational factors", record=DEFAULT_FACTOR)
    st.caption("Simulated data only. Anyone can follow this walkthrough without credentials.")


def projects(ctx):
    st.title(text(ctx, "Projects & Questions", "项目与问题"))
    st.subheader(PROJECT_TITLE)
    st.caption(PROJECT_ID)
    st.write(QUESTION)
    study_path(ctx)
    tabs = st.tabs(["Project map", "Hypothesis", "Evidence & interpretation"])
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
        panel, fingerprint, _ = _release_panel()
        _, _, _, lineage = run_context(panel, fingerprint, factor_context())
        st.subheader(f"Interpret {FACTORS[factor_context()].name}")
        st.caption(f"Run {lineage['run_id'][:16]}. Describe what you observed and what this simulation can establish.")
        review_editor(lineage)
        link(ctx, "Results", "Read the corresponding result and Python", run=lineage["run_id"])


def data(ctx):
    st.title(text(ctx, "Data & Assumptions", "数据与假设"))
    link(ctx, "Architecture", "How research works")
    study_path(ctx)
    panel, fingerprint, _ = _release_panel()
    closes = panel.pivot(index="date", columns="symbol", values="close")
    cards([
        ("Fictional issuers", closes.shape[1], "USD"),
        ("Trading sessions", len(closes), f"{closes.index[0]:%Y-%m-%d} to {closes.index[-1]:%Y-%m-%d}"),
        ("Dataset", VERSION, f"Seed {SEED}"),
    ])
    st.subheader("Exact data & recorded assumptions")
    with st.expander("Generator assumptions and planted relationships"):
        st.write(DATA_DESCRIPTION)
    st.write("Score at the close, enter at the following close, and measure five subsequent sessions. Use only filings published by the signal date.")
    st.line_chart(closes.div(closes.iloc[0]).mean(axis=1).rename("Mean normalised close"))
    with st.expander("Dataset identity and source proof"):
        st.json({"project": PROJECT_ID, "dataset_version": VERSION, "seed": SEED, "sha256": fingerprint})
    bundle = run_context(panel, fingerprint, factor_context())
    render_methods(panel, bundle, initial="Data quality", key=f"data-methods-{bundle[3]['run_id']}")
    link(ctx, "Results", "Open this run’s results", record=bundle[3]["config"]["factor"], run=bundle[3]["run_id"])


def lab(ctx):
    st.title(text(ctx, "Experiment Lab", "实验工具"))
    panel, fingerprint, sectors = _release_panel()
    st.write("Choose a factor, see how it is built, then read a saved run or evaluate a bounded draft.")
    architecture_link = st.empty()
    tools, design = st.tabs(["Features & models", "Experiment design"])
    with tools:
        st.subheader("Factor library")
        group = st.selectbox("Factor group", ["All", *dict.fromkeys(f.group for f in FACTORS.values())])
        query = st.text_input("Search factors", placeholder="Try trend, reversal or book").strip().casefold()
        ids = [key for key, f in FACTORS.items() if (group == "All" or f.group == group)
               and query in f"{key} {f.name} {f.group} {f.formula}".casefold()]
        if ids:
            incoming = factor_context()
            choice = st.selectbox("Factor definition", ids, index=ids.index(incoming) if incoming in ids else 0,
                                  format_func=lambda factor: FACTORS[factor].name)
            definition = FACTORS[choice]
            st.write(definition.interpretation)
            st.markdown(f"**Computation** · {definition.formula}")
            runs = available_runs(panel, fingerprint, choice)
            defaults = list(runs)
            target = requested_run()
            selected = st.selectbox("Read a saved evaluation", defaults,
                                    index=defaults.index(target) if target in runs else 0,
                                    format_func=lambda key: _run_label(runs[key][3]))
            with architecture_link.container():
                link(ctx, "Architecture", "How research works", record=choice, run=selected)
            link(ctx, "Results", "Next · Open Logic & results", record=choice, run=selected)
            with st.expander("Edit, execute or reopen a configuration"):
                upload = st.file_uploader("Reopen SIMULATED configuration JSON", type="json")
                restored = None
                if upload:
                    try:
                        restored = import_config(upload.getvalue(), fingerprint)
                    except (ValueError, RecursionError) as error:
                        st.error(str(error))
                    if restored and restored.factor != choice:
                        st.info(f"Choose {FACTORS[restored.factor].name} to load this draft.")
                        restored = None
                default = restored or baseline(choice)
                tag = f"{choice}-{default.window}-{default.cost_bps}"
                window = st.selectbox("Lookback", definition.windows, index=definition.windows.index(default.window),
                                      key=f"native-lookback-{tag}",
                                      format_func=lambda value: f"{value} sessions" if value else "Published statements")
                cost = st.selectbox("Cost in basis points", COSTS, index=COSTS.index(default.cost_bps),
                                    key=f"native-cost-{tag}")
                draft = Config(choice, window, cost)
                st.caption("Draft parameters apply to a new evaluation after you compute it.")
                st.download_button("Download draft configuration", export_config(draft, fingerprint),
                                   file_name="SIMULATED-factor-configuration.json", mime="application/json")
                if st.button("Compute and save synthetic evaluation", type="primary"):
                    _, _, _, lineage = _study(panel, draft, fingerprint)
                    st.session_state.setdefault("wf_admissions_runs", set()).add(draft)
                    st.session_state.setdefault("wf_admissions_run_configs", {})[lineage["run_id"]] = draft
                    st.success(f"Saved evaluation {lineage['run_id'][:16]} for this session.")
                    link(ctx, "Results", "Read this exact evaluation", record=choice, run=lineage["run_id"])
        else:
            with architecture_link.container():
                link(ctx, "Architecture", "How research works")
            st.info("No matching factors. Clear the search or choose another group.")
    with design:
        _feature_builder(panel, fingerprint, sectors)


def _run_label(lineage):
    config = Config(**lineage["config"])
    if config == baseline(config.factor):
        return "Prespecified baseline"
    lookback = f"{config.window} sessions" if config.window else "Published statements"
    return f"Session evaluation · {lookback} · {config.cost_bps} bps"


def results(ctx):
    st.title(text(ctx, "Results & Validation", "结果与验证"))
    panel, fingerprint, _ = _release_panel()
    ids = list(FACTORS)
    handoff = evidence_context()
    if handoff is False:
        st.info("This Operations link does not match the published simulated baseline.")
    incoming = factor_context()
    factor_key = f"native-result-factor-{incoming}"

    def change_factor():
        st.query_params["record"] = st.session_state[factor_key]
        for name in (*HANDOFF_KEYS, "run", "lookback", "cost_bps"):
            if name in st.query_params:
                del st.query_params[name]

    selected = st.selectbox("Saved result", ids, index=ids.index(incoming), key=factor_key,
                            format_func=lambda item: FACTORS[item].name, on_change=change_factor)
    runs = available_runs(panel, fingerprint, selected)
    requested = requested_run() if selected == incoming else None
    if requested and requested not in runs:
        st.info("That session run is unavailable. The prespecified baseline is shown.")
    keys = list(runs)
    run_key = f"native-result-run-{selected}-{requested}"

    def change_run():
        st.query_params["record"] = selected
        for name in (*HANDOFF_KEYS, "lookback", "cost_bps"):
            if name in st.query_params:
                del st.query_params[name]
        st.query_params.update(run_query(st.session_state[run_key]))

    chosen = st.selectbox("Saved evaluation", keys, index=keys.index(requested) if requested in runs else 0,
                          key=run_key, format_func=lambda key: _run_label(runs[key][3]), on_change=change_run)
    record, scores, source, lineage = runs[chosen]
    link(ctx, "Architecture", "How research works", record=selected, run=chosen)
    if handoff:
        st.caption(f"Linked Operations issuer · {handoff[1]}")
    st.write(_summary_text(findings(record)))
    st.caption("Rank IC measures how closely the factor ranking matches subsequent issuer returns. "
               "Portfolio returns also depend on position weights, turnover and costs.")
    link(ctx, "Papers", "Next · Read the study report", record=selected, run=chosen)
    study_path(ctx, selected, chosen)
    mode = st.radio("Result view", ["Logic & results", "How this run is built", "Saved rows", "Compare"], horizontal=True)
    if mode == "Logic & results":
        with st.container(key="r18_split"):
            render_reader(record, scores, source, lineage, instrument=handoff[1] if handoff else None,
                          source_panel=render_source, expand_portfolio=False)
        operations = (os.environ.get("ALPHA_FACTORY_OPERATIONS_URL")
                      or os.environ.get("ADMISSIONS_OPERATIONS_URL") or ctx.get("public_operations_url"))
        if operations and lineage.get("evidence_id") == f"SIM-EVIDENCE-{DEFAULT_FACTOR}-V1":
            query = urlencode(OPERATIONS_EVIDENCE)
            st.link_button("Open the linked simulated Operations plan", operations.rstrip("/") + "/plan/?" + query)
        with st.expander("Draft an interpretation linked to this result"):
            review_editor(lineage)
        link(ctx, "Forward", "Replay this evaluation by date", record=selected, run=chosen)
    elif mode == "How this run is built":
        render_methods(panel, runs[chosen], key=f"result-methods-{chosen}")
        link(ctx, "Forward", "Replay this evaluation by date", record=selected, run=chosen)
    elif mode == "Saved rows":
        st.dataframe(test_period(record).assign(disclosure=DISCLOSURE), hide_index=True)
    else:
        _compare(panel, fingerprint, None)
    st.download_button("Download result and original Python", run_archive(record, source, lineage),
                       file_name=f"SIMULATED-{selected}-{chosen[:12]}.zip", mime="application/zip")


def forward(ctx):
    st.title(text(ctx, "Forward Studies", "前向研究"))
    panel, fingerprint, _ = _release_panel()
    factor = factor_context()
    record, _, _, lineage = run_context(panel, fingerprint, factor)
    run_id = lineage["run_id"]
    study_path(ctx, factor, run_id)
    holdout = test_period(record)
    st.subheader(f"{FACTORS[factor].name} · chronological replay")
    st.caption("This replay reveals already computed synthetic holdout periods as they close. "
               "It does not generate new returns or use live prices.")
    completed = st.slider("Completed five-session periods", 0, len(holdout), 0, key=f"native-replay-{run_id}")
    revealed, curve = replay_prefix(record, completed)
    cards([
        ("Periods completed", f"{completed} / {len(holdout)}", "Five sessions each"),
        ("Factor portfolio", f"{curve.iloc[-1, 0] - 1:+.2%}", "Cumulative after costs"),
        ("Benchmark", f"{curve.iloc[-1, 1] - 1:+.2%}", "Equal-weight all issuers"),
    ])
    if revealed.empty:
        st.info("Move the slider to reveal the first completed period.")
    else:
        st.caption(f"Results available through {revealed.iloc[-1]['exit_date']:%d %b %Y}.")
        st.line_chart(curve)
        with st.expander("Inspect only revealed periods"):
            st.dataframe(revealed.assign(disclosure=DISCLOSURE), hide_index=True)
    link(ctx, "Results", "Return to the exact saved evaluation", record=factor, run=run_id)


def papers(ctx):
    st.title(text(ctx, "Papers & Dissertation", "论文与毕业研究"))
    panel, fingerprint, _ = _release_panel()
    factor = factor_context()
    record, _, _, lineage = run_context(panel, fingerprint, factor)
    run_id = lineage["run_id"]
    st.subheader("Synthetic equity factor comparison")
    st.write(QUESTION)
    summary = findings(record)
    result_text = _summary_text(summary)
    methods = ("We score 48 fictional USD equities at the close with prices, volume or financials made available by "
               "that date. Entry is at the following close. Outcomes span five subsequent sessions. Development, "
               "validation and test windows are chronological, with cross-boundary outcomes excluded. On test, the "
               "top quintile is equal-weighted and compared with an equal-weight all-issuer benchmark.")
    limitations = ("The planted one-session reversal, common market and sector shocks, and fictional fundamentals "
                   "describe the generator. The ten baseline comparisons are descriptive. This study does not "
                   "establish empirical alpha or tradability.")
    st.markdown("#### Selected result")
    st.write(f"**{FACTORS[factor].name}** · {_run_label(lineage)}")
    st.write(result_text)
    st.caption(f"Run {run_id[:16]} · Dataset {VERSION} · Seed {SEED}")
    link(ctx, "Results", "Read the exact results and Python", record=factor, run=run_id)
    st.markdown("#### Method and interpretation")
    st.write(methods)
    st.write(limitations)
    report_rows = []
    for key, definition in FACTORS.items():
        frame, _, _, _ = _study(panel, baseline(key), fingerprint)
        item = findings(frame)
        report_rows.append({"Factor": definition.name, "Mean Rank IC": round(item["rank_ic"], 4),
                            "Net return (%)": round(100 * item["portfolio"], 2),
                            "Benchmark (%)": round(100 * item["benchmark"], 2)})
    with st.expander("All ten prespecified test results"):
        st.dataframe(pd.DataFrame(report_rows), hide_index=True)
    note = st.session_state.get("wf_admissions_interpretations", {}).get(run_id)
    if note:
        with st.expander("Your session interpretation"):
            st.text(note)
    note_section = f"Session interpretation\n{note}\n" if note else ""
    text_export = (f"{DISCLOSURE}\n\n{PROJECT_TITLE}\n{QUESTION}\n\n{FACTORS[factor].name}\n{result_text}\n\n"
                   f"Methods\n{methods}\n\nLimitations\n{limitations}\n\n{note_section}"
                   f"Project {PROJECT_ID}\nDataset {VERSION} · seed {SEED} · SHA-256 {fingerprint}\nRun {run_id}\n")
    st.download_button("Download study report", text_export, file_name="SIMULATED-study-report.txt", mime="text/plain")
    study_path(ctx, factor, run_id)
