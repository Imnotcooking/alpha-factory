"""Public, source-linked architecture views for the existing Research pipeline."""

from html import escape
from pathlib import Path
from urllib.parse import urlencode

import streamlit as st

from showcase.native_research import pages
from showcase.native_research.architecture_diagrams import draw, focused_diagram, label_axis
from showcase.native_research.architecture_manifest import (
    ARTIFACTS, AUDITED_REF, COMPONENTS, FILES, REPOSITORY, SCHEMA, SECTIONS, node_summary,
)
from showcase.native_research.learner import findings
from showcase.native_research.methods import dates, render as render_methods, sample_period, table
from showcase.research.ui import _release_panel


DIAGRAM = Path(__file__).with_name("architecture.svg")


def file_detail(key, params):
    if key in ARTIFACTS:
        label, owner, explanation = ARTIFACTS[key]
        path = FILES[owner][0]
        st.subheader(label)
        st.write(explanation)
        st.markdown(f"[Related source · `{path}`]({REPOSITORY}{AUDITED_REF}/{path})")
        return
    path, section, _, caller, inputs, outputs = FILES[key]
    entries = [item for item in COMPONENTS if item.path == path]
    symbols = sorted({item.symbol for item in entries if item.symbol})
    evidence = sorted({item.evidence for item in entries if item.evidence})
    status = entries[0].status if entries else "Active public workflow"
    st.subheader(path.rsplit("/", 1)[-1])
    st.caption(f"{path} · {status}")
    st.write(node_summary(key)[1])
    st.markdown(f"**Callers** · {caller}  \n**Inputs** · {inputs}  \n**Outputs** · {outputs}")
    for item in entries:
        st.caption(item.flow)
    if symbols:
        st.caption("Symbols · " + ", ".join(symbols))
    st.markdown(f"[Pinned source]({REPOSITORY}{AUDITED_REF}/{path})")
    for test in evidence:
        st.markdown(f"[Verification · {test}]({REPOSITORY}{AUDITED_REF}/{test})")
    href = escape("?" + urlencode({**params, "section": section}), quote=True)
    st.html(f'<a href="{href}">Open {escape(SECTIONS[section])} diagram</a>')


def file_index():
    st.subheader("File and folder index")
    query = st.text_input("Find a file, folder or symbol").strip().casefold()
    folders = sorted({str(Path(path).parent) for path, *_ in FILES.values()})
    folder = st.selectbox("Folder", ["All folders", *folders])
    matching = [
        key for key, (path, _, role, *_) in FILES.items()
        if (folder == "All folders" or str(Path(path).parent) == folder)
        and query in f"{path} {role} ".casefold() + " ".join(
            item.symbol.casefold() for item in COMPONENTS if item.path == path
        )
    ]
    if not matching:
        st.info("No files match this search.")
        return None
    return st.selectbox("File details", [None, *matching],
                        format_func=lambda key: FILES[key][0] if key else "Select a file")


def section_controls(current):
    options = list(SECTIONS)
    suffix = current

    def change(key):
        st.query_params.pop("file", None)
        st.query_params["section"] = st.session_state[key]

    with st.container(key="architecture-wide"):
        key = f"architecture-tabs-{suffix}"
        st.radio("Architecture section", options, index=options.index(current), format_func=SECTIONS.get,
                 horizontal=True, key=key, on_change=change, args=(key,))
    with st.container(key="architecture-narrow"):
        key = f"architecture-select-{suffix}"
        st.selectbox("Architecture section", options, index=options.index(current), format_func=SECTIONS.get,
                     key=key, on_change=change, args=(key,))


def show_components(section):
    for item in COMPONENTS:
        if section != item.section:
            continue
        url = REPOSITORY + AUDITED_REF + "/" + item.path
        entry = f" · `{item.symbol}`" if item.symbol else ""
        st.markdown(f"[`{item.path}`]({url}) · {item.status}  \n**{item.name}**{entry}  \n{item.flow}")
        if item.evidence:
            st.caption(f"[Verification source]({REPOSITORY}{AUDITED_REF}/{item.evidence})")


def overview(ctx, bundle, params):
    rows, _, _, lineage = bundle
    sample = sample_period(rows)
    summary = findings(rows)
    name = pages.FACTORS[lineage["config"]["factor"]].name
    st.write("Streamlit owns routing and presentation. The study package owns data preparation, scoring "
             "and evaluation. The exporter accepts a completed run bundle. Operations has its own replay ledger.")
    st.caption("The saved public run uses fixed factors. There is no trained-model service on this path.")
    st.caption("Arrow labels identify calls, imports or data passed. Cylinders show in-memory or exported "
               "artifacts. A dashed border marks build configuration. Optional repository code is shown in focused tabs.")
    href = escape("?" + urlencode({**params, "section": "code"}), quote=True)
    st.html(f'<a href="{href}">Browse the file and folder index</a>')
    with st.expander("Worked synthetic run"):
        st.write(
            f"Follow {name} from a signal on {sample.signal_date:%d %b %Y} "
            f"to entry on {sample.entry_date:%d %b} and exit on {sample.exit_date:%d %b}. "
            f"The run has {summary['periods']} test windows, with mean rank IC {summary['rank_ic']:.4f}."
        )
        pages.link(ctx, "Results", "Open the evaluation, exact Python and interpretation",
                   record=lineage["config"]["factor"], run=lineage["run_id"])



def validation(rows, scores, params):
    st.write("The public engine evaluates three consecutive time blocks. The 252-session warm-up is shared. "
             "Development starts there, validation starts at floor(60% of sessions), and test at floor(80%).")
    offsets = (252, len(scores) * 60 // 100, len(scores) * 80 // 100, len(scores))
    boundary_rows = []
    for split, start, stop in zip(("Development", "Validation", "Test"), offsets, offsets[1:]):
        actual = rows.loc[rows.split.eq(split)]
        boundary_rows.append({
            "Split": split, "First allowed signal": scores.index[start].date(),
            "Last allowed exit": scores.index[stop - 1].date(),
            "Last actual exit": actual.exit_date.max().date(),
        })
    table(boundary_rows)
    label_axis(rows, scores.index)
    dates(rows, scores)
    st.write("Each label measures the return from the close after the signal through the close five sessions later. "
             "Five-session stride means neighbouring labels can share a boundary close. The evaluator cuts off "
             "windows before they cross a split boundary.")
    st.write("This is a chronological holdout with no cross-validation or learned preprocessing. Deterministic "
             "rolling features can use earlier historical observations, including before a split. There are no "
             "fold-local fitted transforms here. A future learned workflow would fit transforms and feature "
             "selection on each training fold before applying them to validation.")
    focused_diagram("validation", params)
    st.write("In label-interval cross-validation, purging removes training labels whose intervals overlap a test "
             "interval. An embargo withholds observations near the test boundary. Neither is a separate routine "
             "in this public run. The available repository feature audit uses a date gap and is not evidence "
             "of explicit label-end purging here. Repeatedly inspecting this visible holdout while changing settings "
             "also weakens its value as independent evidence.")
    st.markdown("[Marcos López de Prado, *Advances in Financial Machine Learning*, chapter 7]"
                "(https://www.wiley.com/en-ca/Advances%2Bin%2BFinancial%2BMachine%2BLearning-p-9781119482086)")


def architecture(ctx):
    st.title(pages.text(ctx, "Research Architecture", "研究架构"))
    st.html("""
        <style>
        .architecture-map { position: relative; max-width: 38rem; margin: auto; }
        .architecture-map img { display: block; width: 100%; height: auto; }
        .architecture-focused { display: block; width: 100%; height: auto; max-width: 29rem; margin: auto; }
        .architecture-map a { position: absolute; border-radius: 4px; }
        .architecture-map a:hover, .architecture-map a:focus-visible { outline: 2px solid #2879d4; }
        .architecture-tooltip {
            position: fixed; inset: auto; margin: 0; max-width: min(17rem, calc(100vw - 16px));
            padding: .5rem .65rem; color: white; background: #24344d; border: 0; border-radius: .4rem;
            font: 0.875rem/1.35 system-ui, sans-serif; box-shadow: 0 3px 12px #0003;
        }
        .st-key-architecture-narrow { display: none; }
        @media (max-width: 640px) {
            .st-key-architecture-wide { display: none; }
            .st-key-architecture-narrow { display: block; }
        }
        </style>
    """)
    section = st.query_params.get("section", "overview")
    if section not in SECTIONS:
        section = "overview"
    params = {"project": ctx["project"], "lang": ctx["lang"], **pages.navigation_context(), "section": section}
    selected_file = st.query_params.get("file")
    if selected_file in FILES or selected_file in ARTIFACTS:
        file_detail(selected_file, params)
    if section == "overview":
        draw(DIAGRAM, "app.py dispatches the public UI to pages.py. The pages call panel.py and study.py "
             "through ui.py. The evaluator calls factors.py. export.py packages evaluated rows and lineage.",
             params)
    section_controls(section)
    panel, fingerprint, _ = _release_panel()
    factor = pages.factor_context()
    bundle = pages.run_context(panel, fingerprint, factor)
    rows, scores, _, lineage = bundle
    run_id = lineage["run_id"]
    st.caption(f"{lineage['dataset_version']} · {pages.FACTORS[factor].name} · {run_id[:16]}")
    pages.link(ctx, "Lab", "Return to Experiment Lab", record=factor, run=run_id)
    st.header(SECTIONS[section])
    if section == "overview":
        overview(ctx, bundle, params)
    elif section == "data":
        focused_diagram("data", params)
        st.write("The public application reads seeded local data. It uses fictional issuer IDs, USD closes and "
                 "a weekday calendar. Filing availability is represented by a generated publication date. "
                 "No API keys, live feeds, private account state, quote snapshots, FX normalisation or refresh job power this study.")
        render_methods(panel, bundle, initial="Data quality", key=f"architecture-data-{run_id}",
                       choices=("Data quality", "Publication timing", "Inputs"))
        show_components(section)
    elif section in {"features", "backtest", "metrics"}:
        stages = {"features": "Features", "backtest": "Accounting & costs", "metrics": "Results"}
        focused_diagram({"features": "data", "backtest": "engine", "metrics": "lineage"}[section], params)
        if section == "backtest":
            st.write("The public engine combines pandas/NumPy cross-sectional calculations with a chronological loop "
                     "over five-session windows. The loop carries drifted weights between periods in each split. "
                     "It models fractional weights and next-close prices. It has no event queue, order book, "
                     "individual orders or broker fills. The linked Operations replay accounts for whole shares and cash independently.")
        render_methods(panel, bundle, initial=stages[section], key=f"architecture-{section}-{run_id}",
                       choices=(stages[section],))
        if section == "metrics":
            st.write("Returns compound multiplicatively and the displayed drawdown is a peak-to-trough decline "
                     "on the test path. Rank IC is unitless. This view does not report annualised Sharpe, information ratio "
                     "or forecast calibration for the saved evaluation.")
            pages.link(ctx, "Papers", "Read this run's interpretation and report", record=factor, run=run_id)
        show_components(section)
    elif section == "validation":
        validation(rows, scores, params)
        show_components(section)
    elif section == "performance":
        focused_diagram("engine", params)
        st.write("The public deployment installs the pinned showcase requirements and runs the pandas/NumPy evaluator. "
                 "The repository has an optional project-specific C++ extension, but this equity run does not build or call it.")
        st.write("Native performance for this workload is unverified. A native comparison would need equivalent outputs, a specified "
                 "workload and compiler/runtime, repeated timings, and setup and data-transfer costs.")
        show_components(section)
    else:
        focused_diagram("lineage", params)
        st.caption(f"Manifest {SCHEMA} · Audited public source {AUDITED_REF[:7]}")
        st.write("For the same run ID, match the dataset, configuration, dependency versions and evaluator source. "
                 "The Results archive contains exact factor Python and saved rows. Interpretation drafts are session-only "
                 "until exported against their lineage.")
        st.json(lineage, expanded=False)
        st.markdown("[Notebook setup and clean execution]"
                    f"({REPOSITORY}{AUDITED_REF}/notebooks/README.md)")
        indexed_file = file_index()
        if indexed_file:
            file_detail(indexed_file, params)
        st.caption("Optional repository modules and the legacy CLI have separate runtime paths. Proposed validation controls appear only as concepts.")
