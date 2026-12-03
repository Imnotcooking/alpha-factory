"""Public, source-linked architecture views for the existing Research pipeline."""

from base64 import b64encode
from functools import lru_cache
from html import escape
from pathlib import Path
from urllib.parse import urlencode
from xml.etree import ElementTree

import streamlit as st

from showcase.native_research import pages
from showcase.native_research.architecture_diagrams import focused_diagram, label_axis
from showcase.native_research.architecture_manifest import (
    AUDITED_REF, COMPONENTS, NODES, REPOSITORY, SCHEMA, SECTIONS,
)
from showcase.native_research.learner import findings
from showcase.native_research.methods import dates, render as render_methods, sample_period, table
from showcase.research.ui import _release_panel


DIAGRAM = Path(__file__).with_name("architecture.svg")


@lru_cache(maxsize=1)
def diagram_assets():
    """Read the checked-in Mermaid render and its node bounds for HTML links."""
    raw = DIAGRAM.read_bytes()
    svg = ElementTree.fromstring(raw)
    namespace = "{http://www.w3.org/2000/svg}"
    _, _, width, height = map(float, svg.attrib["viewBox"].split())
    areas = []
    for (label, section), node in zip(NODES.values(), svg.iter(namespace + "a"), strict=True):
        center_x, center_y = map(float, node.attrib["transform"].removeprefix("translate(").rstrip(")").split(","))
        rect = next(node.iter(namespace + "rect"))
        left = 100 * (center_x + float(rect.attrib["x"])) / width
        top = 100 * (center_y + float(rect.attrib["y"])) / height
        link_width = 100 * float(rect.attrib["width"]) / width
        link_height = 100 * float(rect.attrib["height"]) / height
        areas.append((label, section, f"left:{left}%;top:{top}%;width:{link_width}%;height:{link_height}%"))
    return b64encode(raw).decode("ascii"), areas


def draw_map(ctx):
    # A passive image keeps Streamlit's HTML sanitization intact. The keyboard-
    # accessible HTML links sit over the locally rendered Mermaid node bounds.
    image, areas = diagram_assets()
    params = {"project": ctx["project"], "lang": ctx["lang"], **pages.navigation_context()}
    links = []
    for label, section, bounds in areas:
        href = escape("?" + urlencode({**params, "section": section}), quote=True)
        links.append(f'<a href="{href}" style="{bounds}" aria-label="{escape(label)}"></a>')
    st.html(
        '<div class="architecture-map" role="group" aria-label="Research architecture map">'
        f'<img src="data:image/svg+xml;base64,{image}" alt="Research architecture flowchart">'
        + "".join(links) + "</div>"
    )
    with st.expander("Text alternative for the map"):
        st.write(
            "The Lab supplies experiment settings. The data adapter supplies dated inputs to the factor, "
            "which produces scores. The evaluator applies time splits, returns and costs. Results link "
            "to exact code and lineage, and curated baseline evidence links to the separate Operations replay."
        )
        st.write("Use the section controls below for the same destinations as the diagram.")


def section_controls(current):
    options = list(SECTIONS)
    suffix = current

    def change(key):
        st.query_params["section"] = st.session_state[key]

    with st.container(key="architecture-wide"):
        key = f"architecture-tabs-{suffix}"
        st.radio("Architecture section", options, index=options.index(current), format_func=SECTIONS.get,
                 horizontal=True, key=key, on_change=change, args=(key,))
    with st.container(key="architecture-narrow"):
        key = f"architecture-select-{suffix}"
        st.selectbox("Architecture section", options, index=options.index(current), format_func=SECTIONS.get,
                     key=key, on_change=change, args=(key,))


def show_components(section, query=""):
    for item in COMPONENTS:
        if section != "code" and section != item.section:
            continue
        searchable = f"{item.name} {item.path} {item.symbol} {item.status} {item.flow}".casefold()
        if query.casefold() not in searchable:
            continue
        url = REPOSITORY + AUDITED_REF + "/" + item.path
        entry = f" · `{item.symbol}`" if item.symbol else ""
        st.markdown(f"**{item.name}** · {item.status}  \n[`{item.path}`]({url}){entry}  \n{item.flow}")
        if item.evidence:
            st.caption(f"[Verification source]({REPOSITORY}{AUDITED_REF}/{item.evidence})")


def overview(ctx, bundle):
    rows, _, _, lineage = bundle
    sample = sample_period(rows)
    summary = findings(rows)
    name = pages.FACTORS[lineage["config"]["factor"]].name
    st.write(
        f"Follow {name} from a signal observed on {sample.signal_date:%d %b %Y} "
        f"to entry on {sample.entry_date:%d %b} and exit on {sample.exit_date:%d %b}. "
        f"The selected run has {summary['periods']} test windows with a mean rank IC of {summary['rank_ic']:.4f}."
    )
    st.caption(
        "Solid arrows show data or configuration flow. The dashed arrow carries a saved evidence reference. "
        "Active readers display or export results. Engine components marked as used produce the saved run. Other deployments require their own runtime evidence."
    )
    show_components("overview")
    pages.link(ctx, "Results", "Open the evaluation, exact Python and interpretation",
               record=lineage["config"]["factor"], run=lineage["run_id"])


def validation(rows, scores):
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
    focused_diagram("validation")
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
    if section == "overview":
        draw_map(ctx)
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
        overview(ctx, bundle)
    elif section == "data":
        focused_diagram("data")
        st.write("The public application reads seeded local data. It uses fictional issuer IDs, USD closes and "
                 "a weekday calendar. Filing availability is represented by a generated publication date. "
                 "No API keys, live feeds, private account state, quote snapshots, FX normalisation or refresh job power this study.")
        render_methods(panel, bundle, initial="Data quality", key=f"architecture-data-{run_id}",
                       choices=("Data quality", "Publication timing", "Inputs"))
        show_components(section)
    elif section in {"features", "backtest", "metrics"}:
        stages = {"features": "Features", "backtest": "Accounting & costs", "metrics": "Results"}
        focused_diagram({"features": "data", "backtest": "engine", "metrics": "lineage"}[section])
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
        validation(rows, scores)
        show_components(section)
    elif section == "performance":
        focused_diagram("engine")
        st.write("The public deployment installs the pinned showcase requirements and runs the pandas/NumPy evaluator. "
                 "The repository has an optional project-specific C++ extension, but this equity run does not build or call it.")
        st.write("Native performance for this workload is unverified. A native comparison would need equivalent outputs, a specified "
                 "workload and compiler/runtime, repeated timings, and setup and data-transfer costs.")
        show_components(section)
    else:
        focused_diagram("lineage")
        st.caption(f"Manifest {SCHEMA} · Audited public source {AUDITED_REF[:7]}")
        st.write("For the same run ID, match the dataset, configuration, dependency versions and evaluator source. "
                 "The Results archive contains exact factor Python and saved rows. Interpretation drafts are session-only "
                 "until exported against their lineage.")
        st.json(lineage, expanded=False)
        st.markdown("[Notebook setup and clean execution]"
                    f"({REPOSITORY}{AUDITED_REF}/notebooks/README.md)")
        query = st.text_input("Find a component, file or function")
        show_components(section, query.strip())
