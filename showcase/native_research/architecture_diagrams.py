"""Focused views of the public pipeline and the selected run's label intervals."""

from base64 import b64encode
from functools import lru_cache
from html import escape
from pathlib import Path
import re
from urllib.parse import urlencode
from xml.etree import ElementTree

import altair as alt
import pandas as pd
import streamlit as st

from showcase.native_research.architecture_manifest import ARTIFACTS, FILES, node_summary

ASSETS = Path(__file__).with_name("architecture_diagrams")
TOOLTIPS = Path(__file__).with_name("architecture_tooltips.js")
TEXT = {
    "data": (
        "Data cleaning and feature flow",
        "Seeded quotes and quarterly filings pass key and numeric quote checks. The adapter joins "
        "the most recent available filing for each issuer. The factor computes scores from dated "
        "inputs and the evaluator ranks eligible issuers at the signal close.",
    ),
    "engine": (
        "Public evaluator and separate execution paths",
        "Experiment settings feed the public pandas and NumPy evaluator. Only a curated baseline "
        "evidence link goes to the separate Operations simulation, which accounts for cash and fills. "
        "Outside this run, the repository has an event-driven teaching notebook and an optional "
        "native loader for C++ Hurst and tick bindings.",
    ),
    "validation": (
        "Conceptual purge and embargo compared with the repository date-gap helper",
        "Purging removes training labels that overlap test label intervals. An embargo withholds "
        "training observations just after a test block. The separate repository helper imposes a gap "
        "around test-block dates using a single row date. Without explicit label ends it cannot "
        "check each training label for interval overlap. Neither routine runs in this public evaluation.",
    ),
    "lineage": (
        "Run identity, saved results and interpretation",
        "The data digest, configuration and code hashes contribute to the run ID. The results "
        "archive holds evaluated rows, exact Python and lineage. An exported interpretation "
        "is tied to the run and dataset; public editing is session-only.",
    ),
}


@lru_cache(maxsize=5)
def diagram_assets(path):
    """Extract clickable file bounds from a locally rendered Mermaid SVG."""
    raw = path.read_bytes()
    svg = ElementTree.fromstring(raw)
    ns = "{http://www.w3.org/2000/svg}"
    _, _, width, height = map(float, svg.attrib["viewBox"].split())
    areas = []
    for node in svg.iter(ns + "g"):
        if "node" not in node.attrib.get("class", "").split():
            continue
        key = re.search(r"-flowchart-(\w+)-\d+$", node.attrib["id"]).group(1)
        if key not in FILES and key not in ARTIFACTS:
            raise ValueError(f"Diagram node has no public explanation: {key}")
        parent = next((link for link in svg.iter(ns + "a") if node in link), node)
        x, y = map(float, parent.attrib["transform"].removeprefix("translate(").rstrip(")").split(","))
        rect = node.find(ns + "rect")
        if rect is not None:
            dx, dy, w, h = (float(rect.attrib[name]) for name in ("x", "y", "width", "height"))
        else:
            # Mermaid cylinders use symmetric elliptical ends and one vertical segment.
            shape = next(node.iter(ns + "path"))
            path_values = re.match(r"M0,([^ ]+) a([^,]+),.*? l0,([^ ]+)", shape.attrib["d"])
            radius_y, radius_x, side = map(float, path_values.groups())
            w, h = 2 * radius_x, 2 * radius_y + side
            dx, dy = -radius_x, -h / 2
        left = 100 * (x + dx) / width
        top = 100 * (y + dy) / height
        areas.append((key, f"left:{left}%;top:{top}%;width:{100*w/width}%;height:{100*h/height}%"))
    return b64encode(raw).decode("ascii"), areas


def draw(path, alternate, params, *, focused=False):
    # The SVG is a passive image. Only allow-listed HTML anchors receive focus.
    image, areas = diagram_assets(path)
    links = []
    for key, bounds in areas:
        filename, explanation = node_summary(key)
        tooltip_id = f"architecture-{path.stem}-{key}"
        href = escape("?" + urlencode({**params, "file": key}), quote=True)
        links.append(
            f'<a href="{href}" style="{bounds}" aria-label="{escape(filename)}" aria-describedby="{tooltip_id}"></a>'
            f'<span class="architecture-tooltip" id="{tooltip_id}" popover="manual" role="tooltip">'
            f'{escape(explanation)}</span>'
        )
    kind = " architecture-focused" if focused else ""
    st.html(
        f'<div class="architecture-map{kind}" role="group" aria-label="Research file diagram">'
        f'<img src="data:image/svg+xml;base64,{image}" alt="{escape(alternate, quote=True)}">'
        + "".join(links) + "</div><script>" + TOOLTIPS.read_text() + "</script>",
        unsafe_allow_javascript=True,
    )
    st.caption(alternate)


def focused_diagram(kind, params):
    title, alternative = TEXT[kind]
    st.markdown(f"**{title}**")
    draw(ASSETS / f"{kind}.svg", alternative, params, focused=True)


def label_windows(rows):
    """Pick real rows on both sides of the validation/test boundary."""
    validation = rows.loc[rows["split"].eq("Validation")].tail(1)
    test = rows.loc[rows["split"].eq("Test")].head(2)
    combined = pd.concat([validation, test], ignore_index=True)
    combined["Window"] = combined["split"] + " · " + combined["signal_date"].dt.strftime("%d %b")
    return combined


def label_axis(rows, score_dates):
    windows = label_windows(rows)
    test_boundary = score_dates[len(score_dates) * 80 // 100]
    sort = windows["Window"].tolist()
    y = alt.Y("Window:N", title=None, sort=sort, axis=alt.Axis(labelLimit=80))
    domain = [
        windows["signal_date"].min().to_pydatetime(),
        (windows["exit_date"].max() + pd.Timedelta(days=1)).to_pydatetime(),
    ]
    axis = alt.Axis(format="%d %b", tickCount=4)
    scale = alt.Scale(domain=domain)
    bars = alt.Chart(windows).mark_bar(size=10).encode(
        x=alt.X("entry_date:T", title="Session date", axis=axis, scale=scale),
        x2="exit_date:T",
        y=y,
        color=alt.Color("split:N", legend=None),
        tooltip=[
            alt.Tooltip("entry_date:T", title="Entry close", format="%Y-%m-%d"),
            alt.Tooltip("exit_date:T", title="Exit close", format="%Y-%m-%d"),
        ],
    )
    signals = alt.Chart(windows).mark_point(shape="diamond", filled=True, color="#4b515a").encode(
        x=alt.X("signal_date:T", axis=axis, scale=scale),
        y=y,
        tooltip=alt.Tooltip("signal_date:T", title="Signal close", format="%Y-%m-%d"),
    )
    boundary = alt.Chart(pd.DataFrame({"Date": [test_boundary]})).mark_rule(
        strokeDash=[4, 4], color="#4b515a"
    ).encode(x=alt.X("Date:T", axis=axis, scale=scale))
    st.markdown("**Label intervals at the test boundary**")
    st.altair_chart(
        (boundary + bars + signals).properties(
            height=120, description="Actual signal and label dates around the selected run's test boundary."
        ),
        width="stretch",
    )
    st.caption(f"Diamonds mark signal closes. Bars span entry to exit closes. The dashed rule marks "
               f"the first allowed test signal on {test_boundary:%d %b %Y}.")
    with st.expander("Read the dates as text"):
        for row in windows.itertuples():
            st.write(f"{row.split} · signal {row.signal_date:%d %b %Y} · label from the "
                     f"{row.entry_date:%d %b %Y} close to the {row.exit_date:%d %b %Y} close.")
