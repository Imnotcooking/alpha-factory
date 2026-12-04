from collections import Counter
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

from showcase.native_research.architecture_manifest import COMPONENTS, EDGES, FILES, NODES, SECTIONS, mermaid


ROOT = Path(__file__).resolve().parents[2]
SVG = "{http://www.w3.org/2000/svg}"
XLINK = "{http://www.w3.org/1999/xlink}"


def test_public_manifest_sources_and_master_diagram_agree():
    for entry in COMPONENTS:
        assert entry.section in SECTIONS
        for relative in filter(None, (entry.path, entry.evidence)):
            path = ROOT / relative
            assert path.is_relative_to(ROOT) and path.is_file()
        if entry.symbol:
            assert entry.symbol in (ROOT / entry.path).read_text()
    assert all(left in NODES and right in (*NODES, "archive") for left, right, _ in EDGES)
    for path, section, role, caller, inputs, outputs in FILES.values():
        assert (ROOT / path).is_file()
        assert section in SECTIONS
        assert all((role, caller, inputs, outputs))
    assert "```mermaid\n" + mermaid() + "```" in (ROOT / "README.md").read_text()
    svg = ElementTree.parse(ROOT / "showcase/native_research/architecture.svg")
    targets = Counter(unquote(a.attrib[XLINK + "href"]) for a in svg.iter(SVG + "a"))
    assert targets == Counter("#file-" + key for key in NODES)
    for node in svg.iter(SVG + "a"):
        key = node.attrib[XLINK + "href"].removeprefix("#file-")
        filename = Path(FILES[key][0]).name
        assert "".join(node.itertext()).strip().startswith(filename)
    assert not any(node.tag in {SVG + "script", SVG + "foreignObject", SVG + "image"} for node in svg.iter())
    for node in svg.iter():
        for key, value in node.items():
            assert not key.lower().startswith("on")
            if key.endswith("href"):
                assert value.startswith("#file-")


def test_focused_svgs_match_mermaid_and_have_safe_text_alternatives():
    from showcase.native_research.architecture_diagrams import ASSETS, TEXT

    assert {path.stem for path in ASSETS.glob("*.svg")} == set(TEXT)
    for key, (_, alternative) in TEXT.items():
        assert alternative
        source = (ASSETS / f"{key}.mmd").read_text()
        svg = ElementTree.parse(ASSETS / f"{key}.svg")
        expected = {line.split("#file-")[1].split('"')[0] for line in source.splitlines()
                    if line.startswith("    click ")}
        actual = {node.attrib[XLINK + "href"].removeprefix("#file-") for node in svg.iter(SVG + "a")}
        assert actual == expected
        for node in svg.iter(SVG + "a"):
            key = node.attrib[XLINK + "href"].removeprefix("#file-")
            assert "".join(node.itertext()).strip().startswith(Path(FILES[key][0]).name)
        assert not any(node.tag in {SVG + "script", SVG + "foreignObject", SVG + "image"}
                       for node in svg.iter())
        for node in svg.iter():
            for attribute, value in node.attrib.items():
                assert not attribute.lower().startswith("on")
                if attribute.endswith("href"):
                    assert value.startswith("#file-")



def test_boundary_diagram_uses_actual_reference_run_label_intervals():
    from showcase.native_research.architecture_diagrams import label_windows
    from showcase.research.panel import from_release
    from showcase.research.study import baseline, run
    from showcase.synthetic import generate

    _, prices, statements = generate()
    rows, scores, _, lineage = run(from_release(prices, statements), baseline("momentum_12_1"))
    windows = label_windows(rows)
    boundary = scores.index[len(scores) * 80 // 100]
    assert lineage["run_id"] == "4830dd4cb164d165411847312691f255f7662d1d913a5783b1cbcdc98457c42f"
    assert windows["split"].tolist() == ["Validation", "Test", "Test"]
    assert windows.iloc[0].exit_date < boundary == windows.iloc[1].signal_date
    assert windows.iloc[1].exit_date == windows.iloc[2].entry_date
    for row in windows.itertuples():
        assert row.signal_date < row.entry_date < row.exit_date


def test_file_index_searches_symbols_and_filters_by_real_folder():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
from showcase.native_research.architecture import file_detail, file_index

selected = file_index()
if selected:
    file_detail(selected, {"section": "code"})
""").run()
    app.text_input[0].set_value("build_purged_time_folds").run()
    assert not app.exception
    assert app.selectbox[1].options == [
        "Select a file", "src/oqp/research/ml/evaluation/oos_mda.py",
    ]
    app.selectbox[1].set_value("mda").run()
    assert app.subheader[-1].value == "oos_mda.py"
    assert any("Pinned source" in item.value for item in app.markdown)
    app.selectbox[0].set_value("showcase/research").run()
    assert app.info[0].value == "No files match this search."


def test_every_rendered_node_has_and_shares_a_public_explanation():
    from showcase.native_research.architecture_diagrams import ASSETS, diagram_assets
    from showcase.native_research.architecture_manifest import FILE_EXPLANATIONS, node_summary

    assert set(FILE_EXPLANATIONS) == set(FILES)
    for path in [ROOT / "showcase/native_research/architecture.svg", *ASSETS.glob("*.svg")]:
        svg = ElementTree.parse(path)
        count = sum("node" in node.attrib.get("class", "").split() for node in svg.iter(SVG + "g"))
        _, areas = diagram_assets(path)
        assert len(areas) == count
        assert len({key for key, _ in areas}) == count
        for key, bounds in areas:
            label, explanation = node_summary(key)
            assert label and 15 < len(explanation) < 120
            assert all(0 <= float(dimension.split(":")[1].rstrip("%")) <= 100
                       for dimension in bounds.split(";"))
