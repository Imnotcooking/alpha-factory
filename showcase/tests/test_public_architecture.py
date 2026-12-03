from collections import Counter
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

from showcase.native_research.architecture_manifest import COMPONENTS, EDGES, NODES, SECTIONS, mermaid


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
    assert all(left in NODES and right in NODES for left, right, _ in EDGES)
    assert "```mermaid\n" + mermaid() + "```" in (ROOT / "README.md").read_text()
    svg = ElementTree.parse(ROOT / "showcase/native_research/architecture.svg")
    targets = Counter(unquote(a.attrib[XLINK + "href"]) for a in svg.iter(SVG + "a"))
    assert targets == Counter("#section-" + section for _, section in NODES.values())
    for (label, section), node in zip(NODES.values(), svg.iter(SVG + "a"), strict=True):
        assert "".join(node.itertext()).strip() == label
        assert node.attrib[XLINK + "href"] == f"#section-{section}"
    assert not any(node.tag in {SVG + "script", SVG + "foreignObject", SVG + "image"} for node in svg.iter())
    for node in svg.iter():
        for key, value in node.items():
            assert not key.lower().startswith("on")
            if key.endswith("href"):
                assert value.startswith("#section-")


def test_focused_svgs_match_mermaid_and_have_safe_text_alternatives():
    from showcase.native_research.architecture_diagrams import ASSETS, TEXT

    assert {path.stem for path in ASSETS.glob("*.svg")} == set(TEXT)
    for key, (_, alternative) in TEXT.items():
        assert alternative
        source = (ASSETS / f"{key}.mmd").read_text()
        svg = ElementTree.parse(ASSETS / f"{key}.svg")
        labels = {
            line.split('["')[1].split('"]')[0] for line in source.splitlines() if '["' in line
        }
        rendered = {" ".join(" ".join(node.itertext()).split()) for node in svg.iter(SVG + "text")}
        assert labels <= rendered
        assert not any(node.tag in {SVG + "script", SVG + "foreignObject", SVG + "image", SVG + "a"}
                       for node in svg.iter())
        assert not any(key.endswith("href") or key.lower().startswith("on")
                       for node in svg.iter() for key in node.attrib)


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
