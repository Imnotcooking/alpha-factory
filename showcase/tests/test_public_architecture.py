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
