from pathlib import Path

from streamlit.testing.v1 import AppTest

from showcase.synthetic import DISCLOSURE


def test_public_entry_starts_without_credentials():
    entry = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(entry)).run(timeout=30)

    assert not app.exception
    assert any("<h1>Research overview</h1>" in element.proto.body for element in app.get("html"))
    assert any(DISCLOSURE in element.value for element in app.caption)


def test_operations_backlink_selects_the_matching_research_baseline():
    app = AppTest.from_string("from showcase.research import render; render()")
    app.query_params.update(
        factor="ker", instrument="SIM-EQ-015", evidence="SIM-EVIDENCE-ker-V1",
    )
    app.run(timeout=30)

    assert not app.exception
    assert app.radio(key="research_page").value == "Factor library"
    assert app.selectbox(key="research_factor").value == "ker"
    assert app.selectbox(key="research_evaluation_ker").value.cost_bps == 10
    assert any("SIM-EVIDENCE-ker-V1 · Fictional instrument SIM-EQ-015" in item.value for item in app.caption)
