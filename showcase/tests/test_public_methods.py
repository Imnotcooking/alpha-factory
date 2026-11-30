import pytest
from streamlit.testing.v1 import AppTest

from showcase.native_research.methods import STAGES
from showcase.research.panel import from_release
from showcase.research.study import Config, data_digest, run
from showcase.synthetic import generate


def test_methods_keep_the_exact_variant_and_render_every_stage():
    _, prices, filings = generate()
    panel = from_release(prices, filings)
    rows, _, source, lineage = run(panel, Config("sma_trend", 100, 25), data_digest(panel))
    run_id = lineage["run_id"]

    app = AppTest.from_string("""
from showcase.native_research.methods import render
from showcase.research.study import Config
from showcase.research.ui import _release_panel, _study

panel, fingerprint, _ = _release_panel()
bundle = _study(panel, Config("sma_trend", 100, 25), fingerprint)
render(panel, bundle, key="methods")
""").run(timeout=30)

    assert not app.exception
    for stage in STAGES:
        app.selectbox(key="methods").set_value(stage).run(timeout=30)
        assert not app.exception, stage
        assert app.code[0].value == run_id
        assert any("100 sessions of lookback · 25 bps" in caption.value for caption in app.caption)
        if stage == "Features":
            assert app.code[1].value == source.rstrip()
        if stage == "Accounting & costs":
            first = rows.loc[rows["split"].eq("Test")].iloc[0]
            expected = [first.gross, first.net - first.gross, first.net]
            assert list(app.dataframe[0].value["Return or change"]) == pytest.approx(expected)


def test_public_draft_is_isolated_and_can_be_cleared():
    entry = """
from showcase.native_research.pages import review_editor

review_editor({"run_id": "sample-run", "data_sha256": "sample-dataset"})
"""
    first = AppTest.from_string(entry).run()
    first.text_area[0].set_value("Fictional note about uncertainty.").run()
    first.button(key="wf_native_note_sample-run_save").click().run()

    assert first.success[0].value == "Interpretation saved for this run."
    second = AppTest.from_string(entry).run()
    assert second.text_area[0].value == ""
    first.button(key="wf_native_note_sample-run_clear").click().run()
    assert first.text_area[0].value == ""
