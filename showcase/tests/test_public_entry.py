from pathlib import Path

from streamlit.testing.v1 import AppTest

from showcase.synthetic import DISCLOSURE


def test_public_entry_starts_without_credentials():
    entry = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(entry)).run(timeout=30)

    assert not app.exception
    assert app.title[0].value == "From factor research to portfolio decisions"
    assert any(DISCLOSURE in element.proto.body for element in app.get("html"))
