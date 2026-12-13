from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_starts_without_api_key():
    entrypoint = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(entrypoint).run(timeout=30)
    assert not app.exception
    assert len(app.title) == 1
    assert len(app.get("file_uploader")) == 1
    assert len(app.get("chat_input")) == 1
