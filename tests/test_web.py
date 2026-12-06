from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_web_explains_scaffold_and_disables_submission() -> None:
    path = Path(__file__).parents[1] / "src/codeqa/web/streamlit_app.py"
    app = AppTest.from_file(str(path)).run()
    assert not app.exception
    assert app.button[0].disabled
    assert "каркас" in app.info[0].value.lower()
