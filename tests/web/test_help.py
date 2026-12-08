"""The concise help page is useful without an API or model connection."""

from streamlit.testing.v1 import AppTest


def render_help() -> None:
    from codeqa.web.help import show_help

    show_help()


def test_help_explains_modes_queries_and_sources_offline() -> None:
    app = AppTest.from_function(render_help).run()
    assert not app.exception
    text = "\n".join(block.value for block in app.markdown)
    assert "Поиск по коду" in text and "Ответ со ссылками" in text
    assert "retry on timeout" in text and "тайм-аут" in text
    assert "последний коммит" in text and "источника" in text
    assert len(text.split()) < 350
