"""Search repository code and show sourced answers using the HTTP API."""

import streamlit as st

from codeqa.web.client import APIError, CodeQAClient
from codeqa.web.schemas import AskResponse, SearchResponse

_SEARCH = "Поиск по коду"
_ASK = "Ответ со ссылками"


def _show_search(response: SearchResponse) -> None:
    st.caption(f"Снимок {response.snapshot_id}")
    if not response.hits:
        st.info("Совпадений не найдено.")
        return
    for hit in response.hits:
        unit = hit.unit
        with st.container(border=True):
            st.text(f"{unit.qualname}\n{unit.path}:{unit.start}-{unit.end}")
            st.code(unit.code, language="python", line_numbers=True)


def _show_answer(response: AskResponse) -> None:
    st.caption(f"Снимок {response.snapshot_id}")
    st.text(response.answer.text)
    if response.answer.citations:
        st.subheader("Источники")
        for citation in response.answer.citations:
            st.text(f"{citation.path}:{citation.start}-{citation.end}")


def main() -> None:
    st.set_page_config(page_title="SemanticCodeSearch", layout="wide")
    st.title("SemanticCodeSearch")
    st.caption("Поиск по Python-репозиторию и ответы со ссылками на исходный код")
    with st.form("question"):
        query = st.text_input(
            "Что найти в репозитории?",
            placeholder="Где обрабатывается тайм-аут запроса?",
            max_chars=4000,
        )
        mode = st.selectbox("Режим", [_SEARCH, _ASK])
        submitted = st.form_submit_button("Найти")

    if not submitted:
        return
    query = query.strip()
    if not query:
        st.warning("Введите запрос.")
        return

    try:
        with st.spinner("Выполняется запрос…"), CodeQAClient() as client:
            response = client.search(query) if mode == _SEARCH else client.ask(query)
    except APIError as error:
        st.error(str(error))
        return

    if isinstance(response, SearchResponse):
        _show_search(response)
    else:
        _show_answer(response)


if __name__ == "__main__":
    main()
