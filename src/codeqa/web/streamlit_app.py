"""Streamlit shell. Future results will be rendered using st.code(language='python')."""

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="SemanticCodeSearch", layout="wide")
    st.title("SemanticCodeSearch")
    st.caption("Поиск по Python-репозиторию и ответы со ссылками на исходный код")
    st.info("Это каркас проекта. Индексация, поиск и ответы моделей пока не реализованы.")
    with st.form("question"):
        st.text_input(
            "Что найти в репозитории?", placeholder="Где обрабатывается тайм-аут запроса?"
        )
        st.selectbox("Режим", ["Поиск по коду", "Ответ со ссылками"])
        st.form_submit_button("Найти", disabled=True)


if __name__ == "__main__":
    main()
