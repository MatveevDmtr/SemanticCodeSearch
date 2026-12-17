"""Search repository code and show sourced answers using the HTTP API."""

import streamlit as st

from codeqa.answer.formatting import clean_answer_text
from codeqa.domain import Citation, Unit, is_markdown
from codeqa.web.client import APIError, CodeQAClient
from codeqa.web.help import show_help
from codeqa.web.schemas import AskResponse, ModelProfileId, SearchResponse

_SEARCH = "Поиск по коду"
_ASK = "Ответ со ссылками"


def _choose_repository() -> None:
    try:
        with CodeQAClient() as client:
            selected = client.pick_repository().path
    except APIError as error:
        st.session_state["picker_error"] = str(error)
    else:
        if selected is not None:
            st.session_state["repository"] = selected


def _show_code(code: str, path: str, start: int) -> None:
    lines = code.splitlines()
    width = len(str(start + len(lines) - 1))
    numbered = "\n".join(
        f"{number:>{width}} │ {line}" for number, line in enumerate(lines, start=start)
    )
    st.code(numbered, language="markdown" if is_markdown(path) else "python", line_numbers=False)


def _show_unit(unit: Unit) -> None:
    with st.container(border=True):
        st.subheader(unit.qualname)
        st.text(f"{unit.path}:{unit.start}-{unit.end}")
        if unit.docstring:
            st.caption(unit.docstring.splitlines()[0])
        _show_code(unit.code, unit.path, unit.start)


def _show_search(response: SearchResponse) -> None:
    st.caption(f"Снимок {response.snapshot_id}")
    if not response.hits:
        st.info("Совпадений не найдено.")
        return
    sources = [hit.unit for hit in response.hits if not is_markdown(hit.unit.path)]
    documents = [hit.unit for hit in response.hits if is_markdown(hit.unit.path)]
    if sources:
        st.subheader(f"Исходники · {len(sources)}")
        for unit in sources:
            _show_unit(unit)
    else:
        st.info("В этой выдаче нет исходников. Совпадения в документации доступны ниже.")
    if documents:
        with st.expander(f"Документация (.md) · {len(documents)}", expanded=False):
            for unit in documents:
                _show_unit(unit)


def _show_citation(citation: Citation, response: AskResponse) -> None:
    with st.expander(f"{citation.path}:{citation.start}-{citation.end}", expanded=False):
        source = next((item for item in response.sources if item.citation == citation), None)
        if source is None:
            st.info("Код источника недоступен. Повторите запрос после обновления API.")
            return
        st.caption(f"Контекст: строки {source.start}–{source.end} сохранённого файла.")
        _show_code(source.code, citation.path, source.start)


def _show_answer(response: AskResponse) -> None:
    st.caption(f"Снимок {response.snapshot_id}")
    st.markdown(clean_answer_text(response.answer.text))
    if response.answer.citations:
        st.subheader("Источники")
        sources = [item for item in response.answer.citations if not is_markdown(item.path)]
        documents = [item for item in response.answer.citations if is_markdown(item.path)]
        for citation in sources:
            _show_citation(citation, response)
        if documents:
            with st.expander(f"Документация (.md) · {len(documents)}", expanded=False):
                for citation in documents:
                    _show_citation(citation, response)


def _search_page() -> None:
    st.title("SemanticCodeSearch")
    st.caption("Найдите нужный код. Получите ответ с проверенными ссылками на исходники.")

    with CodeQAClient() as client:
        try:
            available = client.profiles()
            profiles = available.profiles
        except APIError as error:
            st.error(str(error))
            st.info("Запустите API приложения и обновите страницу.")
            return

    with st.sidebar:
        st.header("Рабочее пространство")
        selected: ModelProfileId = st.selectbox(
            "Модель ответа",
            options=[item.id for item in profiles],
            index=next(
                (
                    index
                    for index, item in enumerate(profiles)
                    if item.id == available.default_profile
                ),
                0,
            ),
            format_func=lambda value: next(item.label for item in profiles if item.id == value),
            key="model_profile",
        )
        configured = next(item.configured for item in profiles if item.id == selected)
        repository = st.text_input(
            "Путь к Git-репозиторию",
            placeholder="../pytorch",
            key="repository",
            help="Путь на машине API. Относительный путь считается от каталога запуска API.",
        ).strip()
        st.button("Выбрать папку…", key="browse_repository", on_click=_choose_repository)
        if picker_error := st.session_state.pop("picker_error", None):
            st.error(picker_error)
        st.caption("Пустой путь использует индекс, выбранный при запуске API.")
        if not configured:
            st.warning("Профиль этой модели не настроен на сервере API.")
        if selected == "remote":
            st.caption("Для удалённой модели должен работать SSH-туннель.")
        update = st.button(
            "Создать / обновить индекс",
            disabled=not repository or not configured,
            type="primary",
            key="index_repository",
        )
        st.caption("Индексируется последний коммит Git. Первый запуск может занять время.")

    selection = (selected, repository)
    if st.session_state.get("selection") != selection:
        st.session_state.pop("result", None)
        st.session_state["selection"] = selection
    if update:
        try:
            with st.spinner("Индексируем репозиторий…"), CodeQAClient() as client:
                report = client.index(repository, profile=selected).report
            st.success(
                f"Индекс обновлён: файлов — {report.files_processed}, "
                f"новых векторов — {report.units_embedded}, "
                f"пропущено — {report.files_skipped}."
            )
            st.session_state.pop("result", None)
        except APIError as error:
            st.error(str(error))

    mode = st.selectbox(
        "Режим",
        [_SEARCH, _ASK],
        key="mode",
        help="Поиск по коду показывает найденные фрагменты по описанию или имени. "
        "Ответ со ссылками объясняет код по вашему вопросу. Подробнее — в разделе справки.",
    )
    st.caption(
        "Найдите код по описанию или имени. Пример: retry on timeout или request_with_retry."
        if mode == _SEARCH
        else "Задайте вопрос о реализации. Пример: где задаётся тайм-аут запроса?"
    )
    with st.form("question"):
        query = st.text_input(
            "Что найти в репозитории?",
            placeholder="Где обрабатывается тайм-аут запроса?",
            max_chars=4000,
            key="query",
        )
        submitted = st.form_submit_button("Найти", disabled=not configured, type="primary")

    if submitted:
        query = query.strip()
        if not query:
            st.warning("Введите запрос.")
            return
        try:
            with st.spinner("Ищем в исходниках…"), CodeQAClient() as client:
                response = (
                    client.search(query, profile=selected, repository=repository or None)
                    if mode == _SEARCH
                    else client.ask(query, profile=selected, repository=repository or None)
                )
            st.session_state["result"] = response
        except APIError as error:
            st.session_state.pop("result", None)
            st.error(str(error))
            return

    saved = st.session_state.get("result")
    if saved is None:
        st.info("Укажите репозиторий слева или используйте текущий индекс, затем задайте вопрос.")
        return

    if isinstance(saved, SearchResponse):
        _show_search(saved)
    elif isinstance(saved, AskResponse):
        _show_answer(saved)


def main() -> None:
    st.set_page_config(page_title="SemanticCodeSearch", layout="wide")
    # Keep form values when visiting help, where these widgets are not rendered.
    for key in ("model_profile", "repository", "query", "mode"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    search = st.Page(_search_page, title="Поиск", default=True)
    help_page = st.Page(show_help, title="Справка", url_path="help")
    page = st.navigation([search, help_page], position="hidden")
    with st.sidebar:
        st.page_link(search, label="Поиск по репозиторию")
        st.page_link(help_page, label="Справка и примеры")
    page.run()


if __name__ == "__main__":
    main()
