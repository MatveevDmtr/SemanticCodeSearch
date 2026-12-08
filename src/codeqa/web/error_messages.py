"""Translate known API codes, never raw HTTP bodies, into actionable UI text."""

import httpx

_STATUS_MESSAGES = {
    400: "Не удалось выполнить операцию с репозиторием. "
    "Проверьте путь, права доступа и состояние Git.",
    404: "Индекс пока отсутствует. Нажмите «Создать / обновить индекс» для этого репозитория.",
    409: "Индекс несовместим с настройками или сейчас обновляется. "
    "Проверьте индекс и повторите действие.",
    422: "Данные запроса имеют неверный формат. Проверьте путь к репозиторию и текст запроса.",
    501: "Системный выбор папки требует Zenity и графической сессии на машине API. "
    "Для Docker или запуска без рабочего стола введите путь вручную.",
    502: "Модель сейчас недоступна или вернула некорректный ответ. "
    "Проверьте сервер модели и повторите запрос.",
    503: "Сервис пока недоступен. Проверьте настройки API.",
    504: "Сервис не ответил вовремя. Повторите запрос позже.",
}
_CODE_MESSAGES = {
    "repository_not_git": "Выбранная папка не является Git-репозиторием. "
    "Выберите корень проекта с каталогом или файлом .git.",
    "repository_unavailable": "Выбранная папка не существует или недоступна на машине API. "
    "Проверьте путь и права доступа.",
    "repository_outside_root": "Выбранная папка находится вне разрешённого каталога. "
    "Проверьте CODEQA_REPOSITORY_ROOT в .env, с которым запущен API, и перезапустите API.",
    "git_revision_unavailable": "Не удалось прочитать коммит Git. Убедитесь, что в репозитории "
    "есть хотя бы один коммит и доступны его объекты.",
    "invalid_repository": "Не удалось прочитать данные Git. Проверьте права доступа к репозиторию "
    "и отсутствие конфликтов в индексе Git.",
    "index_busy": "Для этого индекса уже выполняется индексация или его версия изменилась. "
    "Дождитесь завершения и повторите действие.",
    "index_incompatible": "Индекс несовместим с репозиторием или настройками эмбеддингов. "
    "Проверьте профиль и переиндексируйте репозиторий.",
    "unconfigured": "Профиль выбранной модели не настроен. "
    "Проверьте .env или .env.remote на машине API и перезапустите сервис.",
}
_FIELD_MESSAGES = {
    "repository": "Укажите непустой путь к папке репозитория на машине API.",
    "profile": "Выберите доступную модель: локальную Qwen2.5 или удалённую Qwen-27B.",
    "query": "Введите поисковый запрос длиной от 1 до 4000 символов.",
    "question": "Введите вопрос длиной от 1 до 4000 символов.",
    "limit": "Количество результатов должно быть целым числом от 1 до 50.",
}


def error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, dict):
        code = detail.get("code")
        if isinstance(code, str) and code in _CODE_MESSAGES:
            return _CODE_MESSAGES[code]
    if response.status_code == 422 and isinstance(detail, list):
        messages = []
        for issue in detail:
            location = issue.get("loc") if isinstance(issue, dict) else None
            if isinstance(location, list) and location:
                field = location[-1]
                if isinstance(field, str) and field in _FIELD_MESSAGES:
                    messages.append(_FIELD_MESSAGES[field])
        if messages:
            return " ".join(dict.fromkeys(messages))
    return _STATUS_MESSAGES.get(
        response.status_code, "Сервис не смог обработать запрос. Повторите попытку позже."
    )
