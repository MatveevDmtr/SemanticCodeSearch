"""Hide model-generated citation boilerplate while keeping ordinary prose intact."""

import re

_REFERENCE = r"\[[^\[\]\r\n]+:\d+(?:-\d+)?\]"
_SUPPORT_LABEL = re.compile(
    r"(?im)(?:^[ \t]*(?:[-+*]|\d+[.)]|#{1,6})[ \t]+)?"
    r"[*_`]{0,2}\bsupport(?:ing)?(?:\s+source)?\s+lab(?:el|le)s?"
    r"[*_`]{0,2}\s*:?[*_`]{0,2}\s*"
    rf"{_REFERENCE}(?:[ \t]*[,;]?[ \t]*{_REFERENCE})*[ \t]*\.?"
)


def clean_answer_text(text: str) -> str:
    return _SUPPORT_LABEL.sub("", text).strip()
