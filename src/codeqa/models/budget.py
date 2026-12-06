"""Conservative token bounds without downloading tokenizer/model weights."""


def truncate_for_tokens(text: str, max_tokens: int) -> str:
    """Bound UTF-8 bytes, reserving two special tokens; never split a code point.

    This deliberately underuses the budget for ASCII source. Unlike a generic
    chars/token ratio it is safe for BGE WordPiece and UTF-8 byte tokenizers.
    """
    if max_tokens < 4:
        raise ValueError("Token budget must be at least 4")
    return text.encode("utf-8")[: max_tokens - 2].decode("utf-8", errors="ignore")
