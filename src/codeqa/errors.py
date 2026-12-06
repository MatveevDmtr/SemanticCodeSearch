"""Safe application errors; messages must not contain credentials or HTTP payloads."""


class CodeQAError(Exception):
    """A user-facing error with a stable, non-sensitive description."""


class RepositoryError(CodeQAError):
    """Invalid revision, source, or repository."""


class SourceParseError(RepositoryError):
    """A source file cannot be parsed by the running Python interpreter."""


class IndexNotFoundError(CodeQAError):
    """No published index exists."""


class IndexConflictError(CodeQAError):
    """The index changed while an update was being prepared."""


class IndexCompatibilityError(CodeQAError):
    """The persisted index does not match the requested model or repository."""


class ModelError(CodeQAError):
    """An unavailable or invalid HTTP model response."""
