"""Safe application errors; messages must not contain credentials or HTTP payloads."""


class CodeQAError(Exception):
    """A user-facing error with a stable, non-sensitive description."""


class RepositoryError(CodeQAError):
    """Invalid revision, source, or repository."""


class RepositoryOutsideRootError(RepositoryError):
    """The selected directory is outside the server's allowed repository root."""


class RepositoryUnavailableError(RepositoryError):
    """The selected directory cannot be accessed."""


class NotGitRepositoryError(RepositoryError):
    """The selected directory is not the root of a Git repository."""


class GitRevisionUnavailableError(RepositoryError):
    """The requested Git commit cannot be read."""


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


class ProfileNotConfiguredError(CodeQAError):
    """The selected server-side model profile has not been configured."""


class NativePickerError(CodeQAError):
    """The desktop's folder chooser is unavailable."""
