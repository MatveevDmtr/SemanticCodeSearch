"""Server-owned model profiles and isolated indexes for selected repositories."""

import json
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from threading import Lock

import httpx
from pydantic import ValidationError
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsError

from codeqa.application import Application, open_application
from codeqa.config import Settings
from codeqa.errors import (
    ProfileNotConfiguredError,
    RepositoryOutsideRootError,
    RepositoryUnavailableError,
)
from codeqa.index.git import GitHistory
from codeqa.index.store import IndexStore, LanceIndexStore
from codeqa.web.native_picker import choose_directory
from codeqa.web.schemas import ModelProfile, ModelProfileId

_CHAT_FIELDS = {
    "chat_base_url",
    "chat_model",
    "chat_api_key",
    "chat_max_tokens",
    "chat_extra_body",
    "context_max_tokens",
}
_LABELS: dict[ModelProfileId, str] = {
    "local": "Qwen2.5 — локально",
    "remote": "Qwen-27B — удалённо",
}


class _FileProfile(Settings):
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # A process started with one profile must not overwrite another profile's credentials.
        return init_settings, dotenv_settings


@dataclass
class WorkspaceService:
    settings: Settings | None
    default: Application | None
    profile_files: Mapping[str, Path] = field(
        default_factory=lambda: {
            "local": Path(".env"),
            "remote": Path(".env.remote"),
        }
    )
    default_profile: ModelProfileId = "local"
    transport: httpx.BaseTransport | None = None
    _stores: OrderedDict[Path, IndexStore] = field(default_factory=OrderedDict, init=False)
    _store_lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def _settings(self, profile: ModelProfileId) -> Settings | None:
        if self.settings is None:
            return None
        if profile == self.default_profile:
            return self.settings
        path = self.profile_files.get(profile)
        if path is not None and path.is_file():
            try:
                return _FileProfile(
                    _env_file=path, **self.settings.model_dump(exclude=_CHAT_FIELDS)
                )
            except (ValidationError, SettingsError, OSError):
                return None
        return None

    def profiles(self) -> tuple[ModelProfile, ...]:
        return tuple(
            ModelProfile(
                id=profile,
                label=label,
                configured=self._settings(profile) is not None
                or (
                    self.settings is None
                    and profile == self.default_profile
                    and self.default is not None
                ),
            )
            for profile, label in _LABELS.items()
        )

    def _repository(self, value: str) -> Path:
        assert self.settings is not None
        try:
            root = self.settings.repository_root.expanduser().resolve(strict=True)
            path = Path(value).expanduser().resolve(strict=True)
        except (OSError, RuntimeError):
            raise RepositoryUnavailableError("Repository directory is unavailable") from None
        if not path.is_dir():
            raise RepositoryUnavailableError("Repository directory is unavailable")
        if not path.is_relative_to(root):
            raise RepositoryOutsideRootError(
                "Repository must be inside the configured repository root"
            )
        return path

    def _index_dir(self, repository: Path, settings: Settings) -> Path:
        repository_id = sha256(str(repository).encode()).hexdigest()
        if self.default is not None:
            with self.default.searcher.store.read() as view:
                if view is not None and view.manifest.repository_id == repository_id:
                    assert self.settings is not None
                    return self.settings.index_dir
        fingerprint = json.dumps(
            [
                str(repository),
                settings.embedding_model,
                settings.embedding_revision,
                settings.embedding_dimensions,
                settings.embedding_max_tokens,
                settings.max_file_bytes,
            ]
        )
        key = sha256(fingerprint.encode()).hexdigest()
        assert self.settings is not None
        return self.settings.index_dir / "repositories" / key

    def pick_repository(self) -> str | None:
        if self.settings is None:
            raise ProfileNotConfiguredError("The server is not configured")
        root = self._repository(str(self.settings.repository_root))
        selected = choose_directory(root)
        if selected is None:
            return None
        path = self._repository(str(selected))
        GitHistory(path).head()
        return str(path)

    def _store(self, directory: Path) -> IndexStore:
        if (
            self.default is not None
            and self.settings is not None
            and directory == self.settings.index_dir
        ):
            return self.default.searcher.store
        with self._store_lock:
            store = self._stores.pop(directory, None)
            if store is None:
                store = LanceIndexStore(directory)
            self._stores[directory] = store
            if len(self._stores) > 8:
                self._stores.popitem(last=False)
            return store

    @contextmanager
    def open(self, profile: ModelProfileId | None, repository: str | None) -> Iterator[Application]:
        if (
            repository is None
            and self.default is not None
            and (profile is None or (self.settings is None and profile == self.default_profile))
        ):
            yield self.default
            return
        settings = self._settings(profile or self.default_profile)
        if settings is None:
            raise ProfileNotConfiguredError("The selected model profile is not configured")
        path = self._repository(repository) if repository is not None else Path()
        if repository is not None:
            GitHistory(path).head()
        index_dir = (
            self._index_dir(path, settings) if repository is not None else settings.index_dir
        )
        with open_application(
            settings.model_copy(update={"index_dir": index_dir}),
            path,
            transport=self.transport,
            store=self._store(index_dir),
        ) as application:
            yield application
