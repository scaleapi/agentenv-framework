"""Backend-agnostic secret store abstraction over string-keyed secrets."""

from __future__ import annotations

from abc import ABC, abstractmethod


class SecretStore(ABC):
    """Backend-selectable secret source, selected by ``AGENT_ENV_SECRET_STORE`` /
    ``[stores.secret]`` — local env/file (default), AWS Secrets Manager, or a custom backend."""

    @classmethod
    def from_config(cls, **config) -> SecretStore:
        """Construct from a resolved config table; backends that build a client override this."""
        return cls(**config)

    @abstractmethod
    def get(self, name: str) -> str | None:
        """The secret value for ``name``, or ``None`` if it is not present."""

    def referenceable(self, name: str) -> bool:
        """Whether a task, an environment or a run may name ``name`` in a ``secret:`` reference. Their authors
        choose the name and the value goes where they send it, so a store holding more than their secrets says no,
        and one that reads ``name`` from a process variable says what ``Config.env_referenceable(name)`` says."""
        return True
