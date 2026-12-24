"""Runtime configuration for the dataset viewer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ViewerConfig:
    """Static configuration for a viewer instance.

    Attributes:
        datasets_root: Directory scanned to discover datasets. A dataset is a
            subdirectory containing both ``data/`` and ``problem_definitions/``
            (or the root may itself be such a folder). When ``None``, the
            viewer starts without a root and the user is expected to pick one
            interactively (when ``allow_root_change`` is True).
        export_version: Opaque string mixed into the artifact cache key. Bump
            when export logic changes.
        extra_cache_key_fields: Extra fields serialised into the cache key.
        browse_roots: Directories the viewer is allowed to expose through the
            built-in file browser / datasets-root text field. Every candidate
            path must be a descendant of at least one of these roots. When
            empty, defaults to ``(Path.home(),)`` at the service level.
        allow_root_change: When ``True`` (default), the trame UI exposes a
            panel to change the datasets root at runtime. Set to ``False`` for
            public deployments (e.g. Hugging Face Spaces) where the root must
            remain fixed to what the operator configured.
        initial_dataset_id: Dataset selected when the viewer starts. When
            ``None``, the first discovered local dataset is selected, falling
            back to the first Hub dataset.
        allow_dataset_change: When ``True`` (default), the trame UI exposes the
            dataset dropdown. Set to ``False`` to pin the selection configured
            by ``initial_dataset_id`` / startup discovery. The datasets root and
            the Hub dataset list are then fixed too.
        host: Bind address of the server. Requests can be addressed to it, to
            ``localhost`` and to any IP address.
        allowed_hosts: Other names, without port, that browsers use to reach the
            viewer.
    """

    datasets_root: Path | None = None
    export_version: str = "1"
    extra_cache_key_fields: dict[str, str] = field(default_factory=dict)
    browse_roots: tuple[Path, ...] = ()
    allow_root_change: bool = True
    initial_dataset_id: str | None = None
    allow_dataset_change: bool = True
    host: str = "127.0.0.1"
    allowed_hosts: tuple[str, ...] = ()

    @property
    def allow_source_change(self) -> bool:
        """Whether the datasets root and the Hub dataset list can change.

        Another root or list can replace the selected dataset, so both locks
        fix them.
        """
        return self.allow_root_change and self.allow_dataset_change
