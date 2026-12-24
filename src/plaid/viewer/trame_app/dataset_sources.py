"""Datasets of the viewer: selection, datasets root and Hub repositories."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from plaid.viewer.services import PlaidDatasetService
from plaid.viewer.trame_app.vtk_pipeline import _silence_stderr

logger = logging.getLogger(__name__)


def _select_initial_dataset_id(
    configured_id: str | None,
    local_dataset_ids: list[str],
    hub_dataset_ids: list[str],
) -> str | None:
    """Return the startup dataset id for the given discovered datasets.

    A CLI-provided id wins when it exists in either source list. Otherwise the
    viewer keeps its historical default: first local dataset, then first Hub
    dataset, then ``None``.
    """
    if configured_id in (local_dataset_ids + hub_dataset_ids):
        return configured_id
    if local_dataset_ids:
        return local_dataset_ids[0]
    return hub_dataset_ids[0] if hub_dataset_ids else None


def register_dataset_sources(
    server: Any,
    dataset_service: PlaidDatasetService,
    refresh_available_features: Callable[[], None],
    refresh_splits: Callable[[], None],
    discard_globals: Callable[[], None],
) -> None:
    """Register the dataset, datasets root and Hub handlers on ``server``.

    Args:
        server: Trame server, before it starts.
        dataset_service: Discovers datasets and owns the root and Hub repos.
        refresh_available_features: Resets the features for the active dataset.
        refresh_splits: Reloads the splits of the active dataset.
        discard_globals: Drops the Globals extracted from the previous dataset.
    """
    state, ctrl = server.state, server.controller
    # Any client can write to ``state``: handlers read permissions from here, and
    # ``state.allow_*`` only shows or hides controls.
    config = dataset_service._config

    @state.change("dataset_id")
    def _on_dataset(**_: object) -> None:
        pinned = dataset_service.pinned_dataset_id
        if pinned is not None and (state.dataset_id or "") != pinned:
            # Changed by a client: restoring it calls this listener again.
            state.dataset_id = pinned or None
            return
        state.paraview_status = ""
        discard_globals()
        state.explore_global_filter = ""
        state.explore_global_filter_error = ""
        refresh_available_features()
        refresh_splits()

    @state.change("source_tab")
    def _on_source_tab(**_: object) -> None:
        """Switch ``dataset_id`` to the first entry of the active source.

        The dropdown's ``items`` binding filters by ``source_tab`` on the
        client, but the currently selected ``dataset_id`` may belong to
        the other source and would then display as a stale selection. We
        proactively pick the first id from the active list (or ``None``
        when empty) so the dropdown always reflects the active tab.

        This listener also runs when the server starts: a ``dataset_id``
        that already belongs to the active source is kept.
        """
        if not config.allow_dataset_change:
            return
        active_ids = (
            list(state.hub_dataset_ids or [])
            if state.source_tab == "hub"
            else list(state.local_dataset_ids or [])
        )
        if state.dataset_id in active_ids:
            new_id = state.dataset_id
        else:
            new_id = active_ids[0] if active_ids else None
        if state.dataset_id == new_id:
            # ``@state.change('dataset_id')`` would not fire; refresh
            # splits explicitly so the split dropdown and sample list
            # stay coherent with the active tab.
            refresh_splits()
        else:
            state.dataset_id = new_id

    # --- Datasets root management ----------------------------------------

    @ctrl.set("open_in_paraview")
    def _open_in_paraview() -> None:
        """Serve the selected local dataset and open the ParaView plugin."""
        if not config.allow_root_change:
            return
        dataset_id = state.dataset_id
        if not dataset_id or dataset_id not in (state.local_dataset_ids or []):
            state.paraview_status = "Select a local dataset first."
            return
        try:
            # Re-discover rather than trusting a browser-supplied dataset id
            # as a filesystem path (or the editable datasets-root text field).
            dataset_service.check_dataset_access(dataset_id)
            dataset = next(
                entry
                for entry in dataset_service.list_datasets()
                if entry.dataset_id == dataset_id and not entry.is_streaming
            )
            from plaid.viewer.paraview_session import (
                open_dataset_in_paraview,
            )

            session = open_dataset_in_paraview(Path(dataset.path))
        except StopIteration:
            state.paraview_status = "Selected local dataset is no longer available."
        except FileNotFoundError as exc:
            logger.exception("Failed to open dataset in ParaView")
            if exc.filename == os.environ.get("PARAVIEW_EXEC", "paraview"):
                state.paraview_status = (
                    "Cannot launch ParaView. Add paraview to your PATH, or set "
                    "PARAVIEW_EXEC to its executable path before starting "
                    "plaid-viewer."
                )
            else:
                state.paraview_status = f"Cannot open ParaView: {exc}"
        except Exception as exc:
            logger.exception("Failed to open dataset in ParaView")
            state.paraview_status = f"Cannot open ParaView: {exc}"
        else:
            state.paraview_status = (
                f"Opened {dataset_id} in ParaView (data API port {session.port})."
            )

    def _reload_dataset_list(*, root_changed: bool = False) -> None:
        """Re-discover datasets under the (possibly new) datasets root.

        Args:
            root_changed: Also refresh the view when the new selection has the
                same name as the previous one.
        """
        try:
            with _silence_stderr():
                new_datasets = dataset_service.list_datasets()
        except Exception as exc:  # noqa: BLE001
            state.status = f"Failed to list datasets: {exc}"
            new_datasets = []
        hub_set = set(dataset_service.hub_repos)
        local_ids = [d.dataset_id for d in new_datasets if d.dataset_id not in hub_set]
        hub_ids = [d.dataset_id for d in new_datasets if d.dataset_id in hub_set]
        new_ids = local_ids + hub_ids
        state.local_dataset_ids = local_ids
        state.hub_dataset_ids = hub_ids
        state.dataset_ids = new_ids
        # Force ``dataset_id`` to change so ``@state.change('dataset_id')``
        # fires and cascades through splits / samples / view refresh.
        # Pick from the list that matches the active source tab.
        if config.allow_dataset_change:
            active_ids = hub_ids if state.source_tab == "hub" else local_ids
            state.dataset_id = active_ids[0] if active_ids else None
        else:
            if dataset_service.pinned_dataset_id not in new_ids:
                dataset_service.pin_dataset(
                    _select_initial_dataset_id(
                        config.initial_dataset_id, local_ids, hub_ids
                    )
                    or ""
                )
            state.dataset_id = dataset_service.pinned_dataset_id or None
        if root_changed and not state.is_dirty("dataset_id"):
            # The ``dataset_id`` listener does not run for an unchanged name.
            _on_dataset()

        if not new_ids:
            state.splits = []
            state.split = None
            state.sample_ids = []
            state.sample_id = None
            state.sample_count = 0
            state.sample_max_index = 0
            state.base_options = []
            state.active_base = None
            state.field_options = []
            state.field = None
            state.sample_globals = []
            state.status = "No dataset found under the configured root."

    @ctrl.set("apply_datasets_root")
    def _apply_datasets_root() -> None:
        """Change the datasets root from the text field."""
        if not config.allow_root_change:
            return
        raw = (state.datasets_root_text or "").strip()
        if not raw:
            try:
                dataset_service.set_datasets_root(None)
            except Exception as exc:  # noqa: BLE001
                state.status = f"Failed to clear datasets root: {exc}"
                return
            _reload_dataset_list(root_changed=True)
            state.status = "Datasets root cleared."
            return
        try:
            resolved = dataset_service.set_datasets_root(raw)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Invalid datasets root: {exc}"
            return
        state.datasets_root_text = str(resolved) if resolved else ""
        _reload_dataset_list(root_changed=True)
        state.status = f"Datasets root set to {resolved}"

    def _load_browse_view(path: str | None) -> None:
        if not config.allow_root_change:
            return
        try:
            listing = dataset_service.list_subdirs(path)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Cannot browse: {exc}"
            return
        state.browse_cwd = listing["path"]
        state.browse_parent = listing["parent"]
        state.browse_entries = listing["entries"]

    @ctrl.set("open_browse_dialog")
    def _open_browse_dialog() -> None:
        if not config.allow_root_change:
            return
        start = (state.datasets_root_text or "").strip() or None
        _load_browse_view(start)
        state.browse_dialog = True

    @ctrl.set("browse_cd")
    def _browse_cd(path: str) -> None:
        _load_browse_view(path)

    @ctrl.set("browse_up")
    def _browse_up() -> None:
        if state.browse_parent:
            _load_browse_view(state.browse_parent)

    @ctrl.set("browse_select")
    def _browse_select() -> None:
        """Use ``browse_cwd`` as the new datasets root."""
        state.datasets_root_text = state.browse_cwd
        state.browse_dialog = False
        _apply_datasets_root()

    @ctrl.set("add_hub_repo")
    def _add_hub_repo() -> None:
        """Register the repo id from the text field for streaming.

        Calls :meth:`PlaidDatasetService.add_hub_dataset`, then rebuilds
        the dataset list so the new entry is immediately selectable from
        the dropdown.
        """
        if not config.allow_root_change:
            return
        raw = (state.hub_repo_input or "").strip()
        if not raw:
            state.status = "Enter a Hugging Face repo id (e.g. namespace/name)."
            return
        try:
            normalised = dataset_service.add_hub_dataset(raw)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Invalid repo id: {exc}"
            return
        state.hub_repos = list(dataset_service.hub_repos)
        state.hub_repo_input = ""
        _reload_dataset_list()
        # Select the newly added hub dataset to give immediate feedback when
        # dataset selection is user-controlled. Pinned deployments keep their
        # configured dataset.
        if config.allow_dataset_change and normalised in (state.dataset_ids or []):
            state.dataset_id = normalised
        state.status = f"Streaming from {normalised}"

    @ctrl.set("remove_hub_repo")
    def _remove_hub_repo(repo_id: str) -> None:
        """Unregister a previously added hub repo."""
        if not config.allow_root_change:
            return
        dataset_service.remove_hub_dataset(repo_id)
        state.hub_repos = list(dataset_service.hub_repos)
        _reload_dataset_list()
        state.status = f"Removed hub dataset {repo_id}"
