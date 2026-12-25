"""Feature filter of the viewer: base, Globals and field selection."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from plaid.viewer.services import PlaidDatasetService
from plaid.viewer.trame_app.vtk_pipeline import _silence_stderr

logger = logging.getLogger(__name__)


def register_features(
    server: Any,
    dataset_service: PlaidDatasetService,
    force_artifact_refresh: dict[str, bool],
    refresh_samples: Callable[..., None],
) -> Callable[[], None]:
    """Register the feature selection handlers on ``server``.

    The split handler is here because a new split resets the selection.

    Args:
        server: Trame server, before it starts.
        dataset_service: Lists the features and stores the active filter.
        force_artifact_refresh: Flag shared with the sample loader: its
            ``pending`` flag makes the next load rebuild the artifact.
        refresh_samples: Reloads the samples of the active split, and keeps the
            current one with ``keep_sample=True``.

    Returns:
        The function that resets the features for the active dataset.
    """
    state, ctrl = server.state, server.controller
    # Cached set of ``Globals/...`` paths for the current dataset,
    # populated by ``_refresh_available_features`` and updated by
    # ``_apply_user_filter``.
    available_globals_paths: dict[str, list[str]] = {"paths": []}
    # Full list of user-visible field paths for the active dataset, kept
    # in a closure so ``_apply_user_filter`` can restrict the visible
    # subset to those declared under the currently-active base. The
    # checkbox panel binds to ``state.available_features`` (the *visible*
    # list); ``all_available_features`` is the un-filtered superset
    # populated with it.
    all_available_features: dict[str, list[str]] = {"paths": []}

    def _refresh_available_features() -> None:
        """Populate ``available_features`` and ``selected_features`` from PLAID.

        Called whenever the active ``dataset_id`` changes so the feature
        checkbox panel in the drawer reflects what the current dataset
        actually exposes. Errors during metadata loading (missing
        ``variable_schema.yaml`` on non-PLAID directories, network
        failures for Hub datasets, ...) are caught and logged: the panel
        is simply emptied in that case.
        """
        if not state.dataset_id:
            state.available_features = []
            state.selected_features = []
            state.has_features = False
            return
        try:
            with _silence_stderr():
                available = dataset_service.list_available_features(state.dataset_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to list features: %s", exc)
            state.available_features = []
            state.selected_features = []
            state.has_features = False
            return
        # Store the full superset in the closure-local cache so
        # ``_apply_user_filter`` can compute the per-base intersection
        # without re-querying the service. ``state.available_features``
        # itself is left empty until the user picks a base or enables
        # the Globals toggle: the checkbox panel then shows only the
        # field paths that actually belong to the active base (or the
        # globals when toggled on).
        all_available_features["paths"] = list(available)
        # Pre-populate the Base toggle options and the cached list of
        # ``Globals/...`` feature paths from PLAID metadata so the
        # Base / Globals controls in the drawer are usable *before*
        # any sample has been loaded. The user picks a base (or flips
        # the Globals switch); the new ``_apply_user_filter`` handler
        # then translates that choice into a concrete
        # :meth:`PlaidDatasetService.set_features` call which drives
        # the actual sample load.
        try:
            with _silence_stderr():
                state.base_options = dataset_service.list_available_bases(
                    state.dataset_id
                )
                available_globals_paths["paths"] = dataset_service.list_globals_paths(
                    state.dataset_id
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to list bases / globals: %s", exc)
            state.base_options = []
            available_globals_paths["paths"] = []
        # Reset both controls to "off" so a freshly selected dataset
        # never triggers an implicit load. The empty filter pushed
        # below makes ``_refresh_sample_view_impl`` short-circuit and
        # display the placeholder hint until the user opts in.
        # ``_on_user_filter`` is muted: it would push another empty
        # filter and reload the samples a second time.
        with state.suppress_change_listeners("active_base", "show_globals"):
            state.active_base = None
            state.show_globals = False
        state.available_features = []
        # Default policy on dataset (re)selection: start with an EMPTY
        # filter, not "no filter". An empty filter means
        # ``_refresh_sample_view_impl`` short-circuits with the
        # placeholder "Pick a Base or enable Globals to load the
        # sample" hint. This avoids loading the whole dataset (all
        # bases, all fields) the very first time the user opens it -
        # which used to be especially expensive on the zarr backend.
        try:
            with _silence_stderr():
                dataset_service.set_features(state.dataset_id, [])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to initialise empty feature filter: %s", exc)
        state.selected_features = []
        # The side-drawer "Features" panel uses ``v_if=("!is_streaming
        # && has_features",)`` instead of reading
        # ``available_features.length`` directly: across recent trame
        # client/server upgrades (notably trame-server 3.10 -> 3.11
        # combined with the trame-client 3.12 Vue 3 bundle), array-based
        # ``v_if`` expressions stopped reactively re-evaluating when the
        # underlying list state was reassigned, so the panel never
        # appeared. Driving the panel from a primitive boolean state
        # variable is robust to that change because boolean state keys
        # are tracked uniformly by every trame client release.
        state.has_features = bool(available)

    @ctrl.set("apply_features")
    def _apply_features(*, keep_sample: bool = True) -> None:
        """Push ``selected_features`` to the service and reload the sample.

        The selection is forwarded verbatim to
        :meth:`PlaidDatasetService.set_features`. In particular an
        empty list is kept empty (not converted to ``None``): the user
        then sees a sample that only contains the auto-injected non-field
        paths (globals, mesh coordinates, ...), which removes every
        coloured array from the 3D view. To restore the full dataset
        the user can click the "Load all" shortcut or re-check every
        feature manually.

        Args:
            keep_sample: Stay on the current sample instead of the first one.
        """
        if not state.dataset_id:
            return
        # The "Pre-select browsable field features" panel only carries
        # the user's *field* picks. To produce a coherent feature list
        # for :meth:`set_features` we re-augment it with:
        #  * the geometrical support of the active base (mesh
        #    coordinates, connectivities, ``_times`` bookkeeping...)
        #    so the 3D scene actually renders something;
        #  * every ``Globals/...`` path when the Globals switch is on
        #    so the descriptor list at the bottom of the drawer stays
        #    populated alongside the field selection.
        # Without this, ticking a field while Globals was on would
        # quietly drop the globals from the loaded sample (the panel
        # would disappear) and ticking a field with no base picked
        # would load fields without their mesh support.
        selected = list(state.selected_features or [])
        features: list[str] = list(selected)
        if state.active_base:
            try:
                with _silence_stderr():
                    base_paths = dataset_service.list_base_paths(
                        state.dataset_id, state.active_base
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to expand base %s: %s", state.active_base, exc)
                base_paths = []
            all_field_paths = set(all_available_features.get("paths", []))
            forbidden = all_field_paths | {f"{p}_times" for p in all_field_paths}
            # Re-include selected fields' ``_times`` companions when
            # they exist in the dataset (PLAID flat-dict layout pairs
            # ``F`` with ``F_times`` for time-dependent fields).
            kept_times = {
                f"{p}_times" for p in selected if f"{p}_times" not in selected
            }
            features.extend(
                p for p in base_paths if p not in forbidden or p in kept_times
            )
        if state.show_globals:
            features.extend(available_globals_paths.get("paths", []))
        # De-duplicate while preserving order.
        seen: set[str] = set()
        features = [p for p in features if not (p in seen or seen.add(p))]
        try:
            with _silence_stderr():
                # Pass the list unconditionally: ``None`` means "no
                # filter at all" and is reserved for the initial state /
                # explicit reset via :meth:`PlaidDatasetService.set_features`.
                dataset_service.set_features(state.dataset_id, features)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Failed to set features: {exc}"
            return
        # Changing the feature filter invalidates the in-memory store
        # cache (for streaming datasets, the iterator is rebuilt) and
        # any cached paraview artifact for this dataset. The simplest
        # way to propagate the change to the view is to run the full
        # split/sample refresh cascade. For streams this deliberately
        # clears the old mesh and cursor: the next click fetches the
        # first record with the newly selected fields.
        state.status = (
            f"Applied feature filter ({len(features)} selected)."
            if features
            else "Feature filter cleared (no field loaded)."
        )
        # Force the next ``ensure_artifact`` call to rebuild the CGNS
        # file; otherwise the cache would still return the pre-filter
        # artifact and the renderer's field list would not change.
        force_artifact_refresh["pending"] = True
        refresh_samples(keep_sample=keep_sample)

    @ctrl.set("clear_features")
    def _clear_features() -> None:
        """Clear the feature selection.

        After calling this, the sample contains only the auto-injected
        non-field paths (globals, coordinates, connectivities) so the
        3D view shows the mesh with no coloured field. Use the
        top-level "Load all" shortcut to restore every feature.
        """
        state.selected_features = []
        _apply_features()

    @ctrl.set("select_all_features")
    def _select_all_features() -> None:
        """Select every available feature and apply the filter.

        Used by the top-level "Load all" shortcut button so the user
        can restore the full-dataset view in a single click without
        having to open the checkbox panel. Internally this is
        equivalent to clearing the filter (an empty / full selection
        both load every feature once non-field paths are re-injected
        by :meth:`PlaidDatasetService.set_features`), but reflecting
        the selection in the checkboxes gives clearer visual feedback.
        """
        state.selected_features = list(state.available_features or [])
        _apply_features()

    @state.change("split")
    def _on_split(**_: object) -> None:
        # Clear the active feature selection on every split switch so
        # the user starts from a predictable, lightweight state: only
        # the geometric supports (mesh coordinates, connectivities,
        # globals, ...) associated with the split's available features
        # are loaded, and no field is coloured in the 3D view. This
        # avoids "Missing features in dataset, check split" errors when
        # the previously-selected fields do not exist in the new split,
        # and lets the user opt-in to specific fields through the
        # checkbox panel. ``_apply_features`` triggers ``_refresh_samples``
        # under the hood, so we do not need to call it again here.
        #
        # Streaming (Hugging Face Hub) datasets are handled differently:
        # they typically expose a single default split, so the multi-
        # split "Missing features" issue does not apply. Pushing an
        # empty feature filter through ``set_features`` would invalidate
        # the store cache and force :meth:`_open` to re-instantiate the
        # streaming iterator with an ``update_features_for_CGNS_compatibility``
        # expansion derived from the dataset-wide metadata union, which
        # may not match the hub split's actual schema and ends up
        # loading the wrong feature catalogue. We therefore skip the
        # auto-clear for streaming datasets and let the user apply
        # filters explicitly through the checkbox panel.
        if not state.dataset_id:
            refresh_samples()
            return
        try:
            streaming = dataset_service.is_streaming(state.dataset_id)
        except Exception:  # noqa: BLE001
            streaming = False
        if streaming:
            refresh_samples()
            return
        # Mirror the dataset-switch reset: untoggle the active base and
        # the Globals switch so the new split starts blank with the
        # "Pick a Base or enable Globals to load the sample" hint.
        # Without this, ``state.active_base`` would still point at the
        # previous split's pick (which may not even exist in the new
        # split) and silently re-trigger ``_apply_user_filter`` with a
        # stale base name. That listener is muted because
        # ``_apply_features`` below already reloads the samples.
        with state.suppress_change_listeners("active_base", "show_globals"):
            state.active_base = None
            state.show_globals = False
        state.available_features = []
        state.selected_features = []
        _apply_features(keep_sample=False)

    def _apply_user_filter() -> None:
        """Translate (active_base, show_globals) into a feature filter.

        Central handler that drives sample loading after a dataset is
        selected. We build a feature list from the current ``active_base``
        and ``show_globals`` flags, push it to
        :meth:`PlaidDatasetService.set_features`, and trigger the usual
        ``_refresh_samples`` cascade. An empty resulting filter leaves
        the scene blank with the placeholder hint. Picking a base loads
        the *mesh only* of that base (no fields).
        """
        if not state.dataset_id:
            return
        # The samples shown since the last call may have added paths.
        try:
            with _silence_stderr():
                all_available_features["paths"] = (
                    dataset_service.list_available_features(state.dataset_id)
                )
                available_globals_paths["paths"] = dataset_service.list_globals_paths(
                    state.dataset_id
                )
        except Exception as exc:  # noqa: BLE001 - keep the previous lists
            logger.warning("Failed to list features: %s", exc)
        # Expand the user's high-level pick (a base name and/or the
        # ``Globals`` switch) into the concrete PLAID feature paths
        # that :meth:`set_features` validates against the dataset
        # metadata. ``active_base`` is just a CGNS base name (e.g.
        # ``Base_2_2``), so we look up every constant / variable
        # feature path declared under that base before pushing it
        # downstream.
        # Picking a Base loads only the geometrical support of that
        # base (mesh coordinates, connectivities, GridLocation, ...
        # plus the eventual ``_times`` bookkeeping paths) - **no
        # field**. The user opts into individual fields afterwards
        # through the "Pre-select browsable field features" panel.
        # We therefore subtract every user-visible field path
        # (``available_features``) from the raw base expansion so the
        # initial Base toggle never streams scalar / vector data.
        features: list[str] = []
        # Restrict the user-visible "Pre-select browsable field
        # features" panel to the field paths that actually belong to
        # the currently-active base (plus the global field paths when
        # the Globals toggle is on). This keeps the checkbox panel
        # scoped to features the user can meaningfully load given
        # their current base selection, and the ``x / y`` counter
        # stays consistent with the listed checkboxes.
        all_field_paths = list(all_available_features.get("paths", []))
        all_field_set = set(all_field_paths)
        # When dropping a user-visible field path ``F`` from the base
        # expansion we must also drop its time-series companion
        # ``F_times`` if any: PLAID's ``_split_dict_feat`` would
        # otherwise classify ``F_times`` as a regular value (because
        # its trimmed counterpart ``F`` is no longer in the selected
        # set), which makes ``flat_dict_to_sample_dict`` trip on
        # ``Unexpected keys in row_val``.
        forbidden = all_field_set | {f"{p}_times" for p in all_field_set}
        globals_path_list = list(available_globals_paths.get("paths", []))
        globals_set = set(globals_path_list)
        # Field paths declared under the active base, computed by a
        # straight ``startswith`` test on the user-visible field list.
        # We deliberately do *not* go through ``list_base_paths`` here:
        # it returns the full base expansion (mesh coordinates,
        # connectivities, ...) which would not intersect with the
        # field-only ``all_field_paths`` if the dataset uses CGNS path
        # conventions that differ from the metadata catalogue (e.g.
        # casing, trailing components, ...). Filtering by prefix keeps
        # the visible list reliable across all dataset layouts.
        visible_fields: list[str] = []
        if state.active_base:
            base_prefix = f"{state.active_base}/"
            visible_fields.extend(
                p
                for p in all_field_paths
                if p.startswith(base_prefix) and p not in globals_set
            )
            try:
                with _silence_stderr():
                    base_paths = dataset_service.list_base_paths(
                        state.dataset_id, state.active_base
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to expand base %s: %s", state.active_base, exc)
                base_paths = []
            features.extend(p for p in base_paths if p not in forbidden)
        if state.show_globals:
            features.extend(globals_path_list)
            visible_fields.extend(p for p in globals_path_list if p in all_field_set)
        # Push the restricted list to the UI. ``available_features``
        # is sorted to keep checkbox order deterministic across
        # toggle flips on the same dataset. ``has_features`` stays
        # driven by the full superset (``all_field_paths``) so the
        # panel itself is always visible when the dataset declares any
        # field path: it is just the *content* of the panel that gets
        # filtered down to the active base / globals scope.
        state.available_features = sorted(visible_fields)
        state.has_features = bool(all_field_paths)
        # Preserve the user's previous field selection across toggle
        # flips: when they tick fields, then flip Globals on or off,
        # the field checkboxes must stay ticked. We keep every
        # previously-selected path that is still in the (possibly
        # narrowed) ``visible_fields`` set, and we re-inject those
        # selections plus their ``_times`` companions into the feature
        # list pushed to the service.
        previous_selection = list(state.selected_features or [])
        visible_set = set(state.available_features or [])
        kept_selection = [p for p in previous_selection if p in visible_set]
        state.selected_features = kept_selection
        # Re-inject the user-selected fields (and their ``_times``
        # companions if any) so the load actually carries the field
        # data, not just the base support / globals computed above.
        for path in kept_selection:
            features.append(path)
            times_companion = f"{path}_times"
            if times_companion in (
                set(all_field_paths) | {f"{q}_times" for q in all_field_paths}
            ):
                features.append(times_companion)
        # De-duplicate while preserving order.
        seen: set[str] = set()
        features = [p for p in features if not (p in seen or seen.add(p))]
        try:
            with _silence_stderr():
                dataset_service.set_features(state.dataset_id, features)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Failed to set features: {exc}"
            return
        force_artifact_refresh["pending"] = True
        refresh_samples(keep_sample=True)

    @state.change("active_base", "show_globals")
    def _on_user_filter(**_: object) -> None:
        _apply_user_filter()

    return _refresh_available_features
