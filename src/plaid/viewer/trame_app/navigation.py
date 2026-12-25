"""Navigation of the viewer: splits, samples and the streaming cursor."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from plaid.viewer.services import PlaidDatasetService
from plaid.viewer.services.plaid_dataset_service import STREAM_CURSOR_ID
from plaid.viewer.trame_app.vtk_pipeline import _silence_stderr, _update_view


def register_navigation(
    server: Any,
    dataset_service: PlaidDatasetService,
    empty_vtk_scene: Callable[[], None],
    clear_scene: Callable[..., None],
    refresh_sample_view: Callable[[], None],
) -> tuple[Callable[[], None], Callable[..., None]]:
    """Register the split and sample handlers on ``server``.

    Args:
        server: Trame server, before it starts.
        dataset_service: Lists splits and samples, and advances the streams.
        empty_vtk_scene: Detaches the current mesh.
        clear_scene: Empties the view and every sample-related panel.
        refresh_sample_view: Reloads the selected sample.

    Returns:
        The functions that refresh the splits and the samples. The second one
        returns to the first sample, except with ``keep_sample=True``.
    """
    state, ctrl = server.state, server.controller

    def _refresh_splits() -> None:
        if not state.dataset_id:
            state.splits = []
            state.split = None
            # Propagate "no dataset" to sample list + 3D scene so the
            # view does not linger on the last local sample when the
            # user switches to the Hub tab without any registered repo.
            _refresh_samples()
            return

        try:
            with _silence_stderr():
                detail = dataset_service.get_dataset(state.dataset_id)
            splits = list(detail.splits.keys())
        except Exception as exc:  # noqa: BLE001
            state.status = f"Failed to load dataset: {exc}"
            splits = []
        state.splits = splits
        # Prefer the conventional ``train`` split when the dataset
        # exposes one (case-insensitive match): users overwhelmingly
        # want to start with the training split rather than whichever
        # one happens to come first in the metadata. Fall back to the
        # first split otherwise.
        new_split = None
        if splits:
            train_match = next((s for s in splits if str(s).lower() == "train"), None)
            new_split = train_match if train_match is not None else splits[0]
        # When the new dataset exposes the same first split name as the
        # previous one (e.g. both default to ``train``), ``state.split``
        # does not change and the ``@state.change("split")`` listener is
        # skipped: the sample list would keep pointing at the old dataset.
        # Force a refresh in that case.
        same_split = state.split == new_split
        state.split = new_split
        if same_split:
            _refresh_samples()

    def _refresh_samples(*, keep_sample: bool = False) -> None:
        if not state.dataset_id:
            # No dataset selected: clear everything, including the 3D
            # scene. This matters when the user switches to the Hub tab
            # without any registered repo - otherwise the view would
            # keep showing the last local sample.
            state.is_streaming = False
            clear_scene(status="Select a dataset to start.")
            return

        split_key = state.split
        if split_key == "__default__":
            split_key = None
        # Streaming datasets (HF Hub) are not random-access. The service
        # returns a single synthetic ``SampleRef`` with the
        # ``STREAM_CURSOR_ID`` sentinel per split, and we advance the
        # cursor forward through ``advance_stream_cursor`` as the user
        # moves the slider to the right. The slider exposes indices
        # ``[0 .. cursor_position + 1]`` so the user can still revisit
        # already-fetched samples via the converter cache but never
        # rewind the underlying iterator (which is by construction
        # forward-only).
        try:
            streaming = dataset_service.is_streaming(state.dataset_id)
        except Exception:  # noqa: BLE001
            streaming = False
        state.is_streaming = streaming
        if streaming:
            # Reset the cursor so each (dataset, split) selection starts
            # at the first available sample regardless of previous state.
            try:
                dataset_service.reset_stream_cursor(state.dataset_id, split_key)
            except Exception as exc:  # noqa: BLE001
                state.status = f"Failed to reset stream cursor: {exc}"
                return
            state.stream_position = -1
            state.stream_exhausted = False
            state.sample_ids = []
            state.sample_count = 0
            state.sample_max_index = 0
            state.sample_index = 0
            # No sample has been fetched yet: the status bar invites the
            # user to click "Next" to consume the first element of the
            # stream. ``sample_id`` stays ``None`` so ``_refresh_sample_view``
            # short-circuits until the cursor has actually advanced.
            state.sample_id = None
            # Clear the VTK scene so the 3D view is empty while waiting
            # for the first ``Next`` click. Without this, switching back
            # to the Hub tab would still show the mesh of the previously
            # loaded local dataset (or the previous streaming sample),
            # which is confusing since no hub sample has been fetched yet.
            empty_vtk_scene()
            # Keep the metadata-derived bases and the user's selection.
            # Selecting a base refreshes this stream, so clearing either
            # here would prevent the user from loading its mesh with Next.
            state.field_options = []
            state.field = None
            state.sample_globals = []
            state.time_values = []
            state.time_count = 0
            state.time_index = 0
            state.current_time = None
            _update_view(server, ctrl)
            state.status = "Streaming: click Next to fetch the first sample."
            return

        try:
            with _silence_stderr():
                refs = dataset_service.list_samples(state.dataset_id)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Failed to list samples: {exc}"
            refs = []
        ids = [r.sample_id for r in refs if r.split == split_key]
        state.sample_ids = ids
        state.sample_count = len(ids)
        state.sample_max_index = max(0, len(ids) - 1)
        index = (
            ids.index(state.sample_id) if keep_sample and state.sample_id in ids else 0
        )
        state.sample_index = index
        new_sample_id = ids[index] if ids else None
        # Switching dataset/split may leave ``state.sample_id`` unchanged
        # (e.g. both new and old first sample are "0"); in that case the
        # ``@state.change("sample_id")`` hook would not fire and the 3D
        # view would keep the previous sample. Force a refresh whenever
        # the sample id is the same but the dataset/split context changed.
        same_id = state.sample_id == new_sample_id
        state.sample_id = new_sample_id
        if same_id and new_sample_id is not None:
            refresh_sample_view()

    def _show_stream_sample() -> None:
        """Display the sample under the stream cursor, once."""
        # The ``sample_id`` listener refreshes the view after the first fetch
        # only: later samples have the same id.
        same_id = state.sample_id == STREAM_CURSOR_ID
        state.sample_id = STREAM_CURSOR_ID
        if same_id:
            refresh_sample_view()

    @state.change("sample_index")
    def _on_sample_index(**_: object) -> None:
        try:
            idx = int(state.sample_index)
        except (TypeError, ValueError):
            idx = 0
        # Streaming datasets: drive the forward-only cursor. The slider's
        # maximum (``sample_count - 1``) always matches the most recent
        # position the user has reached, so a right-arrow press grows the
        # cursor by exactly one step; when the stream is exhausted the
        # index is clamped back to the last valid position.
        if state.is_streaming:
            if state.dataset_id is None:
                return
            split = state.split if state.split != "__default__" else None
            position = int(state.stream_position)
            if idx <= max(0, position):
                # Already-visited step: a streaming iterator cannot be
                # rewound, so the view keeps the most recently fetched
                # sample. We simply update the slider label. Index 0 before
                # any fetch is the reset of ``_refresh_samples``, not a
                # request: only "Next" fetches the first sample.
                state.sample_index = max(0, position)
                return
            # Advance the cursor step-by-step until it matches ``idx``
            # (the slider can only advance by one in normal use, but we
            # stay robust to multi-step jumps).
            while int(state.stream_position) < idx:
                try:
                    dataset_service.advance_stream_cursor(state.dataset_id, split)
                except StopIteration:
                    state.stream_exhausted = True
                    # Clamp back to the last fetched position.
                    state.sample_index = max(0, int(state.stream_position))
                    state.status = "Stream exhausted."
                    return
                state.stream_position = int(state.stream_position) + 1
            # Grow the slider's reachable range by one so the user can
            # fetch the next sample on the next right-arrow press.
            state.sample_count = int(state.stream_position) + 2
            state.sample_max_index = int(state.stream_position) + 1
            _show_stream_sample()
            return
        ids = list(state.sample_ids or [])
        if not ids:
            state.sample_index = 0
            state.sample_id = None
            return
        idx = max(0, min(idx, len(ids) - 1))
        if state.sample_index != idx:
            state.sample_index = idx
        state.sample_id = ids[idx]

    @state.change("sample_id")
    def _on_sample(**_: object) -> None:
        refresh_sample_view()

    @ctrl.set("stream_next")
    def _stream_next() -> None:
        """Advance the streaming cursor and load the next sample.

        Handler behind the "Next" button shown (instead of the sample
        slider) when the active dataset is a Hugging Face Hub stream.
        The cursor is advanced one step on the service-side
        ``_StreamCursor``; ``sample_id`` is then set to the new 0-based
        step number so the existing ``@state.change("sample_id")``
        plumbing fires and pushes the fresh sample through the VTK
        pipeline.
        """
        if not state.is_streaming or state.dataset_id is None:
            return
        if state.stream_exhausted:
            return
        split = state.split if state.split != "__default__" else None
        try:
            dataset_service.advance_stream_cursor(state.dataset_id, split)
        except StopIteration:
            state.stream_exhausted = True
            state.status = "Stream exhausted."
            return
        # Advance the UI counters. ``sample_id`` stays at the
        # ``STREAM_CURSOR_ID`` sentinel ("cursor") because
        # :meth:`PlaidDatasetService.load_sample` needs that sentinel to
        # route through ``converter.sample_to_plaid`` (IterableDatasets
        # have no ``to_plaid(dataset, index)`` random-access path).
        # Instead of mutating ``sample_id`` we refresh the view
        # directly; the service-side cursor has already moved one step
        # forward so ``load_sample`` will pick up the new record.
        new_position = int(state.stream_position) + 1
        state.stream_position = new_position
        state.sample_count = new_position + 1
        state.sample_max_index = new_position
        state.sample_index = new_position
        # The status bar text is set inside ``_refresh_sample_view_impl`` as
        # a 0-based step label for streaming mode.
        _show_stream_sample()

    return _refresh_splits, _refresh_samples
