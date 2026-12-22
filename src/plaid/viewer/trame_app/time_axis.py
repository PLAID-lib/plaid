"""Time axis of the viewer: time slider and playback."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from plaid.viewer.models import SampleRef
from plaid.viewer.services import PlaidDatasetService
from plaid.viewer.trame_app.vtk_pipeline import _advance_reader_time, _silence_stderr

logger = logging.getLogger(__name__)


def register_time_axis(
    server: Any,
    dataset_service: PlaidDatasetService,
    pipeline: Any,
    globals_snapshot: dict[str, Any],
    apply_pipeline: Callable[[], None],
) -> None:
    """Register the time slider and playback handlers on ``server``.

    Args:
        server: Trame server, before it starts.
        dataset_service: Describes the Globals missing from the snapshot.
        pipeline: VTK pipeline whose reader follows the time axis.
        globals_snapshot: Globals of the active sample per time value. The
            sample loader updates this same dictionary in place.
        apply_pipeline: Redraws the view.
    """
    from trame.app import asynchronous  # noqa: PLC0415

    state, ctrl = server.state, server.controller
    # Background task handle for the time-series playback loop (see
    # ``_on_playing`` below). Kept here so successive toggles cancel the
    # previous task instead of spawning duplicates.
    play_task: dict[str, object] = {"task": None}

    def _apply_time_step_impl() -> None:
        """Synchronous work behind a time-axis update.

        Pushes the selected time step into the VTK pipeline and refreshes
        the globals panel for the new time. Both are safe to call at
        playback rates now that ``_on_time_index`` short-circuits during
        playback, so the loop only performs one VTK update and one
        globals read per frame.
        """
        if pipeline.reader is not None and state.current_time is not None:
            _advance_reader_time(pipeline.reader, float(state.current_time))
            apply_pipeline()
        if state.dataset_id and state.sample_id is not None:
            split = state.split if state.split != "__default__" else None
            ref = SampleRef(
                dataset_id=state.dataset_id,
                split=split,
                sample_id=str(state.sample_id),
            )
            ref_key = ref.encode()
            # Fast path: index into the pre-built snapshot. ``ref_key``
            # guards against stale snapshots (e.g. the user changed
            # sample mid-playback so the loop still has the previous
            # ``ref`` in scope but the snapshot has not been rebuilt
            # yet) and against streaming datasets, which never populate
            # the snapshot. When the guard fails, we fall back to the
            # original per-frame service call.
            current_time = state.current_time
            if (
                globals_snapshot["ref"] == ref_key
                and current_time is not None
                and float(current_time) in globals_snapshot["by_time"]
            ):
                state.sample_globals = globals_snapshot["by_time"][float(current_time)]
            elif globals_snapshot["ref"] == ref_key and current_time is None:
                state.sample_globals = globals_snapshot["static"]
            else:
                try:
                    with _silence_stderr():
                        state.sample_globals = dataset_service.describe_globals(
                            ref, time=current_time
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to describe globals: %s", exc)

    @state.change("time_index")
    def _on_time_index(**_: object) -> None:
        times = list(state.time_values or [])
        if not times:
            state.current_time = None
            return
        try:
            idx = int(state.time_index)
        except (TypeError, ValueError):
            idx = 0
        idx = max(0, min(idx, len(times) - 1))
        state.current_time = times[idx]
        # During playback the loop (``_play_loop``) already advances the
        # time step itself; without this short-circuit the listener
        # would run a second ``_apply_time_step_impl`` per frame (double
        # VTK update + double PLAID read), which saturates the trame
        # WebSocket and stalls playback.
        if state.playing:
            return
        state.loading = True
        try:
            _apply_time_step_impl()
        finally:
            state.loading = False

    async def _play_loop() -> None:
        """Advance ``time_index`` at ``play_fps`` while ``playing`` is True.

        The loop directly updates ``time_index``, ``current_time`` and
        runs the VTK time-step update synchronously (the VTK calls are
        fast enough for typical CFD meshes). Relying on the
        ``@state.change("time_index")`` listener was unreliable because
        trame dispatches it asynchronously, so the playback could end
        before the last frame was actually rendered.

        When the end of the time axis is reached, the loop either wraps
        around (``play_loop=True``) or stops playback
        (``play_loop=False``). The loop exits cleanly on
        :class:`asyncio.CancelledError` so the Stop button can cancel the
        task immediately.
        """
        try:
            while state.playing:
                count = int(state.time_count or 0)
                if count <= 1:
                    with state:
                        state.playing = False
                    break
                nxt = int(state.time_index or 0) + 1
                if nxt >= count:
                    if state.play_loop:
                        nxt = 0
                    else:
                        with state:
                            state.playing = False
                        break
                times = list(state.time_values or [])
                # Trame state mutations inside an asyncio task must be
                # wrapped in ``with state:`` for the ``@state.change``
                # handlers to actually fire and for the client to receive
                # the broadcast. Without this block, the slider / time
                # label on the client do not update during playback.
                with state:
                    state.time_index = nxt
                    state.current_time = times[nxt] if nxt < len(times) else None
                _apply_time_step_impl()
                fps = max(1, int(state.play_fps or 1))
                await asyncio.sleep(1.0 / fps)
        except asyncio.CancelledError:
            # Expected when playback is stopped or restarted: allow task to exit silently.
            return

    @state.change("playing")
    def _on_playing(**_: object) -> None:
        existing = play_task.get("task")
        if existing is not None and not existing.done():  # type: ignore[union-attr]
            existing.cancel()  # type: ignore[union-attr]
            play_task["task"] = None
        if state.playing and int(state.time_count or 0) > 1:
            play_task["task"] = asynchronous.create_task(_play_loop())

    @ctrl.set("toggle_play")
    def _toggle_play() -> None:
        state.playing = not bool(state.playing)

    @ctrl.set("stop_playback")
    def _stop_playback() -> None:
        """Stop playback and reset the time axis back to the first step.

        Using a controller callback is more robust than the inline
        ``click="playing = false; time_index = 0"`` expression: if the
        slider is already at index 0 the client-side assignment is a
        no-op and no ``@state.change("time_index")`` listener runs, so
        the VTK view would keep showing the last-played frame. Here we
        always force a refresh by calling ``_apply_time_step_impl``.
        """
        state.playing = False
        times = list(state.time_values or [])
        state.time_index = 0
        state.current_time = times[0] if times else None
        state.loading = True
        try:
            _apply_time_step_impl()
        finally:
            state.loading = False
