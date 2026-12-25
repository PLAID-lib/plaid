"""Vuetify page of the viewer: side drawer, 3D view and Globals panel."""

from __future__ import annotations

from typing import Any


def build_layout(  # pragma: no cover - trame/VTK UI startup is not CI-headless safe
    server: Any, pipeline: Any
) -> Any:
    """Build the page of ``server``.

    Every ``ctrl.*`` handler used here is resolved by name, and the view
    handlers ``ctrl.view_update`` and ``ctrl.view_reset_camera`` are set here.

    Args:
        server: Trame server that owns the page.
        pipeline: VTK pipeline whose render window is displayed.

    Returns:
        The Plotly widget of the Globals panel.
    """
    from trame.ui.vuetify3 import SinglePageWithDrawerLayout
    from trame.widgets import html
    from trame.widgets import plotly as plotly_widgets
    from trame.widgets import vtk as vtk_widgets
    from trame.widgets import vuetify3 as v3

    ctrl = server.controller

    with SinglePageWithDrawerLayout(server) as layout:
        layout.title.set_text("Dataset Viewer")

        with layout.drawer as drawer:
            # Wider drawer to accommodate long CGNS feature paths such as
            # ``Base_2_2/Zone/FlowSolution/Pressure`` without wrapping.
            drawer.width = 460
            with v3.VContainer(classes="pa-2"):
                # Source-selection tabs: pick between a local datasets
                # root (``init_from_disk``) and Hugging Face Hub streaming
                # (``init_streaming_from_hub``). The tabs only drive which
                # form is rendered; registered datasets from either
                # source always land in ``dataset_ids`` together. The root
                # controls can be hidden without hiding dataset selection, but
                # a locked dataset hides both.

                with html.Div(
                    classes="rounded-lg border pa-2 mb-3",
                    v_if=("allow_dataset_change",),
                ):
                    with html.Div(
                        classes="d-flex justify-center",
                        style=(
                            "margin: -8px -8px 8px; "
                            "border-radius: 8px 8px 0 0; "
                            "background: rgba(var(--v-theme-on-surface), 0.12);"
                        ),
                    ):
                        html.Div(
                            "Select Datasets root and Dataset to load",
                            classes="text-subtitle-2 mb-1",
                        )
                    with html.Div(v_if=("allow_root_change",), classes="mb-2"):
                        with v3.VTabs(
                            v_model=("source_tab",),
                            density="compact",
                            grow=True,
                            classes="mb-2",
                        ):
                            v3.VTab("Local", value="local")
                            v3.VTab("Hub", value="hub")
                        # Local datasets root form.
                        with html.Div(v_if=("source_tab === 'local'",)):
                            with html.Div(classes="d-flex align-center"):
                                v3.VTextField(
                                    label="Datasets root",
                                    v_model=("datasets_root_text",),
                                    density="compact",
                                    hide_details=True,
                                    placeholder="/absolute/path/to/datasets",
                                    classes="mr-2",
                                    clearable=True,
                                    __events=[("keyup_enter", "keyup.enter")],
                                    keyup_enter=ctrl.apply_datasets_root,
                                )
                                v3.VBtn(
                                    icon="mdi-folder-open",
                                    click=ctrl.open_browse_dialog,
                                    density="compact",
                                    variant="tonal",
                                    classes="mr-1",
                                )
                                v3.VBtn(
                                    icon="mdi-check",
                                    click=ctrl.apply_datasets_root,
                                    density="compact",
                                    variant="tonal",
                                    color="primary",
                                )
                        # Hugging Face Hub streaming form.
                        with html.Div(v_if=("source_tab === 'hub'",)):
                            with html.Div(classes="d-flex align-center"):
                                v3.VTextField(
                                    label="Hugging Face Hub dataset",
                                    v_model=("hub_repo_input",),
                                    density="compact",
                                    hide_details=True,
                                    placeholder="namespace/name",
                                    prepend_inner_icon="mdi-cloud-download",
                                    classes="mr-2",
                                    clearable=True,
                                    __events=[("keyup_enter", "keyup.enter")],
                                    keyup_enter=ctrl.add_hub_repo,
                                )
                                v3.VBtn(
                                    icon="mdi-plus",
                                    click=ctrl.add_hub_repo,
                                    density="compact",
                                    variant="tonal",
                                    color="primary",
                                )
                            # Chip list of registered repos with a remove button.
                            with html.Div(
                                v_if=("(hub_repos || []).length > 0",),
                                classes="mt-1 d-flex flex-wrap",
                            ):
                                v3.VChip(
                                    "{{ repo }}",
                                    v_for="repo in hub_repos",
                                    key="repo",
                                    closable=True,
                                    size="small",
                                    classes="mr-1 mb-1",
                                    click_close=(ctrl.remove_hub_repo, "[repo]"),
                                )
                    with html.Div(v_if=("allow_dataset_change",)):
                        v3.VSelect(
                            label="Dataset",
                            v_model=("dataset_id",),
                            items=(
                                "source_tab === 'hub' ? hub_dataset_ids : local_dataset_ids",
                            ),
                            density="compact",
                            hide_details=True,
                        )

                with html.Div(v_if=("allow_root_change",), classes="mb-1"):
                    v3.VBtn(
                        "Open in ParaView",
                        click=ctrl.open_in_paraview,
                        disabled=("!dataset_id || source_tab !== 'local'",),
                        color="primary",
                        variant="tonal",
                        block=True,
                    )
                    v3.VTooltip(
                        text=(
                            "Open a local dataset in ParaView. Add paraview "
                            "to your PATH, or set PARAVIEW_EXEC to the full "
                            "executable path before starting plaid-viewer. "
                            "Hub datasets are not supported."
                        ),
                        activator="parent",
                    )
                html.Div(
                    "{{ paraview_status }}",
                    v_if=("allow_root_change && paraview_status",),
                    classes="text-caption mb-3",
                )

                with html.Div(classes="rounded-lg border pa-2 mb-3"):
                    with html.Div(
                        classes="d-flex justify-center",
                        style=(
                            "margin: -8px -8px 8px; "
                            "border-radius: 8px 8px 0 0; "
                            "background: rgba(var(--v-theme-on-surface), 0.12);"
                        ),
                    ):
                        html.Div(
                            "Sample to load: Split, globals, base and fields",
                            classes="text-subtitle-2 mb-1",
                        )

                    v3.VSelect(
                        label="Split",
                        v_model=("split",),
                        items=("splits",),
                        density="compact",
                        hide_details=True,
                    )
                    v3.VSwitch(
                        label="Sample Globals",
                        v_model=("show_globals",),
                        density="compact",
                        hide_details=True,
                        color="primary",
                        classes="text-subtitle-1 font-weight-medium py-1",
                        style="flex: 0 0 auto;",
                    )
                    html.Div(
                        "Available Bases",
                        classes="text-subtitle-2 mb-1 mt-2",
                    )
                    # ``mandatory`` is intentionally left off so the user
                    # can deselect every base (clicking the active one a
                    # second time clears the toggle). An empty selection
                    # combined with ``show_globals=False`` makes
                    # ``_apply_user_filter`` push an empty feature filter,
                    # which clears the scene and shows the
                    # "Pick a Base or enable Globals to load the sample"
                    # placeholder.
                    # ``selected-class="bg-primary text-white"`` makes the
                    # active base visually obvious: Vuetify applies it to
                    # the toggled button, which would otherwise only differ
                    # from the inactive ones by a subtle grey background.
                    # ``color="primary"`` covers the case where the global
                    # theme overrides the default ``bg-primary`` token.
                    with v3.VBtnToggle(
                        v_model=("active_base",),
                        density="compact",
                        divided=True,
                        color="primary",
                        selected_class="bg-primary text-white",
                        classes="flex-wrap mb-2",
                    ):
                        v3.VBtn(
                            "{{ base }}",
                            v_for="base in base_options",
                            key="base",
                            value=("base",),
                            size="small",
                            variant=("active_base === base ? 'flat' : 'outlined'",),
                        )

                    # Feature filter panel sits between the Base toggle
                    # and sample navigation / rendering controls.
                    # Streaming datasets need this panel too: selecting a Base
                    # loads only geometry, so without it there is no way to
                    # request arrays for the field-to-plot dropdown. Applying
                    # a new selection restarts the stream at its first record.
                    with html.Div(
                        v_if=("has_features",),
                        classes="mb-2",
                    ):
                        with html.Div(classes="d-flex align-center mb-1"):
                            html.Div(
                                "Pre-select browsable field features",
                                classes="text-subtitle-2 flex-grow-1",
                            )
                            v3.VBtn(
                                "Load all",
                                click=ctrl.select_all_features,
                                size="x-small",
                                color="primary",
                                variant="tonal",
                            )
                        with v3.VExpansionPanels(variant="accordion", multiple=True):
                            with v3.VExpansionPanel():
                                v3.VExpansionPanelTitle(
                                    "Select features ({{ (selected_features"
                                    " || []).length }} / {{ (available_features"
                                    " || []).length }})"
                                )
                                with v3.VExpansionPanelText():
                                    html.Div(
                                        "Empty selection loads no fields.",
                                        classes="text-caption text-medium-emphasis mb-1",
                                    )
                                    with html.Div(classes="d-flex mb-1"):
                                        v3.VBtn(
                                            "Clear",
                                            click="selected_features = []",
                                            size="x-small",
                                            variant="text",
                                            classes="mr-1",
                                        )
                                        v3.VBtn(
                                            "Apply",
                                            click=ctrl.apply_features,
                                            size="x-small",
                                            color="primary",
                                            variant="tonal",
                                        )
                                    with html.Div(
                                        style="max-height: 240px; overflow: auto;",
                                        classes="pa-1",
                                    ):
                                        v3.VCheckbox(
                                            v_for="feat in available_features",
                                            key="feat",
                                            v_model=("selected_features",),
                                            value=("feat",),
                                            label=("feat",),
                                            density="compact",
                                            hide_details=True,
                                            multiple=True,
                                        )
                    html.Div(
                        "Select Sample",
                        classes="text-subtitle-2 mb-1 mt-2",
                    )

                    # Sample picker. Two mutually-exclusive widgets:
                    # - Local datasets expose an integer picker and a
                    #   random-access slider over the sample indices.
                    # - Hub streaming datasets have no ``__len__`` and can
                    #   only be consumed forward, so we expose a "Next"
                    #   button that advances the ``_StreamCursor`` by one
                    #   step via ``ctrl.stream_next``.
                    # Pick the data to load before navigating samples;
                    # rendering controls appear in the next card.
                    # On large datasets one slider pixel spans several
                    # indices, so the number input allows precise navigation.
                    with html.Div(
                        v_if=("!is_streaming",),
                        classes="d-flex align-center",
                    ):
                        v3.VNumberInput(
                            v_model=("sample_index",),
                            min=(0,),
                            max=("sample_max_index",),
                            step=(1,),
                            precision=(0,),
                            control_variant="stacked",
                            density="compact",
                            variant="outlined",
                            hide_details=True,
                            disabled=("sample_count === 0",),
                            style="width: 110px; flex: 0 0 110px;",
                            classes="mr-2",
                        )
                        v3.VSlider(
                            v_model_number=("sample_index",),
                            min=0,
                            max=("sample_max_index",),
                            step=1,
                            thumb_label=True,
                            hide_details=True,
                            disabled=("sample_count === 0",),
                        )
                    with html.Div(
                        v_if=("is_streaming",),
                        classes="d-flex align-center mb-1",
                    ):
                        v3.VBtn(
                            "Next",
                            prepend_icon="mdi-arrow-right",
                            click=ctrl.stream_next,
                            disabled=("stream_exhausted",),
                            color="primary",
                            variant="tonal",
                            density="compact",
                            classes="mr-2",
                        )
                        # Sample counter: for local datasets the slider exposes
                        # all ids up-front; for streaming datasets we report the
                        # step number (the total is unknown until the iterator
                        # is exhausted, at which point "end of stream" appears).
                        html.Div(
                            "{{ is_streaming"
                            " ? ('step ' + (stream_position + 1) + (stream_exhausted"
                            " ? ' (end of stream)' : ' (streaming)'))"
                            " : ((sample_id ?? '-') + ' / ' + sample_count + ' samples') }}",
                            classes="text-caption text-medium-emphasis mb-2",
                        )

                    html.Div(
                        "{{ status }}",
                        classes=(
                            "status === 'Pick a Base or enable Globals to load the sample' "
                            "? 'text-caption mt-2 text-error' : 'text-caption mt-2'",
                        ),
                    )
                # Time axis slider, only shown when the sample actually
                # exposes a time axis (time-dependent samples).
                with html.Div(v_if=("time_count > 1",), classes="mb-2"):
                    html.Div(
                        "Time = {{ current_time }} ({{ time_index + 1 }} / {{ time_count }})",
                        classes="text-caption mt-2",
                    )
                    with html.Div(classes="d-flex align-center mt-2"):
                        v3.VBtn(
                            icon=("playing ? 'mdi-pause' : 'mdi-play'",),
                            click="playing = !playing",
                            density="compact",
                            variant="tonal",
                            classes="mr-2",
                        )
                        v3.VBtn(
                            icon="mdi-stop",
                            click=ctrl.stop_playback,
                            density="compact",
                            variant="tonal",
                            classes="mr-2",
                        )
                        v3.VBtn(
                            icon=("play_loop ? 'mdi-repeat' : 'mdi-repeat-off'",),
                            click="play_loop = !play_loop",
                            density="compact",
                            variant="tonal",
                        )
                        v3.VSlider(
                            v_model_number=("time_index",),
                            min=0,
                            max=("time_count > 0 ? time_count - 1 : 0",),
                            step=1,
                            thumb_label=True,
                            hide_details=True,
                        )

                    # Playback controls: Play/Pause + FPS slider + loop.
                    with html.Div(classes="d-flex align-center mt-2"):
                        html.Div(
                            "Animation speed (fps):{{ String(play_fps).padStart(2, ' ') }}",
                            classes="text-caption mt-1",
                            style="white-space: pre; font-family: monospace;",
                        )
                        v3.VSlider(
                            v_model_number=("play_fps",),
                            min=1,
                            max=30,
                            step=1,
                            hide_details=True,
                            density="compact",
                        )

                with html.Div(
                    classes="rounded-lg border pa-2 mb-3",
                    v_if=("active_base",),
                ):
                    with html.Div(
                        classes="d-flex justify-center",
                        style=(
                            "margin: -8px -8px 8px; "
                            "border-radius: 8px 8px 0 0; "
                            "background: rgba(var(--v-theme-on-surface), 0.12);"
                        ),
                    ):
                        html.Div(
                            "3D Rendering options",
                            classes="text-subtitle-2 mb-1",
                        )
                    v3.VSelect(
                        label="Field to plot",
                        v_model=("field",),
                        items=("field_options",),
                        density="compact",
                        hide_details=True,
                    )
                    v3.VSelect(
                        label="Colormap",
                        v_model=("cmap",),
                        items=("cmaps",),
                        density="compact",
                        hide_details=True,
                    )
                    with html.Div(classes="d-flex ga-2"):
                        v3.VTextField(
                            label="Min",
                            v_model=("color_min",),
                            density="compact",
                            hide_details=True,
                            disabled=("color_min_mode !== 'Fix'",),
                        )
                        v3.VSelect(
                            label="Min mode",
                            v_model=("color_min_mode",),
                            items=("color_range_modes",),
                            density="compact",
                            hide_details=True,
                        )
                    with html.Div(classes="d-flex ga-2"):
                        v3.VTextField(
                            label="Max",
                            v_model=("color_max",),
                            density="compact",
                            hide_details=True,
                            disabled=("color_max_mode !== 'Fix'",),
                        )
                        v3.VSelect(
                            label="Max mode",
                            v_model=("color_max_mode",),
                            items=("color_range_modes",),
                            density="compact",
                            hide_details=True,
                        )
                    html.Div(
                        "{{ color_range_error }}",
                        v_if=("color_range_error",),
                        classes="text-error text-caption",
                    )
                    with html.Div(classes="d-flex ga-2"):
                        v3.VSwitch(
                            label="Show edges",
                            v_model=("show_edges",),
                            density="compact",
                            hide_details=True,
                            color="primary",
                        )
                        v3.VSwitch(
                            label="Iso contour",
                            v_model=("iso_contour",),
                            density="compact",
                            hide_details=True,
                            color="primary",
                        )
                    v3.VBtn("Reset camera", click=ctrl.reset_camera, block=True)

                with html.Div(
                    classes="rounded-lg border pa-2 mb-3",
                    v_if=("(sample_globals || []).length > 0",),
                ):
                    # Show globals loaded for the current sample.
                    with html.Div(
                        classes="d-flex justify-center",
                        style=(
                            "margin: -8px -8px 8px; "
                            "border-radius: 8px 8px 0 0; "
                            "background: rgba(var(--v-theme-on-surface), 0.12);"
                        ),
                    ):
                        html.Div(
                            "Sample Globals Output",
                            classes="text-subtitle-2 mb-1",
                        )

                    # PLAID globals for the current sample (filtered out of
                    # ``IterationValues`` / ``TimeValues`` bookkeeping arrays).
                    with html.Div(
                        v_if=("(sample_globals || []).length > 0",),
                        classes="mt-3",
                    ):
                        with v3.VList(density="compact"):
                            with v3.VListItem(
                                v_for="g in sample_globals", key="g.name"
                            ):
                                v3.VListItemTitle(
                                    "{{ g.name }} "
                                    "<span class='text-caption text-medium-emphasis'>"
                                    "({{ g.dtype }}, shape={{ g.shape }})"
                                    "</span>"
                                )
                                v3.VListItemSubtitle(
                                    "{{ g.preview }}", classes="text-caption"
                                )

        # File-system browser dialog for the datasets root. Scoped to the
        # server's ``browse_roots`` sandbox so the user can only reach
        # directories explicitly allowed by the operator.
        with v3.VDialog(v_model=("browse_dialog",), max_width="640"):
            with v3.VCard():
                v3.VCardTitle("Select datasets root")
                v3.VCardSubtitle(
                    "{{ browse_cwd }}", classes="text-caption text-medium-emphasis"
                )
                with v3.VCardText(style="max-height: 50vh; overflow: auto;"):
                    with v3.VList(density="compact"):
                        v3.VListItem(
                            prepend_icon="mdi-arrow-up",
                            title="..",
                            click=ctrl.browse_up,
                            v_if=("browse_parent",),
                        )
                        with v3.VListItem(
                            v_for="e in browse_entries",
                            key="e.path",
                            click=(ctrl.browse_cd, "[e.path]"),
                        ):
                            v3.VListItemTitle("{{ e.name }}")
                            v3.VListItemSubtitle(
                                "PLAID dataset",
                                v_if=("e.is_plaid_candidate",),
                                classes="text-success",
                            )
                with v3.VCardActions():
                    v3.VSpacer()
                    v3.VBtn(
                        "Cancel",
                        click="browse_dialog = false",
                        variant="text",
                    )
                    v3.VBtn(
                        "Use this directory",
                        click=ctrl.browse_select,
                        color="primary",
                        variant="tonal",
                    )

        # Indeterminate progress bar shown under the app bar while a sample
        # or time step is being loaded on the server.
        with layout.toolbar:
            # Small chip in the toolbar that advertises whether the
            # current dataset is streamed from the Hugging Face Hub (the
            # sample slider is then forward-only) or browsed from a
            # local PLAID directory (random access).
            v3.VChip(
                "streaming",
                v_if=("is_streaming",),
                size="small",
                color="secondary",
                prepend_icon="mdi-cloud-download",
                classes="mr-2",
            )
            v3.VProgressLinear(
                indeterminate=True,
                absolute=True,
                location="bottom",
                color="primary",
                v_if=("loading",),
            )

        # Vuetify animates VMain's padding when the footer height is
        # measured. The panel below sizes itself from the same layout
        # variables, so the transient mismatch resizes the application
        # and makes ResizeObserver report a loop. Layout variables change
        # immediately; the padding does not need to animate.
        layout.content["style"] = "transition: none;"
        with layout.content:
            # VContainer.fill-height is a row-oriented flex container in
            # Vuetify: tabs and panels become narrow columns beside each
            # other. Stack them vertically and give the view an explicit
            # height so the remote VTK canvas can measure its parent.
            with html.Div(
                style=(
                    "width: 100%; height: calc(100vh - var(--v-layout-top) "
                    "- var(--v-layout-bottom)); min-width: 0; min-height: 0; "
                    "display: flex; flex-direction: column;"
                ),
            ):
                with v3.VTabs(
                    v_model=("viewer_tab",),
                    color="primary",
                    style="flex: 0 0 auto; width: 100%;",
                ):
                    v3.VTab("Sample 3D View", value="sample")
                    v3.VTab("Dataset Globals", value="globals")
                with html.Div(
                    v_show="viewer_tab === 'sample'",
                    style="flex: 1 1 auto; min-height: 0; width: 100%;",
                ):
                    view = vtk_widgets.VtkRemoteView(
                        pipeline.render_window,
                        ref="view",
                        style="display: block; width: 100%; height: 100%;",
                    )
                    ctrl.view_update = view.update
                    ctrl.view_reset_camera = view.reset_camera
                with html.Div(
                    v_show="viewer_tab === 'globals'",
                    style=(
                        "flex: 1 1 auto; min-height: 0; width: 100%; overflow: hidden;"
                    ),
                ):
                    # The drawer reduces the usable content width without
                    # changing Vuetify's viewport breakpoint. Wrap based on
                    # the actual panel width instead of using md/lg columns.
                    with html.Div(
                        style=(
                            "display: flex; flex-wrap: nowrap; gap: 12px; padding: 12px; "
                            "height: 100%; min-height: 0; box-sizing: border-box;"
                        ),
                    ):
                        with html.Div(
                            style=(
                                "flex: 1 1 400px; max-width: 420px; min-width: 0; "
                                "height: 100%; overflow-y: auto;"
                            ),
                        ):
                            with html.Div(classes="rounded-lg border pa-2 mb-3"):
                                html.Div(
                                    "Data Extraction",
                                    classes="text-subtitle-1 text-center font-weight-medium py-1",
                                    style=(
                                        "margin: -8px -8px 8px; "
                                        "border-radius: 8px 8px 0 0; "
                                        "background: rgba(var(--v-theme-on-surface), 0.12);"
                                    ),
                                )
                                v3.VSelect(
                                    label="Time step Globals",
                                    v_model=("explore_time_step",),
                                    items=(
                                        "[{ title: 'First Time Step Globals', value: 'first' }, "
                                        "{ title: 'Last Time Step Globals', value: 'last' }]",
                                    ),
                                    density="compact",
                                    hide_details=True,
                                    disabled=("is_streaming || !dataset_id",),
                                )
                                v3.VBtn(
                                    "Extract Globals",
                                    click=ctrl.extract_globals,
                                    color="primary",
                                    block=True,
                                    loading=("explore_extracting",),
                                    disabled=(
                                        "is_streaming || !dataset_id || explore_extracting",
                                    ),
                                )
                                html.Div(
                                    "{{ explore_status }}",
                                    classes="text-caption my-2",
                                )
                                with html.A(
                                    href=("explore_csv_url",),
                                    download="plaid_globals.csv",
                                    style="display: block;",
                                ):
                                    v3.VBtn(
                                        "Download all Globals (CSV)",
                                        block=True,
                                        color="primary",
                                        classes="mt-2",
                                        disabled=("!explore_csv_url",),
                                    )
                                # Shared selection: parallel axes, X/Y/Z choices,
                                # the skrub report and the selected-columns CSV.
                                with html.Div(
                                    "Selected Globals ({{ explore_selected_globals.length }}"
                                    " / {{ explore_names.length }})",
                                    classes="text-subtitle-2 mt-3 mb-1",
                                ):
                                    v3.VTooltip(
                                        text=(
                                            "No Global selected: filter, then click Check "
                                            "(an empty filter checks them all). The "
                                            "selection drives parallel axes, X/Y/Z "
                                            "choices, the selected-Globals CSV and skrub."
                                        ),
                                        activator="parent",
                                        disabled=(
                                            "!explore_names.length || "
                                            "explore_selected_globals.length",
                                        ),
                                    )
                                v3.VTextField(
                                    label="Filter Globals (regular expression)",
                                    v_model=("explore_global_filter",),
                                    density="compact",
                                    hide_details=("!explore_global_filter_error",),
                                    error_messages=("explore_global_filter_error",),
                                    clearable=True,
                                )
                                with html.Div(classes="d-flex mb-2"):
                                    with html.Div(
                                        style="width: 50%; padding: 0 4px; box-sizing: border-box;",
                                    ):
                                        v3.VBtn(
                                            "Check",
                                            click=ctrl.check_filtered_globals,
                                            color="primary",
                                            block=True,
                                            disabled=(
                                                "!explore_filtered_names.length",
                                            ),
                                        )
                                    with html.Div(
                                        style="width: 50%; padding: 0 4px; box-sizing: border-box;",
                                    ):
                                        v3.VBtn(
                                            "Uncheck",
                                            click=ctrl.uncheck_filtered_globals,
                                            color="primary",
                                            block=True,
                                            disabled=(
                                                "!explore_filtered_names.length",
                                            ),
                                        )
                                # Vector Globals expand to thousands of
                                # components: only render the visible rows.
                                with v3.VVirtualScroll(
                                    items=("explore_filtered_names",),
                                    max_height=240,
                                    item_height=32,
                                ):
                                    with html.Template(
                                        raw_attrs=['#default="{ item }"']
                                    ):
                                        v3.VCheckboxBtn(
                                            label=("item",),
                                            value=("item",),
                                            v_model=("explore_selected_globals",),
                                            multiple=True,
                                            density="compact",
                                        )
                            with html.Div(classes="rounded-lg border pa-2 mb-3"):
                                html.Div(
                                    "Export & Report",
                                    classes="text-subtitle-1 text-center font-weight-medium py-1",
                                    style=(
                                        "margin: -8px -8px 8px; "
                                        "border-radius: 8px 8px 0 0; "
                                        "background: rgba(var(--v-theme-on-surface), 0.12);"
                                    ),
                                )
                                with html.A(
                                    href=("explore_columns_csv_url",),
                                    download="plaid_globals_columns.csv",
                                    style="display: block;",
                                ):
                                    v3.VBtn(
                                        "Download selected Globals (CSV)",
                                        block=True,
                                        color="primary",
                                        classes="mt-2",
                                        disabled=("!explore_columns_csv_url",),
                                    )
                                # Choose between a global report and stacked
                                # per-split reports before generating it.
                                v3.VSwitch(
                                    label="Compare individual splits",
                                    v_model=("explore_compare_splits",),
                                    density="compact",
                                    hide_details=True,
                                    color="primary",
                                    classes="mt-2",
                                    disabled=("splits.length < 2",),
                                )
                                # skrub analyses every column: generate the report
                                # of the selected Globals only on request.
                                v3.VBtn(
                                    "Generate skrub report",
                                    v_if=("!explore_report_url",),
                                    click=ctrl.generate_globals_report,
                                    block=True,
                                    color="primary",
                                    classes="mt-2",
                                    loading=("explore_report_running",),
                                    disabled=(
                                        "!explore_csv_url || explore_report_running "
                                        "|| !explore_selected_globals.length "
                                        "|| !!explore_report_blocker",
                                    ),
                                )
                                html.Div(
                                    "{{ explore_report_blocker }}",
                                    v_if=(
                                        "explore_report_blocker && !explore_report_url",
                                    ),
                                    classes="text-caption text-warning mt-1",
                                )

                                with html.A(
                                    v_if=("explore_report_url",),
                                    href=("explore_report_url",),
                                    target="_blank",
                                    rel="noopener noreferrer",
                                    style="display: block;",
                                ):
                                    v3.VBtn(
                                        "Open skrub report",
                                        block=True,
                                        color="primary",
                                        classes="mt-2",
                                    )

                                html.Div(
                                    "{{ explore_report_error }}",
                                    v_if=("explore_report_error",),
                                    classes="text-caption text-error mb-2",
                                )
                            with html.Div(classes="rounded-lg border pa-2 mb-3"):
                                html.Div(
                                    "Plot",
                                    classes="text-subtitle-1 text-center font-weight-medium py-1",
                                    style=(
                                        "margin: -8px -8px 8px; "
                                        "border-radius: 8px 8px 0 0; "
                                        "background: rgba(var(--v-theme-on-surface), 0.12);"
                                    ),
                                )
                                html.Div(
                                    "Globals exploration is unavailable for streaming datasets.",
                                    v_if=("is_streaming",),
                                    classes="text-caption mt-2",
                                )
                                html.Div("Splits", classes="text-subtitle-2")
                                with html.Div(v_for="name in splits", key="name"):
                                    v3.VCheckboxBtn(
                                        label=("name",),
                                        value=("name",),
                                        v_model=("explore_splits",),
                                        multiple=True,
                                        density="compact",
                                        disabled=(
                                            "is_streaming || !explore_names.length",
                                        ),
                                    )
                                v3.VSelect(
                                    label="Plot type",
                                    v_model=("explore_plot",),
                                    items=("['1D', '2D', '3D', 'parallel']",),
                                    density="compact",
                                    hide_details=True,
                                    classes="mt-3",
                                )
                                with html.Div(v_if=("explore_plot === 'parallel'",)):
                                    v3.VSelect(
                                        label="Parallel renderer",
                                        v_model=("explore_parallel_mode",),
                                        items=("['lines', 'parcoords']",),
                                        density="compact",
                                        hide_details=True,
                                    )
                                with html.Div(v_if=("explore_plot !== 'parallel'",)):
                                    v3.VSelect(
                                        label="X",
                                        v_model=("explore_x",),
                                        items=(
                                            "explore_selected_globals.length "
                                            "? explore_selected_globals : explore_names",
                                        ),
                                        density="compact",
                                        hide_details=True,
                                    )
                                with html.Div(
                                    v_if=(
                                        "explore_plot === '2D' || explore_plot === '3D'",
                                    )
                                ):
                                    v3.VSelect(
                                        label="Y",
                                        v_model=("explore_y",),
                                        items=(
                                            "explore_selected_globals.length "
                                            "? explore_selected_globals : explore_names",
                                        ),
                                        density="compact",
                                        hide_details=True,
                                    )
                                with html.Div(v_if=("explore_plot === '3D'",)):
                                    v3.VSelect(
                                        label="Z",
                                        v_model=("explore_z",),
                                        items=(
                                            "explore_selected_globals.length "
                                            "? explore_selected_globals : explore_names",
                                        ),
                                        density="compact",
                                        hide_details=True,
                                    )
                                with html.Div(v_if=("explore_plot !== 'parallel'",)):
                                    with html.Div(classes="d-flex align-center"):
                                        with html.Div(
                                            classes="mr-2",
                                            style="display: inline-flex; flex: 0 0 auto;",
                                        ):
                                            v3.VCheckboxBtn(
                                                v_model=("explore_labels",),
                                                label=(
                                                    "explore_labels ? '' : 'Label points'",
                                                ),
                                                density="compact",
                                                raw_attrs=['aria-label="Label points"'],
                                            )
                                            v3.VTooltip(
                                                text=(
                                                    "Adding labels to more than 1,000 "
                                                    "rows can be slow."
                                                ),
                                                activator="parent",
                                            )
                                        with html.Div(
                                            v_if=("explore_labels",),
                                            style="flex: 1 1 auto; min-width: 0;",
                                        ):
                                            v3.VSelect(
                                                label="Label from",
                                                v_model=("explore_label",),
                                                items=("explore_filtered_label_names",),
                                                density="compact",
                                                hide_details=True,
                                            )
                                # Always shown: every configuration change clears
                                # the figure until the user draws it again.
                                v3.VBtn(
                                    "Draw plot",
                                    click=ctrl.draw_globals_plot,
                                    color="primary",
                                    block=True,
                                    classes="mt-2",
                                    disabled=(
                                        "!explore_names.length || explore_plot_requested",
                                    ),
                                )
                                html.Div(
                                    "{{ explore_plot_message }}",
                                    v_if=("explore_plot_message",),
                                    classes="text-caption text-warning mt-1",
                                )

                                with html.A(
                                    href=("explore_selected_csv_url",),
                                    download="plaid_globals_samples.csv",
                                    style="display: block;",
                                ):
                                    v3.VBtn(
                                        "Download selected samples (CSV)",
                                        block=True,
                                        color="primary",
                                        classes="mt-2",
                                        disabled=(
                                            "!explore_has_selection || "
                                            "(explore_plot !== '1D' && "
                                            "explore_plot !== '2D' && "
                                            "(explore_plot !== 'parallel' || "
                                            "explore_parallel_mode !== 'parcoords'))",
                                        ),
                                    )
                                with html.Div(classes="d-flex align-center mt-3"):
                                    html.Div(
                                        "Selected rows ({{ explore_selected_count }})",
                                        classes="text-subtitle-2",
                                    )
                                    v3.VSpacer()
                                    v3.VBtn(
                                        icon="mdi-content-copy",
                                        v_if=("explore_has_selection",),
                                        click=(
                                            # Vue templates only expose ``window``,
                                            # not the ``navigator`` global.
                                            "window.navigator.clipboard"
                                            ".writeText(explore_selected_yaml)"
                                        ),
                                        title="Copy as problem definition split",
                                        density="compact",
                                        variant="text",
                                        size="small",
                                    )
                                html.Div(
                                    "No rows selected.",
                                    v_if=("!explore_has_selection",),
                                    classes="text-caption text-medium-emphasis",
                                )
                                # Indented YAML block, pasteable under
                                # ``train_split:`` / ``test_split:``.
                                html.Pre(
                                    "{{ explore_selected_yaml }}",
                                    v_if=("explore_has_selection",),
                                    classes="text-body-2",
                                    style=(
                                        "max-height: 160px; overflow-y: auto; "
                                        "font-family: monospace; user-select: text;"
                                    ),
                                )
                        with html.Div(
                            style=(
                                "flex: 1 1 300px; min-width: 0; min-height: 0; "
                                "height: 100%;"
                            ),
                        ):
                            with html.Div(
                                v_show="explore_has_plot",
                                style=(
                                    "width: 100%; height: 100%; min-height: 0; "
                                    "display: flex; flex-direction: column;"
                                ),
                            ):
                                explore_figure = plotly_widgets.Figure(
                                    display_logo=False,
                                    restyle=(ctrl.parcoords_restyle, "[$event]"),
                                    selected=(
                                        ctrl.scatter_selected,
                                        "[$event && $event.points ? "
                                        "$event.points.map(p => ({curveNumber: "
                                        "p.curveNumber, pointNumber: p.pointNumber})) "
                                        ": []]",
                                    ),
                                    deselect=ctrl.scatter_deselect,
                                    click=(
                                        ctrl.scatter_click,
                                        "[$event && $event.points ? "
                                        "$event.points.map(p => ({curveNumber: "
                                        "p.curveNumber, pointNumber: p.pointNumber})) "
                                        ": []]",
                                    ),
                                    responsive=True,
                                    autosize=True,
                                    style="width: 100%; height: 100%; flex: 1 1 auto;",
                                )

    return explore_figure
