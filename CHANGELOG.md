# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- (plaid-serve) **behaviour change:** the server listens on `127.0.0.1` by default; pass `--host 0.0.0.0` to accept remote clients. Exactly one of `--dataset` (the only dataset served) and the new `--root` (directory in which requests can select a dataset) is now required.
- (plaid-serve) request bodies are limited to 1 MiB, and invalid requests, such as unknown sample IDs or a missing problem definition, return HTTP 400.
- (plaid-serve) a `/samples` request accepts at most 100 distinct `sample_ids`; `PlaidClient.samples` sends several requests when needed.
- (plaid-serve) the server answers requests addressed to an IP address, `localhost`, the `--host` value or a name declared with the new `--allowed-host NAME`, unless a web page of another site sends them.
- (plaid-serve) `plaid-serve --ParaViewRun` returns the exit code of ParaView.
- (dataset-viewer) dataset identifiers are validated: local ones must name a direct child of the datasets root, and Hub ones must be valid `namespace/name` repo ids. `--disable-root-change` and `--disable-dataset-change` are enforced by the server; the second one also fixes the datasets root and the Hub dataset list, and hides the root panel.
- (logging) `import plaid` no longer configures the root logger; call `logging.basicConfig(level=logging.INFO)` in your application to see PLAID's INFO messages.
- (storage) `import plaid` is about twice as fast: storage backends are loaded on first use.
- (storage) writing an `hf_datasets` dataset with `num_proc=1` no longer starts a process pool, which took about 0.5 s.
- (tests) `pytest tests` runs on all cores by default; use `-n 0` for a single process.
- (storage) the values of `plaid.storage.registry.BACKENDS` are class names (strings) until a backend is first used, instead of classes; call `plaid.storage.get_backend(name)` to get a backend.
- (sample) `Sample.save_to_dir` raises `TypeError` for dtypes that pyCGNS cannot store (e.g. bool, int16, uint8, float16) instead of dropping or corrupting them.
- (sample) `Sample.add_field` raises `ValueError` when the name is already held by several solution nodes, or by one that covers only a part of the zone; delete it first with `Sample.del_field`. `Sample.update_feature_by_path` rejects multi-dimensional values of another shape.
- (sample) the default zone no longer applies to other bases, and is cleared when the default base changes.
- (sample) **breaking change:** names of bases, zones, fields, globals, tags and any other node with characters outside ASCII, such as accents, raise `ValueError` in `init_base`, `init_zone`, `add_field`, `add_global`, `add_tree` and `set_trees`, as CGNS requires. Fields and zones with such names used to work in memory, `zarr` and `hf_datasets`. Existing `zarr` and `hf_datasets` datasets with such names are still read as before; rename the nodes to save them with `cgns`.
- (cgns_helper) `get_time_values` raises a `ValueError` that says what is missing when a tree has no base or a base has no time value, instead of `IndexError` or `TypeError`.
- (sample) `Sample.save_to_dir` warns about zero-length arrays, which CGNS files cannot store: they are loaded as `None`.
- (infos/problem_definition) `save_to_file` appends `.yaml` to any name that does not end with it, instead of replacing another suffix (`x.txt` gives `x.txt.yaml`); `from_path` can read an existing file with another suffix, such as `x.yml`.
- (storage) `zarr` and `hf_datasets` refuse at write time names ending with `_times`, and features whose dtype or leading dimensions change between times; `zarr` also refuses two names that map to the same key (`a__b` and `a/b`). Time-varying strings and arrays with 3 or more dimensions use a new layout that older versions of plaid cannot read correctly.
- (storage) `save_to_disk` accepts empty splits with the `cgns` backend for any `num_proc`, and raises a clear `ValueError` with the others. With `overwrite=True`, the path received by `sample_callback` is temporary.
- (storage) `zarr` and `hf_datasets` mark nodes that are missing or have no value in some samples or times; older versions of plaid cannot read datasets that need these marks.
- (storage) `infos.yaml` has a `format_version` when a `zarr` or `hf_datasets` dataset stores data that plaid 1.1.0 would misread: non-ASCII text, nodes without value or missing from some samples, 3D+ arrays or strings that vary with time, empty arrays; with `hf_datasets`, variable arrays of 3 dimensions or more; with `zarr`, texts that vary between samples (read as `uint8` codes) and variable features whose stored path has a `__` of its own, such as `Global/a__b`. plaid 1.1.0 refuses these datasets with an error naming the field; the others have no such field. Datasets with a newer format version are refused with a request to upgrade plaid.
- (storage) `push_to_hub(..., delete_stale=True)` deletes from the repository the samples and splits that the local dataset no longer has, in the commit that updates `infos.yaml`. It refuses a partial copy of the dataset. Without it, a warning lists them. With `hf_datasets`, a push that would delete the shards of a removed split, or files of `data/` that are not parquet shards, raises `ValueError`.
- (storage) invalid arguments raise `ValueError` or `TypeError` instead of `AssertionError`, also with `python -O`.
- (storage) `save_to_disk` and `download_from_hub` write `infos.yaml` last, so a `sample_callback` can no longer read it. `init_from_disk` names the splits that `infos.yaml` does not declare in its `KeyError`.
- (storage) with `num_proc > 1`, a `ValueError` raised while preprocessing samples is no longer wrapped in a `RuntimeError`.
- (storage) parallel writes use `concurrent.futures.ProcessPoolExecutor`, which limits `num_proc` to 61 on Windows.
- (storage) `save_to_disk` calls `sample_constructor` exactly twice per sample with `zarr` and `hf_datasets`, instead of once more per split. Writing large arrays with `zarr` is about twice as fast (no change in a test with 600 small arrays per sample), and opening a local `zarr` dataset no longer opens every sample.
- (storage/zarr) reading some features of a sample no longer opens the other ones: about 20 times faster for one field out of 600. Reading whole samples is 1.1 to 1.6 times faster, depending on their content.
- (storage) `huggingface_hub>=2.7,<3` is now a declared dependency. `num_workers` has no effect in `push_to_hub` with the `cgns` and `zarr` backends. `plaid.storage.common.reader.prepare_local_folder_for_download` is removed.
- (plaid-check) warn about traces of data damaged by older versions: `TRANSPOSED_ZONE`, `DROPPED_FEATURES`, `DUPLICATED_FIELD` and `DUPLICATED_TIME`. `TRANSPOSED_ZONE` only recognizes a transposed zone size: transposed fields or coordinates of a `cgns` dataset written by plaid 1.1.0 are not detected when the size of their zone is right.
- (dataset-viewer) split `viewer/trame_app/server.py` into `layout`, `vtk_pipeline`, `globals_explorer`, `globals_helpers`, `navigation`, `time_axis`, `features` and `dataset_sources`, without behaviour change.
- (cgns_vtk) globals of trees with several bases are stored on the root multiblock instead of its first block.
- (ci) the "Tests passed" check sums up the tests of a pull request, which run on its merge with `main`; branches without a pull request are no longer tested. macOS is tested every night and on manual runs only, because GitHub lacks macOS runners.
- (packaging) declare the license as the SPDX expression `BSD-3-Clause` (PEP 639); building from source requires `setuptools>=77`.
- (CI) pass PR titles and release tags through environment variables (#375), pin the publishing actions to commit SHAs, use the locked dependencies, and cancel superseded runs.
- (tests) run the test suite in parallel with `pytest-xdist` in CI and in the pytest hook, which runs at pre-push instead of pre-commit. Existing clones must sync the development environment and run `pre-commit install` again.
- (typing) ship `py.typed`, so that type checkers use the annotations of plaid.
- (typing) `Sample.get_nodes`, `get_elements`, `get_nodal_tags` and `get_element_tags` are annotated with `np.ndarray`.
- (CI) the lint workflow runs pyright and fails on any error, and ruff also checks the `B`, `UP` and `SIM` rules.
- (storage) split names must be letters, digits and underscores, or several such words separated by single dots, and not `all`, with all backends: `save_to_disk`, `push_to_hub` and `plaid-tools` refuse the others before writing anything. Names such as `train-1` were accepted by `cgns` and `zarr`; existing datasets stay readable, and `plaid-tools partition` can write each split again under another name.
- (sample) `Sample.add_global` refuses the name `Time`, which is the node that holds the time of the `Global` base.
- (storage/zarr) chunks full of zeros are written too, so that a lost chunk is detected by the reader and by `plaid-check`. Datasets with many zeros have more files (up to 86% more in a test where 19 fields out of 20 are zero, written in about 10 to 25% more time, still faster than plaid 1.1.0).
- (dataset-viewer) the viewer answers requests addressed to an IP address, `localhost`, the `--host` value or a name declared with the new `--allowed-host NAME`, unless a web page of another site sends them.
- (plaid-serve) a connection blocked for 30 seconds while reading a request or sending a reply is closed. A client that reads less than a few KB/s is closed too.
- (plaid-check) messages about globals give the time: `train[0][0.0] global/x`.
- (ci) the test jobs have a maximum duration.
- (dataset-viewer) stopping the viewer also closes the ParaView that it launched, also through a script on Linux and macOS.
- (dataset-viewer) picking a base or fields keeps the current sample, and the camera frames the new base.
- (plaid-serve) chunked bodies and invalid `Content-Length` values are refused with HTTP 400, instead of being treated as an empty request or closing the connection.
- (plaid-tools) `subset`, `merge` and `partition` refuse a source whose number of samples differs from `infos.yaml`, such as a damaged dataset or a partial download, and an output inside a source. Complete splits can still be selected with `--select`.
- (plaid-check) `GLOBAL_SHAPE_MISMATCH` is only reported when the number of dimensions of a global changes between samples: texts and arrays of variable size are valid.
- (sample) `Sample.save_to_dir` raises `ValueError` when two nodes with the same parent, such as two zones or two tags, have the same name, instead of losing one of them. A base with several time values is refused too.
- (sample) `Sample.add_field` refuses the names `GridLocation`, `gridlocation`, `PointList` and `PointRange`, which describe the solution node.
- (sample) `Sample.get_element_tags` also returns the `EdgeCenter` tags of unstructured zones.
- (storage) `push_to_hub` refuses, before any upload, to replace a sample of the repository that has files the new one does not have (`cgns` and `zarr`): old and new data would be mixed. Pass `delete_stale=True` to delete these files.
- (dependencies) the minimal versions are now `datasets` 4, `zarr` 3.1.2, and for the viewer `skrub` 0.10.1, `trame-plotly` 3.1 and `trame-vuetify` 2.9: plaid failed with older ones.
- (CI) the tests also run with the lowest accepted versions of the dependencies, and when `.github/scripts` changes. The CI runs the forbidden-pattern hook, which now ignores relative paths such as `ds/data/train`.

### Fixed

- (plaid-check) accept deliberately missing output features in samples declared in `test_split` (for example public benchmarks that hide their test outputs), including with `--strict`; input features remain required on both splits and output features present on a test split are still validated. Train/test roles follow the `train_split`/`test_split` declarations rather than split names.
- (dataset-viewer) selecting a stream no longer consumes its first sample before "Next", and changing split or dataset with a base selected no longer reloads the samples twice.
- (dataset-viewer) fix the extraction and CSV export of Globals with non-ASCII text.
- (dataset-viewer) the camera is framed again when the dataset changes, and 3D meshes are no longer cut.
- (dataset-viewer) the colour legend uses enough digits to tell its labels apart.
- (dataset-viewer) a constant field no longer shows "Color Min must be less than Color Max" nor keeps the colour range of the previous time step, unless a limit is fixed.
- (dataset-viewer) log messages and errors are written to the console again.
- (dataset-viewer) fix `plaid-viewer` crashing at startup with `PermissionError` when the temp directory is shared with other users (e.g. `/tmp` on HPC login nodes): the orphan cache sweep now only inspects `plaid-viewer-*` entries and skips those it cannot stat.
- (sample) fix `Sample.save_to_dir` transposing C-ordered multi-dimensional arrays (including `Zone_t` of samples read from zarr) when saving to CGNS. Files already written from such arrays stay transposed and must be regenerated.
- (sample) `Sample.save_to_dir(memory_safe=True)` raises `subprocess.CalledProcessError` when the writing subprocess fails, instead of silently producing no file.
- (sample) fix interpreter crashes when CGNS samples are loaded or saved from several threads.
- (storage) `zarr` and `hf_datasets` no longer return wrong data for: features with the same bytes but different shapes or dtypes, names starting with `Time` (e.g. `TimeStep`), arrays with 3 or more dimensions, and strings that vary with time. Datasets already written with such features must be regenerated; reading raises an error only for the last two cases.
- (storage) `indexers` are applied to each time instead of the concatenated times; negative indices work with `hf_datasets`.
- (storage) samples with different features, bases or times are read back with all their values with `zarr` and `hf_datasets`, which also support zero-length arrays and datasets whose features are all constant.
- (storage) `save_to_disk` and `download_from_hub` with `overwrite=True` replace the existing dataset only once the new one is complete; both need disk space meanwhile. If the replacement itself fails, both are kept: Windows cannot replace a dataset that is still loaded.
- (storage) `init_from_disk` names the folder that has no PLAID dataset (#369).
- (storage) a dataset whose first writing or download was interrupted raises a clear `FileNotFoundError` when loaded, instead of passing for a smaller complete dataset. Datasets interrupted with older versions are not detected: check them with `plaid-check`.
- (storage) `save_to_disk` removes what it wrote when a first write fails, so that a retry does not need `overwrite=True`.
- (storage) `save_to_disk` with `num_proc > 1` no longer waits forever when a worker process dies (crash in a library, lack of memory) or when `worker_initializer` fails: it raises a `RuntimeError`, removes an incomplete new dataset and keeps an existing one.
- (storage) `save_to_disk` with the `zarr` and `hf_datasets` backends raises a `ValueError` naming the node instead of silently altering a text: NUL character before its end, array of several strings, or constant multi-character bytes. Trailing NUL padding is still removed.
- (storage) `save_to_disk` with the `zarr` and `hf_datasets` backends raises a `ValueError` naming the node and both types when the same path has different CGNS types in different samples, splits or times. The last type used to replace the others, so that `get_field` could return `None`. Datasets already written this way must be regenerated.
- (storage) accented (UTF-8) text values stored as `S1` arrays round-trip with the `zarr` and `hf_datasets` backends.
- (storage) `Converter.sample_to_plaid` keeps the stored dtypes with `hf_datasets`.
- (storage) `push_to_hub` works again with the `cgns` and `zarr` backends: it used `HfApi.upload_large_folder`, which `huggingface_hub` 2.7 no longer has.
- (storage) `init_streaming_from_hub` works with the `cgns` backend, instead of requesting metadata that is not published.
- (downloadable_examples) a failed download raises at once with its cause, instead of `queue.Empty` after 120 s; a download that hangs raises `TimeoutError`.
- (storage) `save_constants_to_disk` accepts a `str` path, as documented.
- (storage/hf_datasets) `worker_initializer` is also called in the workers that generate the dataset; it must be picklable.
- (storage/hf_datasets) `download_from_hub` no longer mixes splits whose names start with each other: `test` also received the samples of `test_ood`, without any error. **Local copies already downloaded with this backend may be wrong**: check them with `plaid-check` (`SPLIT_COUNT_MISMATCH`, `DUPLICATED_DATA`) and download them again if it reports these errors.
- (storage/hf_datasets) arrays of characters with 2 or more dimensions that vary between samples are refused with a clear message instead of a pyarrow error.
- (storage/zarr) `download_from_hub(..., features=...)` works, also downloads the nodes and times needed to rebuild samples, and rejects unknown features. Streaming supports samples with missing features.
- (storage/zarr) strings are read back as strings, and names containing `__` can be read back, including in existing datasets.
- (storage/zarr) the error for a string with a NUL character names the feature.
- (sample) `get_elements` concatenates sections of the same type, in `ElementRange` order, instead of keeping only the last one.
- (sample) `get_elements` splits `MIXED` sections by element type and reads `NODE` and high-order types such as `BAR_5`. `NGON_n` and `NFACE_n` sections raise an error that names the section, which `Sample.summarize` reports.
- (sample) `get_element_tags` includes the last element of family tags, supports freely named sections, uses the requested base and time, and no longer prints.
- (sample) `get_element_tags` returns the cell `ZoneSubRegion_t` tags, and family tags account for `MIXED` sections.
- (sample) `add_global` no longer stores `None` when an existing global is replaced by a boolean or by an array of a dtype that pyCGNS does not know. Boolean scalars are stored as integers, and zero-dimensional arrays can be read back.
- (sample) `get_nodal_tags` names `ZoneSubRegion_t` tags after their own node and supports zones without BC or `GridLocation`. `PointRange` is read in its `(1, 2)` form and includes both ends in 2D; tags of structured zones follow the node order of `get_nodes`.
- (sample) `del_global` no longer raises after deleting a one-character string, or a string or boolean array of size 1.
- (sample) `Sample.add_global` accepts strings with accents, stored in UTF-8, and `Sample.save_to_dir` accepts them in single-string arrays.
- (sample) `Sample.save_to_dir` and `Sample.load_from_dir` raise a clear `ValueError` for names outside ASCII, instead of `SystemError`.
- (sample) `Sample.save_to_dir` raises `ValueError` for names of more than 32 characters, whose nodes were silently lost; `Sample.set_trees` refuses them, and names containing `/`, as `add_tree` does.
- (sample) `set_default_base` and `set_default_zone_base` leave the defaults unchanged when they fail.
- (sample) `get_feature_by_path` accepts `np.float32` times, and the feature-path methods handle an empty `Sample`.
- (cgns_helper) nodes with an empty type are no longer taken for bases or elements, and `unflatten_cgns_tree` accepts an empty tree.
- (sample) `get_global_names` returns unique names and no longer hides names containing `Time`; `get_tree(only_mesh=True)` and `get_feature_paths_by_type` accept any base name; `get_nodes` supports grids without `CoordinateY`; loading ignores files other than `mesh_*.cgns` in `meshes/`.
- (sample) `Sample.add_field` writes to a single solution node instead of every node at the same location, and uses the full node and cell counts of structured zones, as `summarize_cgns_tree` does. Solutions without `GridLocation` are handled as `Vertex`.
- (sample) `Sample.update_feature_by_path` no longer changes the caller's array or creates an empty tree.
- (sample) `Sample.set_trees` sets the time metadata of each tree, so no time step is lost after save and load; `Sample.del_tree` unsets the default time when that time step is deleted.
- (sample) `Sample.init_base` returns the existing base instead of crashing; `Sample.init_zone` without a name creates a uniquely named zone instead of a duplicate.
- (sample) `Sample.save_to_dir(overwrite=True)` keeps the previous sample if saving fails or is interrupted. If the process is killed during the final replacement, it is left next to the sample, in a hidden directory ending with `-old`.
- (infos/problem_definition) keep dots in file names: `pb_0.5` and `pb_0.7` are saved to and loaded from two distinct `.yaml` files.
- (problem_definition) `add_input_features` and `add_output_features` refuse features that are already on the other side, and a refused call leaves the problem definition unchanged. A single string is refused for `input_features` and `output_features` instead of being split into letters.
- (problem_definition) a refused assignment, such as an input feature that is already an output, leaves the object unchanged.
- (cgns_vtk) CGNS/VTK round trips keep all cells of structured zones, globals of trees with several bases or zones, and string globals.
- (cgns_vtk/cgns_json) text values with accents no longer make `VtkToCGNSTree` and `cgns_tree_from_json_payload` fail.
- (cgns_vtk) structured zones with coordinates of shape `(ni, nj[, nk])` are exported to VTK with the right cells, and their fields and tags stay aligned. `PointRange` and multi-index `PointList` tags are exported on the right points and cells; `FaceCenter` and `EdgeCenter` tags of 2D and 3D structured zones are no longer exported as cell tags.
- (cgns_helper) `compare_cgns_trees` and `compare_leaves` detect differences between scalar values and between arrays of different shapes.
- (plaid-check) report an error (`MISSING_SPLIT`) when a non-empty split declared in `infos.yaml` is absent from disk, and name all the identical samples in duplicate warnings.
- (plaid-check) no longer crashes on fields held by several solution nodes.
- (plaid-check) report an error when `problem_definitions` is a file instead of crashing.
- (plaid-serve) stopping the server, with Ctrl-C or SIGTERM, stops the ParaView it launched, also through a script on Linux and macOS, and removes temporary files.
- (plaid-serve/dataset-viewer) `plaid-serve --ParaViewRun` and "Open in ParaView" work from a Windows drive under WSL.
- (ParaView plugin) refresh the timesteps when the selected sample or split changes, and show matrix globals of the experimental VTK Sample reader in the right orientation.
- (ParaView plugin) the sample shown is always the one selected, also after loading a state file or changing split, host or port. An invalid selection gives an error instead of another sample.
- (ParaView plugin) the Explorer opens on the first sample, does not contact the default port before the chosen one, and reports an unreachable server in one line.
- (ParaView plugin) report a missing `paraview` or `plaid` with a clear `ImportError` instead of a `NameError`.
- (dataset-viewer) changing the datasets root refreshes features, samples, Globals and the 3D view when both roots contain a dataset with the same name; removing a Hub dataset clears all its cached metadata; invalid preferences files no longer prevent startup.
- (docs) fix the conda development setup commands and add `plaid.cli.tools` and `plaid.viewer.paraview_session` to the API reference navigation.
- (examples) the client-server example runs with the current API, and `import plaid.downloadable_examples` no longer emits a beartype warning.
- (storage) `zarr` and `hf_datasets` refuse to write a `<Base>/Time` node whose content would be changed or lost when reading, instead of losing it silently. A node without value, or absent, is still accepted and gets its usual value when reading. The `cgns` backend stores any content.
- (sample/storage) names that a backend loses or cannot read back are refused at creation and at write: empty, `.`, `..`, with a leading space, a backslash or a control character. Existing samples and datasets stay readable.
- (storage) `indexers` made of booleans or floats raise a `TypeError` instead of being cast to integers, which read wrong values; convert a mask with `np.flatnonzero(mask)`. Unsigned indices too large for int64 raise an `IndexError`.
- (storage) `save_to_disk` and `save_problem_definitions_to_disk` refuse the identifiers of `pb_defs` that are paths, such as `../name` or `a/b`: the file was written outside `problem_definitions`, or in a subfolder that is never read.
- (storage) parallel writes no longer leave worker processes behind when the main process is killed (SIGKILL, SIGTERM, lack of memory).
- (plaid-check) check globals at every time, and coordinates: NaN or Inf after the first time or in a coordinate were not seen, and a global present at some times only gave false errors. An invalid value that does not change with time is reported once.
- (plaid-check) report the missing chunks of `zarr` datasets (`MISSING_CHUNK`). Only for datasets written from this version on.
- (dataset-viewer) `--dataset-id` is honoured when the viewer starts, for local and Hub datasets.
- (dataset-viewer) bases of any name that contain a mesh are offered, not only those starting with `Base_`, also when the first sample does not have them; with `cgns`, they are listed once a sample that has them is shown. With the `cgns` backend, **Sample Globals** alone shows the Globals of the sample.
- (plaid-serve) a client that sends a request over 1 MiB receives the error message instead of a closed connection (up to 100 MiB).
- (dataset-viewer) the status line no longer stays on "Preparing Globals..." after a very fast extraction with Python 3.14.
- (dataset-viewer) the temporary cache directory is only accessible to its owner.
- (ci) the release checksum workflow uses the tag of the release that triggered it, or the one given to a manual run, and fails if the download fails.
- (sample) `Sample.save_to_dir` keeps `np.longlong` arrays, such as the connectivity of meshes converted from VTK, instead of losing them without a message. `zarr` and `hf_datasets` accept them too.
- (sample) a `Sample.save_to_dir` that fails removes what it wrote, instead of leaving a sample with only some of its times.
- (cgns_vtk) trees made by `VtkToCGNSTree` can be saved with `zarr` and `hf_datasets` without going through a CGNS file.
- (storage) the error for a dtype that `zarr` and `hf_datasets` cannot store gives the name of the feature.
- (dataset-viewer) `plaid-viewer` no longer stops after 300 s without a browser.
- (dataset-viewer) fields that exist only at some times are offered at these times.
- (dataset-viewer) a field with only NaN values shows a message and a readable legend.
- (dataset-viewer) the axes of the Globals plot are different Globals by default.
- (dataset-viewer) the temporary files given to ParaView are removed by the next viewer when the previous one was killed.
- (dataset-viewer) without the `viewer` extra, `plaid-viewer` prints the installation command instead of a traceback.
- (plaid-serve) a dataset replaced with `overwrite=True` is served in its new version, and one reply never mixes two versions.
- (plaid-serve) `PlaidClient` and the ParaView plugin show the message of the server when it refuses a request, instead of only `HTTP Error 403: Forbidden`.
- (plaid-serve) `plaid-serve --ParaViewRun` opens ParaView on the address given by `--host`, and ignores an inherited `PLAID_HOST`.
- (plaid-serve) an address that cannot be parsed gets HTTP 400, and the log shows the real port with `--port 0`.
- (paraview_plugin) the times of a sample are announced in increasing order, whatever the order in which they were added.
- (paraview_plugin) the self-contained plugin no longer uses type syntax that Python 3.9 of ParaView 5.11 cannot import.
- (storage/zarr) reading an array that lost a chunk raises a `FileNotFoundError` that names the feature and the file, instead of returning zeros. Only for datasets written from this version on.
- (plaid-check) report the features of a problem that are absent from any sample, not only from the first one, and `cgns` samples without mesh files (`MISSING_MESH`). Empty samples no longer give errors about missing features.
- (plaid-check) an unknown `--problem-definition` is an error even if the dataset has no problem definition.
- (plaid-tools) remove the temporary directory on SIGTERM, and show a readable error for damaged sources.
- (storage) `init_from_disk` returns the splits in the order of `infos.yaml` with every backend, instead of the order of the disk, so `plaid-tools partition --seed` gives the same result on every machine.
- (cgns_vtk) cell fields follow their cells when a mesh mixes cell types or stores its sections out of order, also in the ParaView plugin.
- (cgns_vtk) a tag that has the name of a field no longer replaces its values: it is exported as `<name>_tag`, with a warning. Big-endian arrays keep their values.
- (cgns_vtk) point and boundary-cell tags of the same name are both kept: the second is named `<name>_FaceCenter` or `<name>_EdgeCenter` in the CGNS tree.
- (cgns_vtk) fields and globals that VTK cannot store, such as complex values or 3D globals, are ignored with a warning instead of preventing the display of the sample.
- (sample) `Sample.save_to_dir` writes the time step of each tree, so trees given to `Sample(data=...)` with the same or no time metadata are all loaded back.
- (sample) tags no longer include the points of their `BCDataSet_t`, decreasing `PointRange` are read, and zones whose sizes are stored as a column are supported.
- (problem_definition) `save_to_file` always writes UTF-8, and `from_path` names the file in which plaid 1.1.0 may have saved a dotted name such as `pb_0.5`.
- (storage) `Converter.to_plaid` and `to_dict` read the right rows of a `hf_datasets` dataset after `select`, `shuffle`, `filter` or `train_test_split`.
- (storage) `init_streaming_from_hub(features=[...])` works with `zarr` and `hf_datasets`: the nodes needed by the features are added, and `sample_to_plaid` returns samples with these features only.
- (storage) `to_plaid(features=[...])` reads the fields of a solution with any name, and `GridLocation` or a solution node requested alone.
- (storage) saving a Python value (list, number, text) or a 2D array of strings with `zarr` or `hf_datasets` raises an error that names the node.
- (dataset-viewer) selecting features of a streamed dataset loads them, instead of failing when the sample is read.
- (sample) `Sample.load` warns when two mesh files have the same time, which older versions could write: only the last one is kept.
- (sample) `Sample.load` raises the usual Python error, such as `PermissionError`, for a mesh file that cannot be opened.

### Removed

- (dataset-viewer) remove `PlaidDatasetService.get_sample_summary` and `SampleSummary`: the method failed with every `Sample`.

## [1.1.0] - 2026-12-11

### Added

- (plaid-tools) add `subset`, `merge`, and `partition` commands for local datasets. They write a new dataset without modifying sources and can convert the output to CGNS, Hugging Face Datasets, or Zarr. Problem definitions are not copied because split names and sample indices can change.
- (dataset-viewer) explore Globals across local dataset splits at the first or last time step, with interactive plots, sample selection, CSV exports, and skrub reports. Selected sample IDs can be copied into a problem definition.
- (public API) expose dataset initialization, Hub downloads, and dataset metadata and problem-definition helpers directly from `plaid`.
- (dataset-viewer/docker) add a Docker image and Compose configuration for running `plaid-viewer` with headless CPU rendering, a non-root user, and read-only dataset mounts; include usage documentation and a GitHub Actions smoke test for HTTP startup and CGNS sample rendering.
- (ParaView plugin) add a Sample JSON reader that works with the self-contained plugin without PLAID installed, and an optional Sample directory reader using `Sample.load_from_dir`. Both readers support timestamp navigation and structured, unstructured, or multiblock output.
- (ParaView plugin) add an experimental `PlaidSampleVTKReader` that reads Sample directories or their `meshes` subdirectories through VTK's native CGNS reader without PLAID or pyCGNS. It uses physical timestamps for nearest-timestep navigation and returns native VTK multiblock output, leaving the existing PLAID directory reader unchanged.
- (ParaView plugin) expose a second, time-synchronized Globals table output on the experimental VTK Sample reader, using `h5py` to read Sample global values.
- (docs) document individual Sample export and loading in ParaView, reader dependencies, and the experimental VTK reader's hierarchy differences and CGNS compatibility limitations.
- (dataset-viewer) add an **Iso contour** switch that limits the colormap to 9 color bands, to visualize the iso contours of the field.
- (dataset-viewer) add independent **Min** and **Max** color scale limits, each with a **Dynamic** (default), **Fix** or **Grow only** mode; invalid fixed limits keep the last valid scale and show an error.
- (dataset-viewer) expose individual vector components (e.g. `U_x`, `U_y`) alongside vector magnitude in **Field to plot**, with signed component color ranges and VTK's artificial 2D padding component hidden.
- (dataset-viewer) add a **Compare individual splits** switch to generate stacked skrub reports per split, with tabs synchronized across reports; turn it off to return to the global report.
- (ParaView plugin) support direct CGNS-tree/VTK conversion, including VTK-to-CGNS export, CGNS hierarchy and tag preservation, and bulk connectivity conversion for uniform fixed-size unstructured grids. The self-contained plugin bundle can be written to a caller-provided directory.
- (storage/writer) add optional `sample_callback` to `save_to_disk`, invoked once per sample right after it is written to disk as `sample_callback(split_name, index, sample_path)`. This lets callers process samples one by one once written instead of waiting for the whole dataset. Currently supported for the `cgns` backend, including parallel writing (`num_proc > 1`), where the callback runs inside the worker processes and must be picklable and process-safe.
- (python env) add Python 3.14 support.
- (examples) add a finite-element example with integration-point (Gauss point) field data.
- (dataset-viewer) add an **Open in ParaView** button for local datasets: it serves the selected dataset through a loopback-only `plaid-serve` data API on the first available port in 8081–8090 and launches ParaView with the PLAID plugin, keeping the server alive until ParaView exits. The ParaView executable is read from `PARAVIEW_EXEC` (default `paraview`).
- (docs) generate the viewer screenshots from a synthetic dataset (`docs/source/images/generate_viewer_images.py`) and embed an interactive skrub report, built with the documentation, in the viewer page.
- (types) integrate beartype runtime type checking and improve type annotations across the package, including structural protocols for service dependencies and runtime-safe NumPy array aliases.

### Changed

- (packaging) the PyPI distribution is renamed from `pyplaid` to `plaid`. During a transition period, `pyplaid` is still published as an empty alias that depends on `plaid` at the same version; replace `pyplaid` with `plaid` in your requirements. If `pyplaid` < 1.1 is already installed, run `pip uninstall pyplaid` before `pip install plaid`: upgrading it in place with pip removes the `plaid` module (repair with `pip install --force-reinstall --no-deps plaid`).
- (python env) raise the minimum supported Python version to 3.11.5; Python 3.11.0–3.11.4 are no longer supported.
- (dataset-viewer) require Trame 4.
- (types) public functions and methods now check their arguments and return values at runtime with beartype: a call with a wrong type (e.g. a `str` where a `Sample` is expected) raises `beartype.roar.BeartypeCallHintViolation` instead of failing later or silently. `int` stays accepted where `float` is expected.
- (dataset-viewer) hide the **Open in ParaView** desktop launcher, its tooltip and status message when `--disable-root-change` is used for server deployments without a desktop.
- (plaidcheck/problem_definition) support multiple subsplits per problem-definition split.
- (dataset-viewer) keep the camera viewpoint when changing samples; it is only reset on the first load or by **Reset camera**.
- (dataset-viewer) keep the current physical time when changing samples, using the closest available time step of the new sample.
- (plaid-serve) `--ParaViewRun` now starts the data API before launching ParaView, and passes a generated script that creates and displays a **Plaid Explorer** source automatically.
- (ParaView plugin) rename the server port property from `Port` to `PortNB` (`SetPort` to `SetPortNB`); update ParaView state files and scripts that set it.
- (sample) `Sample.add_tree` now defaults to `in_place=False`: it recursively copies the CGNS tree structure without copying the NumPy arrays, and marks the shared arrays (including those in the caller's tree) and newly created time metadata read-only. Pass `in_place=True` to reuse the tree structure without changing array writeability.

### Fixed

- (dataset-viewer) allow the viewer to start when the datasets root contains no datasets.
- (sample) let `Sample.get_physical_dim()` resolve the physical dimension across multiple bases when they agree.
- (CGNS) resolve family names and tags within each zone when converting trees for CGNS compatibility.
- (dataset-viewer) discard extracted Globals when the time step changes, so plots, CSV exports and skrub reports never mix time steps.
- (dataset-viewer) discover bases and paths in CGNS-backed datasets.
- (dataset-viewer) render the selected colormap (viridis, plasma, ...) instead of a rainbow hue ramp, and color the **Show edges** switch so its state is visible.
- (storage/preprocessor) preserve the source floating-point dtype during schema inference.
- (storage/reader) Fix HF backend split download not respecting `~` character on Linux.
- (tests/cli) make `test_run_server_until_process_exits_starts_and_stops_server` independent of thread scheduling: `serve_forever` runs in a background thread and may be recorded after `server_close`, which made the test fail on CI.
- (sample) fix `Sample.add_tree` keeping the source `Time/TimeValues` when a tree is reused at another time step: every inserted base now gets the insertion time, so the second step no longer overwrites the first on save/load.
- (sample) fix `Sample.summarize()` to show each global's value at its own time step instead of using the default time. Multi-step summaries label each Scalars entry with its timestamp.

### Security

- (development dependencies) lock Soup Sieve to 4.1.4 and remove the older 2.x resolution for Python versions below 3.11.5.

## [1.0.0] - 2026-07-07

- This version introduces major modifications of the library.

### Added

- (utils/cgns_helper) add `get_element_names` utility to extract element names from a CGNS tree.
- (docs) add an upgrade guide describing breaking changes when migrating from the `0.1.x` series to `v1.0.0`.
- Add files to support mybinder.org
- (plaid-check) add a simple app to check the integrity of a plaid database
- (dataset-viewer) add a trame app for dataset visual exploration.
- (sample/features) add_field: check field size consistency with geometrical support.
- (sample) add `set_trees` to `Sample` delegated methods: `sample.set_trees(...)` now works as a direct proxy to `SampleFeatures.set_trees`, consistent with other delegated tree methods.

### Changed

- (sample) **Breaking**: remove the `path` constructor argument from `Sample`; use `Sample.load_from_dir(path)` or `sample.load(path)` for explicit disk loading.
- (infos) add an infos.py file with a pydantic Info class at the same level as ProblemDefinition.
- (cgns_backend) remove constant/variable mechanism in reading and writing paths for the cgns_backend.
- (docs) update logos and migrate to Zensical.
- (problem_definition) rename add_(in/out)_features_identifiers to add_(in/out)put_features. Impose order in yaml keys.

### Fixes

- (constants) fix memmaps types correctly, by inferring from constant_schema.

### Removed

- (examples) remove downloadable_example from run_examples scripts to prevent crash when huggingface services are not fully operational.

## [0.1.15] - 2026-03-25

### Changed

- (storage/writer) **Breaking**: simplify `save_to_disk` API — replace `generators` (dict of `functools.partial`) with two explicit parameters: `sample_constructor` (a callable taking a single identifier and returning a `Sample`) and `ids` (a dict mapping split names to sliceable sequences of identifiers of any type). PLAID now handles iteration, generator creation, and parallel sharding internally.

### Fixes

- (storage/writer) generate_datasetdict_to_disk: free DatasetDict memory after saving to disk to release for tempfile

## [0.1.14] - 2026-03-23

### Added

- (env) add uv-compatible environment management for Linux

### Changed

- (storage/writer) simplify parallel dataset generation API: `save_to_disk` now exposes `split_n_samples` as the high-level sharding entrypoint while keeping `gen_kwargs` for backward compatibility.
- (storage/docs) clarify generator contract for storage writing: generators must accept `ids`; with `split_n_samples`, these are local split indices (`0..n-1`) and are internally sharded by PLAID when `num_proc > 1`.
- (tutorials/storage) update parallel and sequential examples to consistently handle local-vs-global indexing when using curated split subsets.
- (containers/features) `add_field` now warns and auto-converts `np.int32`/`np.int64` fields to `np.float64` for CGNS compatibility.
- (sample) add_tree: add in_place arg to decide whether the added tree should be kept unchanged (with in_place=False).
- (docs/actions) better explain which package and dev env for which OS, and repair readthedocs generation.
- (containers/managers) return a warning when an automatically resolved time stamp is different from 0.0.
- (storage/writer) add validate_required_infos before creating and pushing heavy data to prevent later error
- (storage) add splits args to init_from_disk, add train_test_split for all backends.
- (utils/cgns_helper) add update_features_for_CGNS_compatibility which enable filtering features in conv.to_plaid while maintaining a correct CGNS tree (geometrical support is kept when only a field is requested, for instance).
- (containers/utils) strengthen `_check_names` to support `None` values and enforce CGNS node name length constraints (<=32 characters).
- (containers/features) validate all names in input trees in `SampleFeatures.add_tree` before insertion.

### Fixes

- (storage/writer) save_to_disk: dataset write has been moved after metadata writes, for errors concerning meta data to be raised instantly (without waiting for all the heavy data to be written)
- (storage/common/reader) clarify constants loading policy: local disk keeps numeric constants as `np.memmap` for efficiency, while Hub metadata loading materializes them to in-memory arrays to avoid temporary-directory lifetime issues.
- (sample) get_global in the scalar case now returns the scalar with the original type.
- (datasets) fix missing location use in get_field_names, and improve corresponding tests.
- (cgns_helpers) update_features_for_CGNS_compatibility: fix behavior where input variable was modified by the function.
- (storage/common/preprocessor) make constant_features split-dependant.
- (storage/zarr/bridge) remove missing keys check: required for zarr backend for which written features cannot be `None`.
- (storage/common/bridge) complete missing keys with `None` in bridges: required for reading zarr backend for which written features cannot be `None`.
- (storage) fix cgns and zarr parallel writers (spawn as many processes as num_proc instead of num_shards)
- (sample) fix fields summarize in `__str__`
- (tests/containers) update sample field-name fixtures and add dedicated coverage for invalid CGNS name lengths.

### Removed

- (storage) remove train_test_split - this lead to unwanted behaviors with the `hf_datasets` backend.
- (storage) remove `extra_fields` and useless `__setattr__`/`__getattr__` mechanisms.

## [0.1.13] - 2026-01-22

### Added

- (storage/reader) Converter class: to_dict now takes features argument to prevent reading complete samples.
- (containers/utils) add get_feature_details_from_path.
- (problem_definition) add set_[out/in]_features_identifiers.
- (containers/managers/default_manager) A new DefaultManager class to handle default CGNS context values (base, zone, time).

### Changed

- (sample/features) rename get_mesh to get_tree to homogeneize syntax, and add `only_mesh` option.
- (utils) move storage/common/tree_hjandling methods to utils/cgns_helpers to prevent circular imports.
- (storage) minor refactoring, simplify configure_dataset_card for all backends, problem_definitions handles as a dict instead of a list, change pickle support to numpy.memmap + json for constant parts of the CGNS trees, add `path` param to dataset when read from disk.
- (SampleFeatures) renamed `get_$_assigment` to `resolve_$`. For instance: `get_time_assginment` -> `resolve_time`.
- (storage) Refactor storage backends to use a common interface.

## [0.1.12] - 2025-12-20

### Changed

- (tests) improve temp folder handling.

### Fixes

- (storage/hf_datasets/reader) correct folder existence check in download_datasetdict_from_hub.

## [0.1.11] - 2025-12-19

### Added

- (storage) refactore the bridge to rely on a generic storage mechanism, with 3 backends developped: cgns, hf_datasets and zarr.
- (docs) improve contribution guidelines.

### Changed

- (storage) hf_datasets backend: modify `init_datasetdict_from_disk` implementation for very minimal cache usage.
- (storage) `generator_to_datasetdict` add cache_dir argument and set hf_dataset backend's `generate_datasetdict_to_disk` to use a temporary directory and cache_dir.
- (huggingface bridge) full parallel support in `from_generator`, with optimization of constant leaf detection (no large data communicated between processes).
- (samples/features) add string support to globals.
- (huggingface bridge) correct split_constant tree derivation, add heuristic for number of shards usage in push_to_dict, robustify infer_hf_features_from_value with respect to numpy arrays of strings, modernize update_dataset_card.
- (dependencies) migrate to muscat=2.5.1.
- (types/containers) move `FeatureIdentifier` class from `plaid.types` to `plaid.containers`.
- (features) rename `get_all_mesh_times()` to `get_all_time_values()`.

### Fixes

- (dataset/huggingface_bridge) add optional `warn` parameter to `Dataset.set_infos()` to allow silent replacement of infos; `huggingface_dataset_to_plaid` now uses `warn=False` to prevent unnecessary warnings.
- (types/containers) move `FeatureIdentifier` class from `plaid.types` to `plaid.containers`.
- (features) rename `get_all_mesh_times()` to `get_all_time_values()`.

### Removed

- (storage) remove `plaid_dataset_to_datasetdict` fonction
- (python) remove python 3.10 support for zarr compatibility

## [0.1.10] - 2025-10-29

### Added

- (problem_definition) add train_ and test_split mechanisms and constant_feature support.
- (dataset/problem_definition) add plaid version to infos.
- (sample) add `memory_safe` to save to run pyCGNS save in a subprocess and prevent memory leaks.
- (sample) add `del_feature` method and rename `_add_feature` without leading underscore.
- (docs) explain release process in Contributing page.

### Changed

- (dataset/sample/problem_definition) save and load methods starting with `_` are deprecated.
- (huggingface bridge) restructuration: do not rely on binary blobs anymore, but exploit native arrow types by flattening cgns trees into constant and variable parts (for stationnary and temporal datasets).
- (sample) Restructuring of the Sample class to store a global (tensor of arbitrary order) at a given time step: replaces scalar and time_series. All Sample data are now stored in CGNS trees.

### Fixes

- (meshes) fix `get_field_name`, could overwrite arguments during iteration over times, bases, zones and locations.
- (docs) explain release process in Contributing page.

### Removed

- (sample/features) cgns links and paths, as well as args `mesh_base_name` and `mesh_zone_name`
- (sample) time_series support, now handle directly globals at time steps.

## [0.1.9] - 2025-09-24

### Added

- (problem_definition) add extract_problem_definition_from_identifiers method.
- (dataset) `get_tabular_from_stacked_identifiers` now returns stacked tabular and the cumulated feature dims, to be able to split columns to match features and then to revert the operation.
- (dataset) add option `keep_cgns` to `extract_dataset_from_identifier` to keep CGNS tree structure even if no identifiers need it.
- (`huggingface_bridge.load_hf_dataset_from_hub`) new utility to load datasets from the Hugging Face Hub, supporting both proxy and non-proxy environments.

### Changed

- (`huggingface_bridge.to_plaid_sample`) now accepts hf_dataset[id] directly as input (with pickle loading handled internally).

### Fixes

- (pipelines) fix `ColumnTransformer.inverse_transform` to use appropriate input identifier, and to keep CGNS tree structure when extracting sub-dataset.
- (examples) corrected and improved downloadable examples and the associated documentation notebook.
  - Improved integration with huggingface_bridge.to_plaid_sample.
  - Significantly faster on first retrieval when the dataset is already cached locally.

## [0.1.8] - 2025-09-18

### Added

- (docs) configure `make clean`.
- (problem_definition) add methods using feature identifiers instead of names.
- (imports) add imports of `Sample`, `Dataset` from `plaid` and `plaid.containers` and `ProblemDefinition` from `plaid`.
- (dataset.py) add optional `ids` argument to `from_list_of_samples`.
- (sample) add summarize and check_completeness functions.
- (dataset) add summarize_features and check_feature_completeness functions.
- (Hugging Face bridge) add datasetdict conversion, and simple function for plaid sample init from hf sample.
- (pipelines/plaid_blocks.py) add column transformer inverse_transform.

### Changed

- (examples/docs) update use of deprecated functions.
- Reorder arguments in methods working on fields in `Sample` and `Dataset`, always use keyword arguments when using `add_field`, `get_field` or `del_field`.
- Refactor the `containers/sample.py` module by introducting `SampleScalars` and `SampleMeshes` in `containers/features.py` that handle the scalars and meshes mechanics. Some methods are removed from `Sample`.
- Move to jupytext for notebooks and examples handling (unique source for both).
- Move to Muscat=2.5.0 (for tests and examples support).
- Update repo configuration (actions: rely more on pypi dependencies, action versions).
- Rename types to remove `Type` from name of types: https://github.com/PLAID-lib/plaid/pull/164.
- Refactored method names for improved clarity:
  - `Dataset.from_tabular` → `Dataset.add_features_from_tabular`
  - `Dataset.from_features_identifier` → `Dataset.extract_dataset_from_identifier`
  - `Sample.from_features_identifier` → `Sample.extract_sample_from_identifier`

### Fixes

- (dataset) fix get tabular from dataset of samples containing multidimensional scalars.
- (plaid/examples) fix circular imports.
- (sample/dataset/problem_definition) fix incoherent path argument names in save/load methods -> `path` is now used everywhere.

### Removed

- (envs/packaging) drop python3.9 support and packaging.

## [0.1.7] - 2025-08-14

### Added

- (pipelines/*) add plaid_blocks.py and sklearn_block_wrappers.py: mechanisms to define ML pipeline on plaid datasets, that satisfy the sklearn conventions.
- (split.py) add mmd_subsample_fn to subsample datasets based on tabular input data.
- (CHANGELOG.md) initiale CHANGELOG.
- PLAID benchmarks and source code.
- (cgns_helper.py) add summarize_cgns_tree function.
- add python 3.13 support.
- (constants.py) locate additional constants to this file for clarity.
- (dataset.py, sample.py) initiate get/set feature_identifiers mechanisms.
- (dataset.py) add method `add_to_dir` to iteratively save `Sample` objects to a directory.

### Changed

- Update repo configuration (actions).
- Update README.
- Update documentation (including configuration and replacing data challenges page with PLAID benchmark one).
- (types/*) improve typing factorization.
- (stats.py) improve OnlineStatistics and Stats classes.

## [0.1.6] - 2025-06-19

### Added

- Add code of conduct and security policy.
- Initiate JOSS paper.

### Changed

- Update repo configuration (actions, PiPy packaging, doc generation, pre_commit_hooks).
- Update readme and licence.
- Update documentation.
- Update typing for compatibility down to python 3.9.

## [0.1.5] - 2025-06-05

### Changed

- Update repo configuration (actions, pre_commit_hooks).
- Update readme and contributing.
- Update documentation, including its configuration.
- Enforce ruff formatting.
- Improve coverage to 100%.

## [0.1.4] - 2025-06-01

### Changed

- Update PiPy packaging.

## [0.1.3] - 2025-06-01

### Changed

- Update PiPy packaging.

## [0.1.2] - 2025-06-01

### Added

- Initiated PiPy packaging.

### Changed

- Configure repo (PR templates, actions, readme).
- Update documentation.
- Update environment.
- (dataset.py): replace `Dataset._load_number_of_samples_` with `plaid.get_number_of_samples`.
- (sample.py): enforce snake_case name convention.

## [0.1.1] - 2025-05-29

### Added

- Migration from [GitLab](https://gitlab.com/drti/plaid).

[1.1.0]: https://github.com/PLAID-lib/plaid/compare/1.0.0...1.1.0
[1.0.0]: https://github.com/PLAID-lib/plaid/compare/0.1.15...1.0.0
[0.1.15]: https://github.com/PLAID-lib/plaid/compare/0.1.14...0.1.15
[0.1.14]: https://github.com/PLAID-lib/plaid/compare/0.1.13...0.1.14
[0.1.13]: https://github.com/PLAID-lib/plaid/compare/0.1.12...0.1.13
[0.1.12]: https://github.com/PLAID-lib/plaid/compare/0.1.11...0.1.12
[0.1.11]: https://github.com/PLAID-lib/plaid/compare/0.1.10...0.1.11
[0.1.10]: https://github.com/PLAID-lib/plaid/compare/0.1.9...0.1.10
[0.1.9]: https://github.com/PLAID-lib/plaid/compare/0.1.8...0.1.9
[0.1.8]: https://github.com/PLAID-lib/plaid/compare/0.1.7...0.1.8
[0.1.7]: https://github.com/PLAID-lib/plaid/compare/0.1.6...0.1.7
[0.1.6]: https://github.com/PLAID-lib/plaid/compare/0.1.5...0.1.6
[0.1.5]: https://github.com/PLAID-lib/plaid/compare/0.1.4...0.1.5
[0.1.4]: https://github.com/PLAID-lib/plaid/compare/0.1.3...0.1.4
[0.1.3]: https://github.com/PLAID-lib/plaid/compare/0.1.2...0.1.3
[0.1.2]: https://github.com/PLAID-lib/plaid/compare/0.1.1...0.1.2
[0.1.1]: https://github.com/PLAID-lib/plaid/releases/tag/0.1.1
