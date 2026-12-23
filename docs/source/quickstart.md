# :material-rocket-launch-outline:{ .lg .middle } Quickstart

## 1. Using the library

To use the library, the simplest way is to install it from the packages available:

- on conda-forge for Linux, macOS, and Windows:
  ```bash
  conda install -c conda-forge plaid
  ```

- on PyPI for Linux:
  ```bash
  pip install plaid
  ```

  If you manage your project with uv, you can instead run:
  ```bash
  uv add plaid
  ```

  !!! warning "Migrating from `pyplaid`"
      The package was previously published on PyPI as `pyplaid`. During a
      transition period, `pyplaid` is still published as an empty alias that
      only installs `plaid` at the same version. Replace `pyplaid` with `plaid`
      in your requirements.

      If `pyplaid` < 1.1 is already installed, upgrading it with pip removes
      the `plaid` module (`ModuleNotFoundError: No module named 'plaid'`).
      Uninstall it first:
      ```bash
      pip uninstall pyplaid
      pip install plaid
      ```
      or repair an environment where this already happened with:
      ```bash
      pip install --force-reinstall --no-deps plaid
      ```

- on Spack for Linux, macOS, and Windows:
  ```bash
  spack install py-plaid
  ```

!!! note "Installation notes"
    - Conda-forge packages for Linux, macOS, and Windows, as well as the Linux PyPI package, include a bundled pyCGNS dependency. Non-Linux PyPI installations require a separate pyCGNS installation and are untested.
    - A Spack package recipe is available for Linux, macOS, and Windows, but has only been tested on Linux.
    - On Apple Silicon, users can force an `osx-64` conda environment with `CONDA_SUBDIR=osx-64` to install the existing macOS-64 builds under Rosetta.
    - On Windows, writing CGNS files occasionally crashes Python, see [below](#known-issue-on-windows).

### Known issue on Windows

Writing CGNS files occasionally stops the Python process with
`Windows fatal exception: access violation` (exit code `0xC0000005`), without a
Python exception. We have seen it with pyCGNS 6.3.5, inside `CGNS.MAP.save`. The
likely cause is a bug in that function, which reads memory it has already freed,
but the link is not proven. The same code usually works when run again.

It can happen in `Sample.save_to_dir`, and so in `save_to_disk` with the `cgns`
backend. The `zarr` and `hf_datasets` backends do not write CGNS files.

After such a crash:

- **Dataset:** run `save_to_disk` again with `overwrite=True`. An incomplete new
  dataset has no `infos.yaml`, so `init_from_disk` refuses it. A dataset that was
  being overwritten is still intact.
- **Dataset written with `num_proc > 1`:** only a worker process crashes, and
  `save_to_disk` raises a `RuntimeError`. An incomplete new dataset is removed. Run it
  again as above.
- **Sample:** call `save_to_dir` again with `overwrite=True`. Do not use what a new
  sample directory contains: it may load without error but miss time steps. A
  sample that was being overwritten is still intact.
- **Leftovers:** a crash while overwriting leaves the partial copy in a hidden
  directory next to the target, named `.<name>-...` for a dataset and `.<name>_...`
  for a sample. Delete that directory once the target is written again.

To get a Python exception instead of a crash when saving a sample, use
[`memory_safe=True`](concepts/sample.md#saving-in-a-subprocess).

PLAID's CI runs on Windows too. It runs a test that crashes this way again, at most
twice, so a green CI does not mean that the crash is gone.



## 2. Core concepts

The main classes of `plaid` are `Sample`, `ProblemDefinition` and `Infos`. There is no public top-level dataset container class. Datasets are accessed through backend-specific collections and `Converter` objects, so users typically materialize individual `Sample` objects only when needed instead of loading a whole dataset as one in-memory PLAID object.

The main use case is efficient, backend-agnostic access to heterogeneous PLAID samples in ML pipelines. The reading API is therefore centered on backend datasets and converters:

```python
from plaid.storage import init_from_disk

datasetdict, converterdict = init_from_disk(local_folder)

dataset = datasetdict[split]
converter = converterdict[split]

for i in range(len(dataset)):
    plaid_sample = converter.to_plaid(dataset, i)
```

Sample features can then be retrieved as follows:

```python
from plaid.storage import load_problem_definitions_from_disk

pb_defs = load_problem_definitions_from_disk(local_folder)
pb_def = pb_defs["my_pb_def"]

plaid_sample = ... # see above to instantiate a plaid sample

for t in plaid_sample.get_all_time_values():
    for path in pb_def.input_features:
        feature = plaid_sample.get_feature_by_path(path=path, time=t)
        ...
    for path in pb_def.output_features:
        feature = plaid_sample.get_feature_by_path(path=path, time=t)
        ...
```

These instructions are valid regardless of the storage backend or the heterogeneity of the data.

The package also ships three command-line tools:

```bash
plaid-check /path/to/plaid_dataset
plaid-serve --dataset /path/to/plaid_dataset
plaid-viewer --datasets-root /path/to/datasets
```

These concepts are described in more detail in [Concepts](concepts.md), including efficient dataset generation and writing.

## 3. Going further

Explore [Examples & Tutorials](examples_tutorials.md) for practical use cases and advanced techniques.

The [API Reference](api/index.md) provides detailed information on all available classes and methods.
