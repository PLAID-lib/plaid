---
title: Datasets to regenerate
---

# Datasets to regenerate

Versions of `plaid` before the version following 1.1.0 could write wrong data for some
features, most often without any error. Upgrading `plaid` does not repair these files:
regenerate the dataset from its original source with an up-to-date version.

A dataset that uses none of the features below is not affected. Copying or converting a
damaged dataset, for example with `plaid-tools`, keeps the damage and may remove the
traces that `plaid-check` looks for.

## `cgns`

| Data written by an older version | How it shows up | When to regenerate |
| --- | --- | --- |
| Arrays with 2 or more dimensions in C order, the default of NumPy | No error. The array is transposed: `(2, 3)` is read as `(3, 2)`. | Always, unless the arrays were in Fortran order. |
| Samples read from `zarr` or `hf_datasets`, then saved as `cgns` | No error. Same as above, including the sizes of 2D and 3D structured zones. `plaid-check` warns with `TRANSPOSED_ZONE` for these zones only. | If a sample has an array with 2 or more dimensions, or a 2D or 3D structured zone. |
| Dtypes that CGNS files cannot store (e.g. `bool`, `int16`, `uint8`, `float16`) | No error. The value is read as `None`, or may be corrupted. | Always, after converting the arrays to a supported dtype. |
| Samples built with `Sample.set_trees` with several times | No error. Times are missing, because several files hold the same one. `plaid-check` warns with `DUPLICATED_TIME`. | Always. |

A transposed array cannot be told apart from an array that was meant to have this shape,
so compare a few arrays with their source. `Sample.save_to_dir` writes the same files,
and is affected in the same way.

## `zarr` and `hf_datasets`

### Without a read error

| Data written by an older version | Backends | How it shows up | When to regenerate |
| --- | --- | --- | --- |
| Arrays with the same bytes but different shapes between samples or times, such as zeros of shapes `(2, 3)` and `(3, 2)` | both | The first shape is returned everywhere. | If the shape of a feature varies while its number of bytes does not. |
| Names starting with `Time` anywhere in the path, such as `Global/TimeStep` | both | The feature is missing. `plaid-check` warns with `DROPPED_FEATURES`. | Always, if you need the feature. |
| Features whose dtype changes between the times of a sample | both | All times are returned with a common dtype. | If the dtype matters. The new version refuses such features: use a single dtype. |
| Zones or other nodes that only some samples have | `hf_datasets` | Every sample has all of these nodes, some of them empty. | If your code relies on the nodes of each sample. |

### With a read error

These features raise a `ValueError` when a sample is read, which `plaid-check` reports as
`SAMPLE_CONVERSION_ERROR`. Regenerate the dataset in all cases.

| Data written by an older version | Backends |
| --- | --- |
| Strings that vary with time within a sample | `zarr`; `hf_datasets` only if the string is the same in all samples |
| Arrays with 3 or more dimensions that vary with time within a sample | both |
| Arrays whose leading dimensions change between the times of a sample | both; the new version refuses them |
| Names ending with `_times` | both; the new version refuses them, rename the feature |

Older versions of `plaid` read some of these datasets without an error, but return wrong
values. Strings and arrays with 3 or more dimensions that do not vary with time are
stored correctly.

## All backends

**Duplicated fields.** When a zone had several solution nodes at the same location,
`Sample.add_field` wrote the field to each of them. The values are correct, but
`Sample.get_field` raises `Multiple fields found with name ...`. `plaid-check` warns with
`DUPLICATED_FIELD`, also when the duplicates come from the original CGNS file. There is
no need to regenerate if you read the field by its full path; otherwise, remove the
unwanted copies.

**Problem definitions with a dot in their name.** The text after the last dot was
removed from the file name: `pb_0.5` and `pb_0.7` were both saved as `pb_0.yaml`, and only
the last one remains. Nothing in the dataset tells that a definition was lost. If you used
such names, save the problem definitions again; the samples are not affected.

## Reading new datasets with plaid 1.1.0

Datasets written by an older version are still read, apart from the damaged data above.
The other way round, plaid 1.1.0 would misread some of the data that newer versions store.
`save_to_disk` then adds `format_version: 2` to `infos.yaml`, and plaid 1.1.0 refuses the
dataset with an error that names this field: upgrade `plaid` to read it. All other
datasets have no `format_version`, and plaid 1.1.0 reads them as its own.

The field is added when a dataset has:

| Data | Backends |
| --- | --- |
| Text with characters outside ASCII, such as accents | both `zarr` and `hf_datasets` |
| Nodes that exist without a value in some samples or at some times only, or arrays without a value | both |
| Arrays with 3 or more dimensions that vary with time within a sample | both |
| Strings that vary with time within a sample | `zarr`; `hf_datasets` only if they are the same in all samples |
| Nodes or arrays that only some samples have | `hf_datasets`; `zarr` only for nodes other than arrays that a whole split does not have |
| Empty one-dimensional arrays or empty texts that vary between samples | `zarr` |

`cgns` datasets never have the field: their samples are standard CGNS files.

You never have to set `format_version`: `save_to_disk` and `plaid-tools` compute it from
the written data, and it is kept by `push_to_hub` and `download_from_hub`. If you change
`infos.yaml` yourself, for example after adding a split, keep it. A dataset with a
`format_version` that your version of `plaid` does not know is refused with a request to
upgrade.

## Checking a dataset

```bash
plaid-check /path/to/plaid_dataset
```

`plaid-check` only warns about what it can recognize for sure. The absence of a warning
does not prove that a dataset is intact: also look for the cases above that show no error.
