---
title: Datasets from older versions
---

# Datasets from older versions

**Most datasets written with `plaid` 1.1.0 or older are fine: keep using them.** Usual
meshes, fields, scalars and vectors are read correctly, even when they change with time.

Older versions stored a few less common kinds of data wrongly. This page helps you find
out whether your dataset has some. Upgrading `plaid` does not modify your files: it
neither damages nor repairs them.

## Is my dataset concerned?

1. Run the checker:

    ```bash
    plaid-check /path/to/plaid_dataset
    ```

2. Look for your backend below. `plaid-check` cannot see every problem, so also read the
   lines marked "no message".

If nothing matches your data, you have nothing to do.

## `hf_datasets` and `zarr`

| Your dataset has | What happens | `plaid-check` |
| --- | --- | --- |
| A name starting with `Time`, such as `TimeStep` | The data is missing | `DROPPED_FEATURES` |
| Arrays with 3 or more dimensions that change with time | Error when reading | `SAMPLE_CONVERSION_ERROR` |
| Texts that change with time (with `hf_datasets`, only if they are the same in all samples) | Error when reading | `SAMPLE_CONVERSION_ERROR` |
| Matrices whose number of rows changes with time | Error when reading | `SAMPLE_CONVERSION_ERROR` |
| A name ending with `_times` | Error when reading | `SAMPLE_CONVERSION_ERROR` |
| Arrays with the same content but different shapes, such as zeros of shapes `(2, 3)` and `(3, 2)` | They all get the same shape | no message |
| Values whose type changes with time, such as integers then floats | They all get the same type | no message |
| Zones that only some samples have (`hf_datasets` only) | The other samples get them too, empty | no message |

**What to do:** write the dataset again from its source. The last two lines only
matter if your code relies on the exact type, or on the zones of each sample.

### Downloaded from the Hub with `hf_datasets`

If the name of a split starts with the name of another, such as `test` and `test_ood`, your
local copy of `test` may also contain the samples of `test_ood`. `plaid-check` reports
`SPLIT_COUNT_MISMATCH` or `DUPLICATED_DATA`.

**What to do:** download the dataset again. The files on the Hub do
not have this problem.

## `cgns`

This also applies to samples saved with `Sample.save_to_dir`.

| Your dataset has | What happens | `plaid-check` |
| --- | --- | --- |
| Matrices, or arrays with more dimensions, including globals | They are transposed: `(2, 3)` is read as `(3, 2)` | no message |
| 2D or 3D structured zones read from `zarr` or `hf_datasets` | Their sizes are transposed | `TRANSPOSED_ZONE` |
| The same tree added at several times | Some times are missing | `DUPLICATED_TIME` |
| `bool`, `int16`, `uint8` or `float16` values | The value is missing or wrong | `INVALID_DATA_VALUE`, if missing |

**What to do for matrices:** no value is lost, so you can transpose them back after reading:

```python
matrix = sample.get_global("my_matrix").T
```

Compare one matrix with its source first: those in Fortran order, such as the result of
`.T` in NumPy, were stored correctly. Vectors, symmetric matrices and matrices with a
single row or column are not affected.

**What to do for the other lines:** write the dataset again from its source.

## All backends

- **`Multiple fields found with name ...`:** the field was written in several places of the
  zone (`DUPLICATED_FIELD` in `plaid-check`). Its values are correct: read it by its full
  path, or remove the extra copies.
- **Problem definitions with a dot in their name:** `pb_0.5` and `pb_0.7` were both saved as
  `pb_0.yaml`, so only the last one remains. Save them again; the samples are fine.

## With an up-to-date version

All of this is fixed for the datasets that you write now: the data is read back as it was
written, or `plaid` refuses to write it and tells you what to change.

Do not convert or copy a damaged dataset, for example with `plaid-tools`: the damage stays,
and `plaid-check` may no longer see it.

## Reading new datasets with plaid 1.1.0

Most new datasets can also be read with `plaid` 1.1.0 or older. Some cannot, for example
when they have texts with accents, zones or fields that only some samples have, or arrays
with 3 or more dimensions that change with time. `plaid` then adds `format_version: 2` to
`infos.yaml`, and older versions stop with an error that names this field.

**What to do:** upgrade `plaid` where the dataset is read. Never remove `format_version`
yourself: older versions would then read wrong values.
