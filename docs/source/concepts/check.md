---
title: Dataset check
---

# Dataset check

`plaid-check` validates the integrity of a local PLAID dataset.

It checks:

- required on-disk files and directories;
- `infos.yaml`, metadata and split sample counts;
- missing chunks of `zarr` datasets, and missing mesh files of `cgns` ones;
- sample conversion through the declared storage backend;
- invalid numeric values such as `None`, empty arrays, `NaN` and `Inf`, in globals,
  coordinates and fields at every time;
- globals whose number of dimensions changes between samples (their sizes may vary);
- duplicated samples;
- optional `problem_definitions/` feature names, splits and indices, and samples without
  a feature of the problem: input features must be present in `train_split` and
  `test_split`, output features must be present in `train_split`, and output features
  declared in `test_split` may be intentionally missing; outputs present in a test split
  are still validated.

## Basic usage

```bash
plaid-check /path/to/plaid_dataset
```

A valid dataset prints an `[OK]` line and returns exit code `0`.

## Options

Check only selected splits:

```bash
plaid-check /path/to/plaid_dataset --split train --split test
```

Check only selected problem definitions:

```bash
plaid-check /path/to/plaid_dataset --problem-definition regression_500
```

Emit a machine-readable report:

```bash
plaid-check /path/to/plaid_dataset --json
```

Make warnings fail the command:

```bash
plaid-check /path/to/plaid_dataset --strict
```

## Report format

Messages are reported with a severity, a stable code, a location and a short
description.  Errors return exit code `1`; warnings return exit code `2` only in
strict mode.

## Validation notes

!!! note "Dataset validation behavior"
    - For CGNS datasets, only `infos.yaml` and `data/` are required at the root.
    - For other backends, metadata files and `constants/` are checked as well.
    - Without `--problem-definition`, all discovered problem definitions are checked.
    - Train and test roles come from each problem definition's `train_split` and
      `test_split` declarations, not from split names. A split or sample may belong to
      several problem definitions and is checked according to each declaration.
    - Missing output features in samples declared in `test_split` are accepted, including
      with `--strict`, so public benchmarks can hide their test outputs. Input features
      and any output features present on a test split remain checked.
    - An invalid global or coordinate that keeps the same value over time is reported
      once, with all its times.
    - `TRANSPOSED_ZONE` only recognizes a transposed zone size. Fields or coordinates
      transposed by an older version are not detected when the zone size is right.
    - Missing `zarr` chunks are only detected in datasets whose arrays have the
      attribute `plaid_all_chunks`. Older versions of PLAID did not write the chunks
      full of zeros, so a missing chunk may be normal there. Reading an array that has
      this attribute also fails if a chunk it needs is missing.
    - A `cgns` sample without `meshes/` directory gives a warning (`MISSING_MESH`): it is
      either empty or damaged. A `cgns` sample that only lost its last time steps is not
      detected.
    - In JSON mode, progress bars are disabled to keep the output parseable.
