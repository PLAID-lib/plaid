---
title: Sample
---

# Sample

`Sample` represents one physics simulation. It contains:

- globals: named scalar, string or array values stored in a dedicated CGNS base
- meshes containing:
    - nodes: mesh node coordinates, that can be located:
        - in different bases
        - in different zones in each base
    - fields, arrays that can be located:
        - in different bases
        - in different zones in each base
        - in different locations in each base/zone among: `Vertex`, `EdgeCenter`, `FaceCenter`, or `CellCenter`

Key APIs include:

- Feature accessors: `get_global`, `get_field`, `get_nodes`
- Feature updates: `add_global`, `add_field`, `set_nodes`, and path-based updates with `update_feature_by_path`
- Discovery: `get_global_names`, `get_field_names`

## Time, base and zone defaults

Most mesh/field methods accept optional `time`, `base` and `zone` arguments.
When they are omitted, PLAID resolves them through the sample's default manager:

- `set_default_time`
- `set_default_base`
- `set_default_zone_base`
- `resolve_time`, `resolve_base`, `resolve_zone`

This is useful for concise code on simple single-time, single-base, single-zone
samples, while still allowing explicit selection for more complex CGNS trees.

## Mesh tree operations

Samples store their mesh and field data as CGNS trees indexed by time.  Important
tree-level methods include:

- `init_tree`, `add_tree`, `set_trees`, `get_tree`, `del_tree`
- `init_base`, `get_base`, `get_base_names`, `del_base`
- `init_zone`, `get_zone`, `get_zone_names`, `get_zone_type`, `del_zone`
- `show_tree`

`get_tree(only_mesh=True)` returns a tree where global values and fields are
removed, keeping only the mesh support.

## Geometry, fields and globals

Geometry accessors:

- `get_nodes`, `set_nodes`
- `get_elements`
- `get_nodal_tags`, `get_element_tags`

Field accessors:

- `add_field`, `get_field`, `get_field_names`, `del_field`

`add_field` currently expects a one-dimensional NumPy array.  It checks that the
array length matches the geometrical support for `Vertex` and `CellCenter`
locations.  Integer arrays may be converted to floating-point arrays for CGNS
compatibility.

Global feature accessors:

- `add_global`, `get_global`, `get_global_names`, `del_global`

## Path-based access

For generic workflows, features can be addressed by CGNS-like paths:

```python
value = sample.get_feature_by_path("Base/Zone/VertexFields/pressure")
sample.update_feature_by_path(
    "Base/Zone/VertexFields/pressure",
    new_pressure,
)
```

Path-based updates replace the value stored at an existing CGNS node path.

## Save, load and diagnostics

Samples can be saved as sample directories containing CGNS mesh files:

```python
sample.save_to_dir("sample_000000000", overwrite=True)
sample = Sample.load_from_dir("sample_000000000")
```

`Sample()` creates an empty in-memory sample. Loading from disk is explicit:
use `Sample.load_from_dir(path)` to create a loaded sample, or instantiate an
empty sample and call `sample.load(path)`.

For advanced visualization and post-processing, the PLAID ParaView plugin can
open a complete Sample directory with **Plaid Sample Directory Reader**, or a
serialized Sample JSON file with **Plaid Sample JSON Reader**. The JSON reader
also works with the self-contained plugin without PLAID installed in ParaView.
See [Opening individual Samples in ParaView](serve.md#opening-individual-samples)
for export examples and loading instructions.

Diagnostic helpers include:

- `summarize()` for a detailed textual overview;
- `check_completeness()` for a compact feature-completeness report.

### Saving in a subprocess

`sample.save_to_dir(path, memory_safe=True)` runs pyCGNS in a new Python process for
each time step. Memory leaked by pyCGNS is released when that process ends, and a
crash in it raises `subprocess.CalledProcessError` instead of stopping your program.
You can then save again with `overwrite=True`: the failed call may have left an
incomplete directory.

Its limits:

- it is slower: each time step starts a Python process;
- each time step is first written to a temporary pickle file in the sample directory,
  then loaded by the subprocess, which needs additional disk space and memory;
- it does not retry after a crash;
- it only applies to `Sample.save_to_dir`: `save_to_disk` has no such option, and
  loading always runs in the current process.

See also: [Examples & Tutorials](../examples_tutorials.md) for hands-on examples.
