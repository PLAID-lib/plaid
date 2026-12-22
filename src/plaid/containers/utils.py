"""Utility functions for PLAID containers."""
# %% Imports

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import CGNS.PAT.cgnsutils as CGU
import numpy as np

from ..constants import (
    CGNS_FIELD_LOCATIONS,
)

path_to_location = {f"{loc}Fields": loc for loc in CGNS_FIELD_LOCATIONS}
retrocompatibility = {
    "PointData": "Vertex",
    "CellData": "CellCenter",
    "SurfaceData": "FaceCenter",
}
path_to_location.update(retrocompatibility)


def _check_names(names: str | list[str | None] | None):
    """Check that names do not contain invalid character ``/``.

    Args:
        names (Union[str, list[Optional[str]], None]): The names to check.

    Raises:
        ValueError: If any name contains the invalid character ``/``.
    """
    if names is None:
        names = [None]
    if isinstance(names, str):
        names = [names]
    for name in names:
        if (name is not None) and ("/" in name):
            raise ValueError(
                f"feature_names containing `/` are not allowed, but {name=}, you should first replace any occurrence of `/` with something else, for example: `name.replace('/','__')`"
            )
        if (name is not None) and (len(name) > 32):
            raise ValueError(
                f"CGNS names must be shorter than or equal to 32 characters, but got {name=} with length {len(name)}"
            )


def _read_index(pyTree: list, dim: Sequence[int], order: Literal["C", "F"] = "C"):
    """Read Index Array or Index Range from CGNS.

    Args:
        pyTree (list): CGNS node which has a child Index to read
        dim (Sequence[int]): dimensions of the indexed grid (one per zone index)
        order (str): "F" if the first index varies fastest in the numbering, else "C"

    Returns:
        1-based indices in the flattened grid
    """
    a = _read_index_array(pyTree, dim, order)
    b = _read_index_range(pyTree, dim, order)
    return np.hstack((a, b))


def _read_index_array(
    pyTree: list, dim: Sequence[int] = (), order: Literal["C", "F"] = "C"
):
    """Read Index Array from CGNS.

    Args:
        pyTree (list): CGNS node which has a child of type IndexArray_t to read
        dim (Sequence[int]): dimensions of the indexed grid (one per zone index)
        order (str): see `_read_index`

    Returns:
        indices
    """
    indexArrayPaths = CGU.getPathsByTypeSet(pyTree, ["IndexArray_t"])
    res = []
    for indexArrayPath in indexArrayPaths:
        data = CGU.getNodeByPath(pyTree, indexArrayPath)
        # InwardNormalList is also an IndexArray_t, but holds vectors.
        if data[1] is None or data[0] == "InwardNormalList":
            continue
        # One row per index of a structured zone; a single row is already linear.
        elif len(dim) > 1 and data[1].ndim == 2 and data[1].shape[0] == len(dim):
            res.extend(np.ravel_multi_index(tuple(data[1] - 1), dim, order=order) + 1)
        else:
            res.extend(data[1].ravel())
    return np.array(res, dtype=int).ravel()


def _read_index_range(pyTree: list, dim: Sequence[int], order: Literal["C", "F"] = "C"):
    """Read Index Range from CGNS.

    Args:
        pyTree (list): CGNS node which has a child of type IndexRange_t to read
        dim (Sequence[int]): dimensions of the indexed grid (one per zone index)
        order (str): see `_read_index`

    Returns:
        indices
    """
    indexRangePaths = CGU.getPathsByTypeSet(pyTree, ["IndexRange_t"])
    res = []

    for indexRangePath in indexRangePaths:  # Is it possible there are several ?
        indexRange = CGU.getValueByPath(pyTree, indexRangePath)

        # One (begin, end) pair per index, inclusive at both ends.
        axes = [np.arange(b, e + 1) for b, e in indexRange.reshape((-1, 2))]
        if len(axes) == 1:
            res.extend(axes[0])
        else:  # structured zone
            grid = np.ix_(*[axis - 1 for axis in axes])
            res.extend(np.ravel_multi_index(grid, dim, order=order).ravel() + 1)

    return np.array(res, dtype=int).ravel()


def _read_grid_location(pyTree: list) -> str:
    """Read the grid location of a CGNS node, ``Vertex`` if not specified.

    Args:
        pyTree (list): CGNS node which may have a child of type GridLocation_t

    Returns:
        str: the grid location
    """
    for child in pyTree[2]:
        if child[3] == "GridLocation_t":
            return CGU.getValueAsString(child)
    return "Vertex"


def get_sample_ids(savedir: str | Path) -> list[int]:
    """Return list of sample ids from a dataset on disk.

    Args:
        savedir (Union[str,Path]): The path to the directory where sample files are stored.

    Returns:
        list[int]: List of sample ids.
    """
    savedir = Path(savedir)
    return sorted(
        [int(d.stem.split("_")[-1]) for d in (savedir).glob("sample_*") if d.is_dir()]
    )


def get_number_of_samples(savedir: str | Path) -> int:
    """Return number of samples in a dataset on disk.

    Args:
        savedir (Union[str,Path]): The path to the directory where sample files are stored.

    Returns:
        int: number of samples.
    """
    return len(get_sample_ids(savedir))


def get_feature_details_from_path(path: str) -> dict[str, str]:
    """Retrieve semantic details from a CGNS-style path."""
    split_path = path.split("/")
    feat: dict[str, str] = {}

    # ----------------------
    # Global
    # ----------------------
    if split_path[0] == "Global" or split_path[0] == "Global_times":
        feat["type"] = "global"

        if len(split_path) == 1:
            feat["sub_type"] = "root"

        elif split_path[1] == "Time":
            feat["sub_type"] = "time"
            if len(split_path) == 3:
                feat["name"] = split_path[2]

        else:
            feat["sub_type"] = "scalar"
            feat["name"] = split_path[-1]

        return feat

    # ----------------------
    # CGNS library version
    # ----------------------
    if path == "CGNSLibraryVersion":
        return {
            "type": "cgns",
            "sub_type": "library_version",
        }

    # ----------------------
    # Base / Zone
    # ----------------------
    feat["base"] = split_path[0]

    if len(split_path) == 1:
        feat["type"] = "base"
        return feat

    feat["zone"] = split_path[1]

    if len(split_path) == 2:
        feat["type"] = "zone"
        return feat

    node = split_path[2]

    # ----------------------
    # Grid coordinates
    # ----------------------
    if node == "GridCoordinates" and len(split_path) >= 3 and len(split_path) <= 4:
        feat["type"] = "coordinate"
        feat["sub_type"] = "node"
        if len(split_path) == 4:
            feat["name"] = split_path[3]
        return feat

    # ----------------------
    # Elements
    # ----------------------
    if node.startswith("Elements_") and len(split_path) == 4:
        feat["type"] = "elements"
        feat["element_type"] = node[len("Elements_") :]

        leaf = split_path[3]
        if leaf == "ElementConnectivity":
            feat["sub_type"] = "connectivity"
        elif leaf == "ElementRange":
            feat["sub_type"] = "range"

        return feat

    # ----------------------
    # Boundary conditions
    # ----------------------
    if node == "ZoneBC" and len(split_path) >= 4:
        feat["type"] = "boundary_condition"
        feat["name"] = split_path[3]

        if len(split_path) == 4:
            feat["sub_type"] = "bc"
        elif len(split_path) == 5:
            feat["sub_type"] = split_path[4]  # PointList or GridLocation

        return feat

    # ----------------------
    # Fields (generic location)
    # ----------------------
    # Base_3_3/Zone/VertexFields/RU1:
    if (
        node in path_to_location
        and len(split_path) == 4
        and split_path[3] != "GridLocation"
    ):
        feat["type"] = "field"
        feat["location"] = path_to_location[node]
        feat["name"] = split_path[3]
        feat["name"] = split_path[3]

        return feat
    # ----------------------
    # special case for Integration point fields
    # ----------------------
    # Base_3_3/Zone/cucum1_IntegrationPointFields/cucum1
    if len(split_path) == 4 and split_path[2].endswith("IntegrationPointFields"):
        feat["type"] = "field"
        feat["location"] = "IntegrationPoint"
        feat["name"] = split_path[3]
        return feat

    # ----------------------
    # Fallback
    # ----------------------
    feat["type"] = "other"
    feat["path"] = path
    return feat
