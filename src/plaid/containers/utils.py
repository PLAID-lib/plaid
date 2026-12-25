"""Utility functions for PLAID containers."""
# %% Imports

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import CGNS.PAT.cgnskeywords as CGK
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

# Nodes per element, by CGNS element type; 0 for types without a fixed size.
# Read from the names: CGK.ElementTypeNPE is wrong for the last types, e.g. BAR_5.
_ELEMENT_SIZES = np.array(
    [
        1 if name == CGK.NODE_s else int(size) if size.isdigit() else 0
        for name in CGK.ElementType_l
        for size in [name.split("_")[-1]]
    ]
)


def _check_ascii(name: str) -> None:
    """Check that a name only contains ASCII characters, as CGNS requires.

    Args:
        name (str): The name to check.

    Raises:
        ValueError: If the name contains other characters, such as accents.
    """
    if not name.isascii():
        raise ValueError(
            f"CGNS names can only contain ASCII characters, but got {name=}. Rename it, for example without accents (for a node already in a tree: `node[0] = new_name`)."
        )


def _check_lost_name(name: str) -> None:
    """Check that no storage backend loses a name, or fails to read it.

    Args:
        name (str): The name of a CGNS node to check.

    Raises:
        ValueError: If the name is empty, ``.`` or ``..``, starts with a space, or
            contains a backslash or a control character, such as a tab or a newline.
    """
    if (
        name in ("", ".", "..")
        or name.startswith(" ")
        or any(c < " " or c in "\\\x7f" for c in name)
    ):
        raise ValueError(
            "CGNS names cannot be empty, `.` or `..`, start with a space, or contain `\\` "
            f"or control characters (tab, newline, ...), but got {name=}. Rename it (for a "
            "node already in a tree: `node[0] = new_name`)."
        )


def _check_names(names: str | Sequence[str | None] | None):
    """Check that names are valid CGNS names.

    Args:
        names (Union[str, Sequence[Optional[str]], None]): The names to check.

    Raises:
        ValueError: If any name contains ``/`` or characters outside ASCII, is
            longer than 32 characters, or is refused by ``_check_lost_name``.
    """
    if names is None:
        names = [None]
    if isinstance(names, str):
        names = [names]
    for name in names:
        if name is not None:
            _check_ascii(name)
            _check_lost_name(name)
        if (name is not None) and ("/" in name):
            raise ValueError(
                f"feature_names containing `/` are not allowed, but {name=}, you should first replace any occurrence of `/` with something else, for example: `name.replace('/','__')`"
            )
        if (name is not None) and (len(name) > 32):
            raise ValueError(
                f"CGNS names must be shorter than or equal to 32 characters, but got {name=} with length {len(name)}"
            )


def _get_node(tree: list, path: str) -> list:
    """Get the node of a CGNS tree at a path that is known to exist.

    Args:
        tree (list): CGNS node to search
        path (str): path of the node, as listed by pyCGNS from the same tree

    Returns:
        list: the CGNS node
    """
    node = CGU.getNodeByPath(tree, path)
    assert node is not None, f"no CGNS node at path {path!r}"
    return node


def _get_zone_sizes(zone_node: list) -> np.ndarray:
    """Get the sizes of a zone, with one row per index of the zone.

    Args:
        zone_node (list): CGNS node of type Zone_t

    Returns:
        np.ndarray: the numbers of nodes, cells and boundary nodes, as columns
    """
    sizes = np.atleast_2d(zone_node[1])
    return sizes.T if sizes.shape == (3, 1) else sizes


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
    res = []
    for data in pyTree[2]:  # not deeper: a BCDataSet_t has its own index
        # InwardNormalList is also an IndexArray_t, but holds vectors.
        if (
            data[3] != "IndexArray_t"
            or data[1] is None
            or data[0] == "InwardNormalList"
        ):
            continue
        # One row per index of a structured zone; a single row is already linear.
        if len(dim) > 1 and data[1].ndim == 2 and data[1].shape[0] == len(dim):
            res.extend(
                np.ravel_multi_index(tuple(data[1] - 1), dim, order=order).ravel() + 1
            )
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
    res = []

    for node in pyTree[2]:  # Is it possible there are several ?
        if node[3] != "IndexRange_t":
            continue

        # One (begin, end) pair per index, in any order, inclusive at both ends. Numbers
        # start at 1, so an end of 0 means an empty range.
        axes = [
            np.arange(min(begin, end), max(begin, end) + 1 if end else 0)
            for begin, end in node[1].reshape((-1, 2)).tolist()
        ]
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


def _split_mixed_section(
    elem_node: list,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Split a ``MIXED`` section by element type.

    Args:
        elem_node (list): CGNS node of type Elements_t and element type ``MIXED``

    Raises:
        ValueError: If the connectivity is not a valid ``MIXED`` connectivity.

    Returns:
        dict[int, tuple[np.ndarray, np.ndarray]]: for each element type, in order of
        appearance, the 0-based positions of its elements in the section and their
        1-based connectivity, of shape (num_elements, num_nodes_per_element)
    """
    connectivity = CGU.getValueByPath(elem_node, CGK.ElementConnectivity_s)
    if connectivity is None or connectivity.size == 0:
        return {}
    connectivity = connectivity.ravel()
    error = ValueError(
        f"MIXED section {elem_node[0]!r} has an invalid ElementConnectivity or "
        "ElementStartOffset."
    )

    offsets = CGU.getValueByPath(elem_node, CGK.ElementStartOffset_s)
    if offsets is None:
        starts = [0]
        while starts[-1] < connectivity.size:
            elem_type = connectivity[starts[-1]]
            if not 0 <= elem_type < len(_ELEMENT_SIZES):
                raise error
            starts.append(starts[-1] + 1 + int(_ELEMENT_SIZES[elem_type]))
        offsets = np.array(starts)
    offsets = offsets.ravel()
    starts = offsets[:-1]

    if offsets[0] != 0 or offsets[-1] != connectivity.size or np.any(starts < 0):
        raise error
    if np.any(starts >= connectivity.size):
        raise error
    types = connectivity[starts]
    if np.any((types < 0) | (types >= len(_ELEMENT_SIZES))):
        raise error
    sizes = _ELEMENT_SIZES[types]
    if np.any(sizes == 0) or np.any(np.diff(offsets) != sizes + 1):
        raise error

    unique_types, first = np.unique(types, return_index=True)
    sections = {}
    for elem_type in unique_types[np.argsort(first)].tolist():
        positions = np.flatnonzero(types == elem_type)
        columns = np.arange(1, int(_ELEMENT_SIZES[elem_type]) + 1)
        sections[elem_type] = (
            positions,
            connectivity[starts[positions][:, None] + columns],
        )
    return sections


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
