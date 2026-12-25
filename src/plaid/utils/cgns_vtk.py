"""Direct CGNS/VTK conversion functions.

This functions do not require any class of plaid.
Please keep this module free of plaid dependencies to make it usable in
the ParaView plugin without forcing users to install plaid.
"""

import json
import logging
from typing import Any, Literal, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Direct CGNS -> VTK conversion tables.  These maps deliberately use only CGNS
# element numbers and VTK cell numbers so the converter below does not depend on
CGNSNumberToVtkNumber = {
    2: 1,  # NODE     -> VTK_VERTEX
    3: 3,  # BAR_2    -> VTK_LINE
    4: 21,  # BAR_3    -> VTK_QUADRATIC_EDGE
    5: 5,  # TRI_3    -> VTK_TRIANGLE
    6: 22,  # TRI_6    -> VTK_QUADRATIC_TRIANGLE
    7: 9,  # QUAD_4   -> VTK_QUAD
    8: 23,  # QUAD_8   -> VTK_QUADRATIC_QUAD
    9: 28,  # QUAD_9   -> VTK_BIQUADRATIC_QUAD
    10: 10,  # TETRA_4  -> VTK_TETRA
    11: 24,  # TETRA_10 -> VTK_QUADRATIC_TETRA
    12: 14,  # PYRA_5   -> VTK_PYRAMID
    14: 13,  # PENTA_6  -> VTK_WEDGE
    15: 26,  # PENTA_15 -> VTK_QUADRATIC_WEDGE
    16: 32,  # PENTA_18 -> VTK_BIQUADRATIC_QUADRATIC_WEDGE
    17: 12,  # HEXA_8   -> VTK_HEXAHEDRON
    18: 25,  # HEXA_20  -> VTK_QUADRATIC_HEXAHEDRON
    19: 29,  # HEXA_27  -> VTK_TRIQUADRATIC_HEXAHEDRON
    21: 27,  # PYRA_13  -> VTK_QUADRATIC_PYRAMID
}

CGNSNumberOfNodes = {
    2: 1,
    3: 2,
    4: 3,
    5: 3,
    6: 6,
    7: 4,
    8: 8,
    9: 9,
    10: 4,
    11: 10,
    12: 5,
    13: 14,
    14: 6,
    15: 15,
    16: 18,
    17: 8,
    18: 20,
    19: 27,
    21: 13,
}

# CGNS and VTK share the same ordering for the linear and most quadratic cells
# used here.  The entries below cover the higher-order cells for which Muscat's
# CGNS bridge already documents an ordering difference and VTK supports the cell.
CGNSNumberToVtkPermutation = {
    15: [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 9, 10, 11],
    16: [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 9, 10, 11, 15, 16, 17],
    18: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 12, 13, 14, 15],
    19: [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        16,
        17,
        18,
        19,
        12,
        13,
        14,
        15,
        24,
        22,
        21,
        23,
        20,
        25,
        26,
    ],
}

VtkNumberToCGNSNumber = {
    vtkNumber: cgnsNumber for cgnsNumber, vtkNumber in CGNSNumberToVtkNumber.items()
}

PLAID_CGNS_BASE_NAME = "__PLAID_CGNS_BASE_NAME__"
PLAID_CGNS_BASE_DIMENSIONS = "__PLAID_CGNS_BASE_DIMENSIONS__"
PLAID_CGNS_ZONE_NAME = "__PLAID_CGNS_ZONE_NAME__"
PLAID_CGNS_FLOW_NAMES = "__PLAID_CGNS_FLOW_NAMES__"
PLAID_CGNS_ELEMENT_NAMES = "__PLAID_CGNS_ELEMENT_NAMES__"
PLAID_CGNS_METADATA_NAMES = {
    PLAID_CGNS_BASE_NAME,
    PLAID_CGNS_BASE_DIMENSIONS,
    PLAID_CGNS_ZONE_NAME,
    PLAID_CGNS_FLOW_NAMES,
    PLAID_CGNS_ELEMENT_NAMES,
}

CGNSNumberDimension = {
    2: 0,
    3: 1,
    4: 1,
    5: 2,
    6: 2,
    7: 2,
    8: 2,
    9: 2,
    10: 3,
    11: 3,
    12: 3,
    14: 3,
    15: 3,
    16: 3,
    17: 3,
    18: 3,
    19: 3,
    21: 3,
}


def _vtk_cell_to_cgns(cell_type: int, points: np.ndarray) -> tuple[int, np.ndarray]:
    """Convert one VTK cell type and connectivity to CGNS numbering."""
    if cell_type not in VtkNumberToCGNSNumber:
        raise NotImplementedError(
            f"VTK cell type {cell_type} is not supported by direct CGNS conversion"
        )

    cgns_type = VtkNumberToCGNSNumber[cell_type]
    permutation = CGNSNumberToVtkPermutation.get(cgns_type)
    if permutation is not None:
        inverse = np.argsort(np.asarray(permutation, dtype=np.int64))
        points = points[inverse]
    return cgns_type, points


def _vtk_numpy_array(array, numpy_support) -> np.ndarray:
    """Return a VTK data array as a NumPy array, including string arrays."""
    if array.IsA("vtkStringArray"):
        values = [array.GetValue(index) for index in range(array.GetNumberOfValues())]
        # VTK returns bytes for values that are not valid UTF-8, such as one byte of "é".
        if any(isinstance(value, bytes) for value in values):
            values = [v if isinstance(v, bytes) else v.encode("utf-8") for v in values]
        return np.asarray(values)
    return np.asarray(numpy_support.vtk_to_numpy(array))


def _vtk_array_is_binary_tag(array, numberOfTuples: int, numpy_support) -> bool:
    """Return whether a VTK array follows the binary character tag contract."""
    if array is None or array.GetNumberOfComponents() != 1:
        return False
    if array.GetDataTypeAsString() not in ["char", "signed char", "unsigned char"]:
        return False
    values = _vtk_numpy_array(array, numpy_support).ravel(order="C")
    if values.size != numberOfTuples:
        return False
    return bool(np.all((values == 0) | (values == 1)))


def _numpy_to_named_vtk(values: np.ndarray, name: str, numpy_support):
    """Convert an array to a named VTK array.

    Args:
        values: Values to copy.
        name: Name of the VTK array.
        numpy_support: VTK NumPy conversion helpers.

    Returns:
        The VTK array, or None, with a warning, if VTK cannot store the values.
    """
    # VTK reads the bytes of big-endian arrays without swapping them.
    values = values.astype(values.dtype.newbyteorder("="), copy=False)
    try:
        array = numpy_support.numpy_to_vtk(values, deep=True)
    except (AssertionError, TypeError) as error:
        logger.warning(
            f"'{name}' is ignored: VTK cannot store an array of dtype {values.dtype} "
            f"and shape {values.shape} ({error})"
        )
        return None
    array.SetName(name)
    return array


def _vtk_attributes_to_nodes(
    attributes,
    numpy_support,
    numberOfTuples: Optional[int] = None,
) -> list[list]:
    """Convert non-tag VTK data attributes to CGNS DataArray_t nodes."""
    nodes = []
    for index in range(attributes.GetNumberOfArrays()):
        array = attributes.GetArray(index)
        if array is None and numberOfTuples is None:
            # GetArray hides the string arrays used by CGNSTreeToVtk for globals.
            array = attributes.GetAbstractArray(index)
        if array is None:
            continue
        if numberOfTuples is not None and _vtk_array_is_binary_tag(
            array, numberOfTuples, numpy_support
        ):
            continue
        name = array.GetName() or f"Array{index}"
        if name in PLAID_CGNS_METADATA_NAMES:
            continue
        values = _vtk_numpy_array(array, numpy_support)
        if values.dtype.kind == "U":
            # Only one ASCII character per value maps to a CGNS character array.
            if values.dtype != "U1" or not "".join(values).isascii():
                continue
            values = values.astype("|S1")
        elif values.dtype.kind == "S" and values.dtype != "S1":
            continue
        nodes.append([name, values, [], "DataArray_t"])
    return nodes


def _vtk_tag_masks(
    attributes, numberOfTuples: int, numpy_support
) -> list[tuple[str, np.ndarray]]:
    """Return names and masks for binary character arrays in VTK attributes."""
    tags = []
    for index in range(attributes.GetNumberOfArrays()):
        array = attributes.GetArray(index)
        if not _vtk_array_is_binary_tag(array, numberOfTuples, numpy_support):
            continue
        name = array.GetName() or f"Array{index}"
        mask = _vtk_numpy_array(array, numpy_support).ravel(order="C").astype(bool)
        tags.append((name, mask))
    return tags


def _vtk_flow_solution(
    data_object, attributes_name: str, location: str, numpy_support, name=None
):
    """Build a CGNS flow solution node from point or cell data."""
    attributes = getattr(data_object, attributes_name)()
    numberOfTuples = (
        data_object.GetNumberOfPoints()
        if location == "Vertex"
        else data_object.GetNumberOfCells()
    )
    arrays = _vtk_attributes_to_nodes(attributes, numpy_support, numberOfTuples)
    if not arrays:
        return None
    return [
        name or f"{location}Data",
        None,
        [
            ["GridLocation", _cgns_character_value(location), [], "GridLocation_t"],
            *arrays,
        ],
        "FlowSolution_t",
    ]


def _vtk_coordinates(data_object, numpy_support, ensure_3D_points=False) -> list[list]:
    """Convert VTK point coordinates into CGNS coordinate nodes."""
    points = data_object.GetPoints()
    if points is None:
        raise ValueError("VTK data object has no points")
    coordinates = np.asarray(numpy_support.vtk_to_numpy(points.GetData()))
    if coordinates.ndim != 2 or coordinates.shape[1] < 1:
        raise ValueError("VTK points must be a two-dimensional coordinate array")

    coordinate_nodes = []
    names = ("CoordinateX", "CoordinateY")
    if ensure_3D_points:
        names = names + ("CoordinateZ",)
    for index, name in enumerate(names):
        if index < coordinates.shape[1]:
            values = coordinates[:, index]
        else:
            values = np.zeros(coordinates.shape[0], dtype=coordinates.dtype)
        coordinate_nodes.append([name, values, [], "DataArray_t"])
    return coordinate_nodes


def _vtk_uniform_unstructured_elements(data_object, returnCellMapping, elementNames):
    """Convert a uniform fixed-size VTK grid using its bulk connectivity arrays.

    Args:
        data_object: VTK unstructured grid.
        returnCellMapping: Whether to return VTK-to-CGNS IDs and dimensions.
        elementNames: Optional names indexed by the CGNS element type string.

    Returns:
        The same result as the per-cell converter, or None for unsupported or
        mixed layouts so that the original converter can handle them.
    """
    if not hasattr(data_object, "IsA") or not data_object.IsA("vtkUnstructuredGrid"):
        return None
    n_cells = data_object.GetNumberOfCells()
    if not n_cells:
        return None

    try:
        from paraview.vtk.util import numpy_support  # pyright: ignore[reportMissingImports]
    except ImportError:
        from vtkmodules.util import numpy_support

    try:
        cell_types = data_object.GetCellTypes()
    except TypeError:  # before VTK 9.6, as in ParaView 5.11, it needs an argument
        cell_types = data_object.GetCellTypesArray()
    cell_types = numpy_support.vtk_to_numpy(cell_types)
    if not np.all(cell_types == cell_types[0]):
        return None
    cgns_type = VtkNumberToCGNSNumber.get(int(cell_types[0]))
    if cgns_type is None:
        return None
    cells = data_object.GetCells()
    offsets = numpy_support.vtk_to_numpy(cells.GetOffsetsArray())
    nodes_per_cell = CGNSNumberOfNodes[cgns_type]
    if offsets.size != n_cells + 1 or not np.all(np.diff(offsets) == nodes_per_cell):
        return None
    raw_connectivity = numpy_support.vtk_to_numpy(cells.GetConnectivityArray())
    if offsets[0] != 0 or offsets[-1] != raw_connectivity.size:
        return None

    connectivity = raw_connectivity.reshape(n_cells, nodes_per_cell)
    permutation = CGNSNumberToVtkPermutation.get(cgns_type)
    if permutation is not None:
        inverse = np.argsort(np.asarray(permutation, dtype=np.int64))
        connectivity = connectivity[:, inverse]
    connectivity = (connectivity.ravel() + 1).astype(np.int64, copy=False)
    elements = [
        [
            (elementNames or {}).get(str(cgns_type), f"Elements_{cgns_type}"),
            np.asarray([cgns_type], dtype=np.int32),
            [
                [
                    "ElementRange",
                    np.asarray([1, n_cells], dtype=np.int32),
                    [],
                    "IndexRange_t",
                ],
                ["ElementConnectivity", connectivity, [], "DataArray_t"],
            ],
            "Elements_t",
        ]
    ]
    if returnCellMapping:
        return (
            elements,
            np.arange(1, n_cells + 1, dtype=np.int64),
            np.full(n_cells, CGNSNumberDimension[cgns_type], dtype=np.int8),
        )
    return elements


def _vtk_unstructured_elements(
    data_object, returnCellMapping: bool = False, elementNames=None
) -> Any:
    """Convert VTK unstructured cells into CGNS Elements_t nodes.

    Args:
        data_object: VTK unstructured grid.
        returnCellMapping: Whether to return cell IDs and dimensions.
        elementNames: Optional original CGNS element names.

    Returns:
        Elements nodes, optionally with cell ID mapping and dimensions.
    """
    bulk_result = _vtk_uniform_unstructured_elements(
        data_object, returnCellMapping, elementNames
    )
    if bulk_result is not None:
        return bulk_result
    grouped: dict[int, list[tuple[int, np.ndarray]]] = {}
    cellDimensions = np.empty(data_object.GetNumberOfCells(), dtype=np.int8)
    for cell_id in range(data_object.GetNumberOfCells()):
        cell_type = int(data_object.GetCellType(cell_id))
        cell_points = np.asarray(
            [
                data_object.GetCell(cell_id).GetPointId(point_id)
                for point_id in range(data_object.GetCell(cell_id).GetNumberOfPoints())
            ],
            dtype=np.int64,
        )
        cgns_type, cell_points = _vtk_cell_to_cgns(cell_type, cell_points)
        grouped.setdefault(cgns_type, []).append((cell_id, cell_points + 1))
        cellDimensions[cell_id] = CGNSNumberDimension[cgns_type]

    elements = []
    vtkToCgnsCell = np.empty(data_object.GetNumberOfCells(), dtype=np.int64)
    start = 1
    for cgns_type, indexedCells in grouped.items():
        connectivity = np.concatenate([cell for _, cell in indexedCells]).astype(
            np.int64, copy=False
        )
        end = start + len(indexedCells) - 1
        for localIndex, (cellId, _) in enumerate(indexedCells):
            vtkToCgnsCell[cellId] = start + localIndex
        elements.append(
            [
                (elementNames or {}).get(str(cgns_type), f"Elements_{cgns_type}"),
                np.asarray([cgns_type], dtype=np.int32),
                [
                    [
                        "ElementRange",
                        np.asarray([start, end], dtype=np.int32),
                        [],
                        "IndexRange_t",
                    ],
                    [
                        "ElementConnectivity",
                        connectivity,
                        [],
                        "DataArray_t",
                    ],
                ],
                "Elements_t",
            ]
        )
        start = end + 1
    if returnCellMapping:
        return elements, vtkToCgnsCell, cellDimensions
    return elements


def _cgns_character_value(value: str) -> np.ndarray:
    """Encode a CGNS character value as a one-byte NumPy array."""
    return np.asarray(list(value), dtype="|S1")


def _vtk_point_list(values: np.ndarray) -> list:
    """Build a CGNS PointList node from one-based indices."""
    pointList = np.asarray(values, dtype=np.int32).reshape((1, -1))
    return ["PointList", pointList, [], "IndexArray_t"]


def _vtk_bc_node(name: str, cgnsIds: np.ndarray, location: str) -> list:
    """Build a CGNS BC_t node for a point or boundary-cell tag."""
    return [
        name,
        _cgns_character_value("Null"),
        [
            _vtk_point_list(cgnsIds),
            [
                "GridLocation",
                _cgns_character_value(location),
                [],
                "GridLocation_t",
            ],
        ],
        "BC_t",
    ]


def _vtk_zone_subregion_node(
    name: str, cgnsIds: np.ndarray, location: str, topologicalDim: int
) -> list:
    """Build a CGNS ZoneSubRegion_t node for an element tag."""
    return [
        f"{name}_ZSR",
        np.asarray([[1, max(topologicalDim, 1)]], dtype=np.int32),
        [
            _vtk_point_list(cgnsIds),
            [
                "GridLocation",
                _cgns_character_value(location),
                [],
                "GridLocation_t",
            ],
            [
                "FamilyName",
                _cgns_character_value(name),
                [],
                "FamilyName_t",
            ],
        ],
        "ZoneSubRegion_t",
    ]


def _vtk_dataset_tag_nodes(
    data_object,
    numpy_support,
    vtkToCgnsCell: np.ndarray,
    cellDimensions: np.ndarray,
) -> list[list]:
    """Convert VTK binary character arrays into CGNS tag nodes."""
    children = []
    boundaryConditions = []
    pointTagNames = set()
    for name, mask in _vtk_tag_masks(
        data_object.GetPointData(), data_object.GetNumberOfPoints(), numpy_support
    ):
        boundaryConditions.append(
            _vtk_bc_node(name, np.flatnonzero(mask) + 1, "Vertex")
        )
        pointTagNames.add(name)

    topologicalDim = int(cellDimensions.max()) if cellDimensions.size else 0
    for name, mask in _vtk_tag_masks(
        data_object.GetCellData(), data_object.GetNumberOfCells(), numpy_support
    ):
        selected = np.flatnonzero(mask)
        selectedDimensions = cellDimensions[selected]
        cgnsIds = vtkToCgnsCell[selected]
        isBoundary = selected.size > 0 and np.all(
            selectedDimensions == topologicalDim - 1
        )
        if isBoundary and topologicalDim in (2, 3):
            location = "FaceCenter" if topologicalDim == 3 else "EdgeCenter"
            node = _vtk_bc_node(name, cgnsIds, location)
            if name in pointTagNames:
                # Siblings need distinct names; CGNSTreeToVtk reads the family name.
                node[0] = f"{name}_{location}"
                node[2].append(
                    ["FamilyName", _cgns_character_value(name), [], "FamilyName_t"]
                )
            boundaryConditions.append(node)
        else:
            children.append(
                _vtk_zone_subregion_node(name, cgnsIds, "CellCenter", topologicalDim)
            )

    if boundaryConditions:
        children.append(["ZoneBC", None, boundaryConditions, "ZoneBC_t"])
    return children


def _vtk_dataset_to_zone(
    data_object, name: str, numpy_support, ensure_3D_points=False
) -> list:
    """Convert one VTK dataset into a CGNS Zone_t node."""
    coordinates = _vtk_coordinates(
        data_object, numpy_support, ensure_3D_points=ensure_3D_points
    )
    children = [
        [
            "GridCoordinates",
            None,
            coordinates,
            "GridCoordinates_t",
        ]
    ]
    flowNames = _vtk_read_names_metadata(
        data_object, PLAID_CGNS_FLOW_NAMES, numpy_support
    )

    if data_object.IsA("vtkStructuredGrid"):
        dimensions = [0, 0, 0]
        data_object.GetDimensions(dimensions)
        dimensions = np.asarray(dimensions, dtype=np.int32)
        # One [vertices, cells, boundary vertices] row per active axis.
        active = dimensions[dimensions > 1] if np.any(dimensions > 1) else [1]
        zone_size = np.asarray([[n, n - 1, 0] for n in active], dtype=np.int32)
        zone_type = "Structured"
        vtkToCgnsCell = np.arange(1, data_object.GetNumberOfCells() + 1, dtype=np.int64)
        topologicalDim = max(int(np.count_nonzero(dimensions > 1)), 1)
        cellDimensions = np.full(
            data_object.GetNumberOfCells(), topologicalDim, dtype=np.int8
        )
    else:
        zone_size = np.asarray(
            [[data_object.GetNumberOfPoints(), data_object.GetNumberOfCells(), 0]],
            dtype=np.int32,
        )
        zone_type = "Unstructured"
        elements, vtkToCgnsCell, cellDimensions = _vtk_unstructured_elements(
            data_object,
            returnCellMapping=True,
            elementNames=_vtk_read_names_metadata(
                data_object, PLAID_CGNS_ELEMENT_NAMES, numpy_support
            ),
        )
        children.extend(elements)

    children.append(["ZoneType", _cgns_character_value(zone_type), [], "ZoneType_t"])
    point_solution = _vtk_flow_solution(
        data_object, "GetPointData", "Vertex", numpy_support, flowNames.get("Vertex")
    )
    cell_solution = _vtk_flow_solution(
        data_object,
        "GetCellData",
        "CellCenter",
        numpy_support,
        flowNames.get("CellCenter"),
    )
    if point_solution is not None:
        children.append(point_solution)
    if cell_solution is not None:
        if np.any(np.diff(vtkToCgnsCell) < 0):
            # CGNS groups the cells by type: the fields follow their cells.
            cellOrder = np.argsort(vtkToCgnsCell)
            for node in _cgns_children_by_label(cell_solution, "DataArray_t"):
                node[1] = node[1][cellOrder]
        children.append(cell_solution)
    children.extend(
        _vtk_dataset_tag_nodes(
            data_object, numpy_support, vtkToCgnsCell, cellDimensions
        )
    )
    return [name, zone_size, children, "Zone_t"]


def _vtk_add_cgns_grid_metadata(
    data_object,
    baseName: str,
    baseDimensions: np.ndarray,
    zoneName: str,
    numpy_support,
) -> None:
    """Store CGNS hierarchy metadata in reserved VTK field-data arrays."""
    fieldData = data_object.GetFieldData()
    metadata = {
        PLAID_CGNS_BASE_NAME: np.frombuffer(baseName.encode("utf-8"), dtype=np.uint8),
        PLAID_CGNS_BASE_DIMENSIONS: np.asarray(baseDimensions, dtype=np.int32).ravel(
            order="C"
        ),
        PLAID_CGNS_ZONE_NAME: np.frombuffer(zoneName.encode("utf-8"), dtype=np.uint8),
    }
    for name, values in metadata.items():
        if hasattr(fieldData, "GetArray") and fieldData.GetArray(name) is not None:
            fieldData.RemoveArray(name)
        array = numpy_support.numpy_to_vtk(values, deep=True)
        array.SetName(name)
        fieldData.AddArray(array)


def _vtk_write_names_metadata(
    data_object, key: str, names: dict, numpy_support
) -> None:
    """Store unambiguous CGNS node names in a reserved VTK field-data array.

    Args:
        data_object: VTK dataset receiving the metadata.
        key: Reserved field-data array name.
        names: Mapping from location or element type to original CGNS name.
        numpy_support: VTK NumPy conversion helpers.

    Returns:
        None.
    """
    if names:
        values = np.frombuffer(json.dumps(names).encode("utf-8"), dtype=np.uint8)
        array = numpy_support.numpy_to_vtk(values, deep=True)
        array.SetName(key)
        data_object.GetFieldData().AddArray(array)


def _vtk_read_names_metadata(data_object, key: str, numpy_support) -> dict:
    """Read a reserved CGNS name mapping, falling back for metadata-free VTK.

    Args:
        data_object: VTK dataset containing optional metadata.
        key: Reserved field-data array name.
        numpy_support: VTK NumPy conversion helpers.

    Returns:
        Mapping of unambiguous original CGNS names, or an empty mapping.
    """
    array = data_object.GetFieldData().GetArray(key)
    if array is None:
        return {}
    try:
        names = json.loads(bytes(numpy_support.vtk_to_numpy(array)).decode("utf-8"))
    except (ValueError, UnicodeError, TypeError):
        return {}
    if not isinstance(names, dict):
        return {}
    return {key: value for key, value in names.items() if isinstance(value, str)}


def _vtk_cgns_grid_metadata(
    data_object, numpy_support
) -> tuple[str, np.ndarray, str, bool]:
    """Read reserved CGNS hierarchy metadata from a VTK grid.

    Returns:
        The base name, base dimensions, zone name, and whether valid stored base
        dimensions were found.
    """
    fieldData = data_object.GetFieldData()

    def metadataArray(name: str) -> Optional[np.ndarray]:
        array = fieldData.GetArray(name)
        if array is None:
            return None
        return np.asarray(numpy_support.vtk_to_numpy(array)).ravel(order="C")

    baseNameData = metadataArray(PLAID_CGNS_BASE_NAME)
    baseDimensionsData = metadataArray(PLAID_CGNS_BASE_DIMENSIONS)
    zoneNameData = metadataArray(PLAID_CGNS_ZONE_NAME)
    baseName = "Base_2_2"
    if baseNameData is not None:
        baseName = bytes(np.asarray(baseNameData, dtype=np.uint8)).decode(
            "utf-8", errors="replace"
        )
    hasStoredBaseDimensions = False
    baseDimensions = np.asarray([2, 2], dtype=np.int32)
    if baseDimensionsData is not None and baseDimensionsData.size >= 2:
        hasStoredBaseDimensions = True
        baseDimensions = np.asarray(baseDimensionsData[:2], dtype=np.int32)
    zoneName = ""
    if zoneNameData is not None:
        zoneName = bytes(np.asarray(zoneNameData, dtype=np.uint8)).decode(
            "utf-8", errors="replace"
        )
    return baseName, baseDimensions, zoneName, hasStoredBaseDimensions


def _vtk_dataset_blocks(data_object) -> list[tuple[str, object]]:
    """Return named leaf datasets from a VTK data object."""
    if not data_object.IsA("vtkMultiBlockDataSet"):
        return [("Zone", data_object)]

    blocks = []
    for index in range(data_object.GetNumberOfBlocks()):
        block = data_object.GetBlock(index)
        if block is None:
            continue
        name = f"Block_{index}"
        metadata = data_object.GetMetaData(index)
        if metadata is not None and metadata.Has(data_object.NAME()):
            name = metadata.Get(data_object.NAME())
        blocks.extend(
            (f"{name}_{suffix}", leaf) for suffix, leaf in _vtk_dataset_blocks(block)
        )
    return blocks


def VtkToCGNSTree(data_object, ensure_3D_points=False) -> list:
    """Convert VTK datasets to a CGNS tree without an intermediate file.

    Args:
        data_object: VTK dataset or multiblock dataset.
        ensure_3D_points: For metadata-free VTK datasets, if true, retain a third
            coordinate array. Stored CGNS physical dimensions take precedence.

    Returns:
        A pyCGNS-style tree containing geometry, topology, data arrays, and any
        CGNS base metadata stored by :func:`CGNSTreeToVtk`.

    Raises:
        TypeError: If ``data_object`` is not a supported VTK data object.
        ValueError: If a dataset has no points, a multiblock has no datasets, or
            grids with one stored base name disagree on base dimensions.
        NotImplementedError: If a cell type cannot be represented in CGNS.
    """
    try:
        from paraview.vtk.util import numpy_support  # pyright: ignore[reportMissingImports]
    except ImportError:
        from vtkmodules.util import numpy_support

    if not data_object.IsA("vtkDataSet") and not data_object.IsA(
        "vtkMultiBlockDataSet"
    ):
        raise TypeError("VtkToCGNSTree expects a VTK dataset or multiblock dataset")

    datasets = _vtk_dataset_blocks(data_object)
    if not datasets:
        raise ValueError("VTK multiblock dataset contains no data sets")

    groupedBases: dict[str, tuple[np.ndarray, list[list]]] = {}
    for fallbackZoneName, dataset in datasets:
        (
            baseName,
            baseDimensions,
            storedZoneName,
            hasStoredBaseDimensions,
        ) = _vtk_cgns_grid_metadata(dataset, numpy_support)
        zoneName = storedZoneName or fallbackZoneName
        includeThirdCoordinate = ensure_3D_points
        if hasStoredBaseDimensions:
            includeThirdCoordinate = int(baseDimensions[1]) >= 3
        zone = _vtk_dataset_to_zone(
            dataset,
            zoneName,
            numpy_support,
            ensure_3D_points=includeThirdCoordinate,
        )
        if baseName not in groupedBases:
            groupedBases[baseName] = (baseDimensions, [zone])
            continue
        storedDimensions, zones = groupedBases[baseName]
        if not np.array_equal(storedDimensions, baseDimensions):
            raise ValueError(
                f"VTK grids for CGNS base '{baseName}' have inconsistent dimensions"
            )
        zones.append(zone)

    global_children = _vtk_attributes_to_nodes(
        data_object.GetFieldData(), numpy_support
    )

    bases = []
    if global_children:
        bases.append(["Global", None, global_children, "CGNSBase_t"])
    for baseName, (baseDimensions, zones) in groupedBases.items():
        bases.append([baseName, baseDimensions, zones, "CGNSBase_t"])
    return [
        "CGNSTree",
        None,
        bases,
        "CGNSTree_t",
    ]


def _cgns_children_by_label(node: list, label: str) -> list[list]:
    """Return direct children of a CGNS/Python node matching a label."""
    return [child for child in node[2] if len(child) > 3 and child[3] == label]


def _cgns_child_by_name(node: list, name: str) -> Optional[list]:
    """Return a direct child of a CGNS/Python node by name."""
    for child in node[2]:
        if child[0] == name:
            return child
    return None


def _cgns_value_as_string(node: Optional[list]) -> Optional[str]:
    """Decode a CGNS character-array node without using CGNS or Muscat helpers."""
    if node is None or node[1] is None:
        return None
    value = node[1]
    if isinstance(value, str):
        return value
    array = np.asarray(value)
    if array.dtype.kind in ["S", "U"]:
        return (
            b"".join(np.asarray(array, dtype="|S1").ravel(order="F").tolist())
            .decode("ascii", errors="ignore")
            .strip("\x00 ")
        )
    return str(value)


def _import_vtk_for_direct_cgns():
    """Import VTK classes needed by the direct CGNS -> VTK converter."""
    try:  # pragma: no cover
        from paraview.vtk import (  # pyright: ignore[reportMissingImports]
            vtkCellArray,
            vtkMultiBlockDataSet,
            vtkPoints,
            vtkStructuredGrid,
            vtkUnstructuredGrid,
        )
        from paraview.vtk.util import numpy_support  # pyright: ignore[reportMissingImports]
    except ImportError:
        from vtkmodules.util import numpy_support
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import (
            vtkCellArray,
            vtkMultiBlockDataSet,
            vtkStructuredGrid,
            vtkUnstructuredGrid,
        )
    return (
        vtkStructuredGrid,
        vtkUnstructuredGrid,
        vtkPoints,
        vtkCellArray,
        vtkMultiBlockDataSet,
        numpy_support,
    )


def _cgns_structured_vtk_order(sizes: tuple[int, ...]) -> np.ndarray:
    """Return the C-order index of each VTK point or cell of a structured grid."""
    # VTK numbers points and cells with the first index varying fastest.
    return np.arange(np.prod(sizes)).reshape(sizes).ravel(order="F")


def _cgns_zone_points_to_vtk_points(
    zoneNode: list, physicalDim: int, numpy_support, vtkPoints
):
    """Read GridCoordinates_t from one CGNS zone and return vtkPoints plus coordinate shape."""
    gridCoordinatesNodes = _cgns_children_by_label(zoneNode, "GridCoordinates_t")
    if not gridCoordinatesNodes:
        raise ValueError(f"CGNS zone '{zoneNode[0]}' has no GridCoordinates_t child")

    gridCoordinates = gridCoordinatesNodes[0]
    xNode = _cgns_child_by_name(gridCoordinates, "CoordinateX")
    yNode = _cgns_child_by_name(gridCoordinates, "CoordinateY")
    zNode = _cgns_child_by_name(gridCoordinates, "CoordinateZ")
    if xNode is None or xNode[1] is None:
        raise ValueError(f"CGNS zone '{zoneNode[0]}' has no CoordinateX array")

    x = np.asarray(xNode[1])
    y = np.zeros_like(x) if yNode is None or yNode[1] is None else np.asarray(yNode[1])
    z = np.zeros_like(x) if zNode is None or zNode[1] is None else np.asarray(zNode[1])

    pointsArray = np.empty((x.size, 3), dtype=np.float64)
    # Coordinates of shape (ni, nj[, nk]) follow the VTK numbering in Fortran order.
    pointsArray[:, 0] = x.ravel(order="F")
    pointsArray[:, 1] = y.ravel(order="F")
    if physicalDim > 2 or zNode is not None:
        pointsArray[:, 2] = z.ravel(order="F")
    else:
        pointsArray[:, 2] = 0.0

    points = vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(pointsArray, deep=True))
    return points, x.shape


def _cgns_add_numpy_array_to_vtk_attributes(
    attributes, name: str, data: np.ndarray, numberOfTuples: int, numpy_support
) -> bool:
    """Add one numeric CGNS DataArray_t value to VTK attributes if its size is compatible."""
    array = np.asarray(data)
    if array.dtype.kind in ["S", "U", "O"] or numberOfTuples <= 0:
        return False

    flat = np.asarray(array.ravel(order="C"))
    if flat.size % numberOfTuples != 0:
        return False

    numberOfComponents = flat.size // numberOfTuples
    if numberOfComponents > 1:
        flat = flat.reshape((numberOfTuples, numberOfComponents))
    vtkArray = _numpy_to_named_vtk(flat, name, numpy_support)
    if vtkArray is None:
        return False
    if numberOfComponents > 1:
        vtkArray.SetNumberOfComponents(numberOfComponents)
    attributes.AddArray(vtkArray)
    return True


def _cgns_add_flow_solutions_to_vtk(
    zoneNode: list,
    vtkObject,
    numpy_support,
    dimensions: tuple[int, ...] = (),
    order: Literal["C", "F"] = "F",
) -> None:
    """Transfer immediate FlowSolution_t/DataArray_t nodes from a CGNS zone to VTK data arrays.

    For a structured zone, ``dimensions`` holds its vertex sizes and ``order`` is the
    numbering order of its 1D arrays, set by its coordinates.
    """
    numberOfPoints = vtkObject.GetNumberOfPoints()
    numberOfCells = vtkObject.GetNumberOfCells()
    namesByLocation = {}
    countsByLocation = {}
    for flow in _cgns_children_by_label(zoneNode, "FlowSolution_t"):
        gridLocationNode = None
        for child in flow[2]:
            if child[3] == "GridLocation_t":
                gridLocationNode = child
                break
        gridLocation = _cgns_value_as_string(gridLocationNode) or "Vertex"

        if gridLocation == "Vertex":
            attributes = vtkObject.GetPointData()
            numberOfTuples = numberOfPoints
            sizes = dimensions
        elif gridLocation in ["CellCenter", "FaceCenter", "EdgeCenter"]:
            attributes = vtkObject.GetCellData()
            numberOfTuples = numberOfCells
            sizes = tuple(max(size - 1, 1) for size in dimensions)
        else:
            continue

        location = "Vertex" if gridLocation == "Vertex" else "CellCenter"
        countsByLocation[location] = countsByLocation.get(location, 0) + 1
        transferred = False
        for dataNode in _cgns_children_by_label(flow, "DataArray_t"):
            if dataNode[1] is None:
                continue
            data = np.asarray(dataNode[1])
            # Arrays of shape (ni, nj[, nk]) are flattened in C order.
            isGrid = data.ndim > 1 and sizes and data.shape[0] == sizes[0]
            if (isGrid or order == "C") and data.size % numberOfTuples == 0:
                rows = data.reshape((numberOfTuples, -1))
                data = rows[_cgns_structured_vtk_order(sizes)]
            transferred |= _cgns_add_numpy_array_to_vtk_attributes(
                attributes, dataNode[0], data, numberOfTuples, numpy_support
            )
        if transferred:
            namesByLocation[location] = flow[0]

    if hasattr(vtkObject, "GetFieldData"):
        _vtk_write_names_metadata(
            vtkObject,
            PLAID_CGNS_FLOW_NAMES,
            {
                location: name
                for location, name in namesByLocation.items()
                if countsByLocation[location] == 1
            },
            numpy_support,
        )


def _cgns_index_values(
    node: list, dimensions: tuple[int, ...], order: Literal["C", "F"] = "C"
) -> np.ndarray:
    """Read one-based CGNS index arrays and ranges from a node.

    Multidimensional indices are numbered in the given order of the grid.
    """
    values = []
    for child in node[2]:
        if child[1] is None:
            continue
        if child[3] == "IndexArray_t":
            indices = np.asarray(child[1], dtype=np.int64)
            if len(dimensions) > 1 and indices.shape[:-1] == (len(dimensions),):
                indices = (
                    np.ravel_multi_index(tuple(indices - 1), dimensions, order=order)
                    + 1
                )
            values.extend(indices.ravel(order="F"))
        elif child[3] == "IndexRange_t":
            indexRange = np.asarray(child[1], dtype=np.int64)
            if indexRange.ndim == 1 and indexRange.size == 2:
                start, end = indexRange
                step = 1 if end >= start else -1
                values.extend(np.arange(start, end + step, step, dtype=np.int64))
            elif indexRange.ndim == 2 and indexRange.shape[1] == 2:
                axes = []
                for start, end in indexRange:
                    step = 1 if end >= start else -1
                    axes.append(np.arange(start, end + step, step, dtype=np.int64))
                grids = np.meshgrid(*axes, indexing="ij")
                zeroBased = tuple(grid.ravel(order="C") - 1 for grid in grids)
                activeDimensions = tuple(dimensions[: len(zeroBased)])
                linear = np.ravel_multi_index(zeroBased, activeDimensions, order=order)
                values.extend(linear + 1)
    return np.asarray(values, dtype=np.int64)


def _cgns_tag_location(node: list) -> str:
    """Return the CGNS grid location of a tag node."""
    for child in node[2]:
        if child[3] == "GridLocation_t":
            return _cgns_value_as_string(child) or "Vertex"
    return "Vertex"


def _cgns_element_range(elementsNode: list, numberOfCells: int) -> np.ndarray:
    """Return CGNS element numbers for cells contained in an Elements_t node."""
    for child in elementsNode[2]:
        if child[3] == "IndexRange_t" and child[1] is not None:
            values = np.asarray(child[1], dtype=np.int64).ravel(order="C")
            if values.size >= 2:
                return np.arange(values[0], values[1] + 1, dtype=np.int64)
    return np.arange(1, numberOfCells + 1, dtype=np.int64)


def _cgns_first_element(elementsNode: list) -> int:
    """Return the first element number of an Elements_t node, 0 if unknown."""
    for child in elementsNode[2]:
        if child[3] == "IndexRange_t" and child[1] is not None:
            return int(np.ravel(child[1])[0])
    return 0


def _cgns_add_tag_array(attributes, name: str, mask: np.ndarray, numpy_support) -> None:
    """Add or merge a binary signed-character tag array in VTK attributes."""
    existing = attributes.GetArray(name) if hasattr(attributes, "GetArray") else None
    if existing is not None:
        existingMask = np.asarray(numpy_support.vtk_to_numpy(existing)).ravel() != 0
        mask = existingMask | mask
        attributes.RemoveArray(name)
    vtkArray = numpy_support.numpy_to_vtk(np.asarray(mask, dtype=np.int8), deep=True)
    vtkArray.SetName(name)
    attributes.AddArray(vtkArray)


def _cgns_tag_name(node: list) -> str:
    """Return a CGNS tag name, preferring a FamilyName_t child."""
    for child in node[2]:
        if child[3] == "FamilyName_t":
            name = _cgns_value_as_string(child)
            if name:
                return name
    if node[3] == "ZoneSubRegion_t" and node[0].endswith("_ZSR"):
        return node[0][:-4]
    return node[0]


def _cgns_add_tags_to_vtk(
    zoneNode: list,
    vtkObject,
    numpy_support,
    cgnsElementToVtkCell: Optional[dict[int, int]] = None,
    vtkCellDimensions: Optional[np.ndarray] = None,
    dimensions: tuple[int, ...] = (),
    order: Literal["C", "F"] = "F",
) -> None:
    """Transfer CGNS boundary, subregion, and family tags to VTK arrays.

    See ``_cgns_add_flow_solutions_to_vtk`` for ``dimensions`` and ``order``.
    """
    numberOfPoints = vtkObject.GetNumberOfPoints()
    numberOfCells = vtkObject.GetNumberOfCells()
    pointSizes = dimensions or (numberOfPoints,)
    cellSizes = tuple(max(size - 1, 1) for size in dimensions) or (numberOfCells,)
    cellLocations = ["CellCenter", "FaceCenter", "EdgeCenter"]
    if len(dimensions) > 1:
        # Face and edge indices of a structured zone do not number its cells.
        cellLocations = ["CellCenter"]

    if cgnsElementToVtkCell is None:
        cgnsElementToVtkCell = {index + 1: index for index in range(numberOfCells)}
    if vtkCellDimensions is None:
        vtkCellDimensions = np.zeros(numberOfCells, dtype=np.int8)

    tagNames = {"Vertex": set(), "CellCenter": set()}

    def addTagArray(
        location: Literal["Vertex", "CellCenter"], name: str, mask: np.ndarray
    ) -> None:
        attributes = (
            vtkObject.GetPointData()
            if location == "Vertex"
            else vtkObject.GetCellData()
        )
        # Tags of the same name are merged, but never with a field.
        tagName = name
        while tagName not in tagNames[location] and attributes.HasArray(tagName):
            tagName += "_tag"
        if tagName != name:
            logger.warning(
                f"CGNS tag '{name}' has the name of a field: it becomes '{tagName}'"
            )
        tagNames[location].add(tagName)
        _cgns_add_tag_array(attributes, tagName, mask, numpy_support)

    def addTag(node: list) -> None:
        location = _cgns_tag_location(node)
        name = _cgns_tag_name(node)
        if location != "Vertex" and location not in cellLocations:
            return
        sizes = pointSizes if location == "Vertex" else cellSizes
        cgnsIds = _cgns_index_values(node, sizes, order)
        if location == "Vertex":
            mask = np.zeros(numberOfPoints, dtype=bool)
            vtkIds = cgnsIds - 1
            if np.any((vtkIds < 0) | (vtkIds >= numberOfPoints)):
                raise ValueError(f"CGNS point tag '{name}' contains invalid indices")
            mask[vtkIds] = True
            if order == "C":
                mask = mask[_cgns_structured_vtk_order(sizes)]
            addTagArray("Vertex", name, mask)
        else:
            mask = np.zeros(numberOfCells, dtype=bool)
            try:
                vtkIds = np.asarray(
                    [cgnsElementToVtkCell[int(value)] for value in cgnsIds],
                    dtype=np.int64,
                )
            except KeyError as error:
                raise ValueError(
                    f"CGNS cell tag '{name}' contains invalid element number {error.args[0]}"
                ) from error
            mask[vtkIds] = True
            if order == "C":
                mask = mask[_cgns_structured_vtk_order(sizes)]
            addTagArray("CellCenter", name, mask)

    for zoneBC in _cgns_children_by_label(zoneNode, "ZoneBC_t"):
        for boundaryCondition in _cgns_children_by_label(zoneBC, "BC_t"):
            addTag(boundaryCondition)
    for subregion in _cgns_children_by_label(zoneNode, "ZoneSubRegion_t"):
        addTag(subregion)

    topologicalDim = int(vtkCellDimensions.max()) if vtkCellDimensions.size else 0
    topologicalMask = vtkCellDimensions == topologicalDim
    for child in zoneNode[2]:
        if child[3] not in ["FamilyName_t", "AdditionalFamilyName_t"]:
            continue
        name = _cgns_value_as_string(child)
        if name:
            addTagArray("CellCenter", name, topologicalMask)


def _cgns_element_connectivity_node(elementsNode: list) -> Optional[list]:
    """Return the ElementConnectivity child from a CGNS Elements_t node."""
    child = _cgns_child_by_name(elementsNode, "ElementConnectivity")
    if child is not None:
        return child
    for child in elementsNode[2]:
        if child[3] == "DataArray_t" and child[0].endswith("ElementConnectivity"):
            return child
    return None


def _cgns_insert_cells_from_elements_node(
    elementsNode: list,
    cellTypes: list,
    offsets: list,
    connectivity: list,
    cgnsElementToVtkCell: Optional[dict[int, int]] = None,
    vtkCellDimensions: Optional[list[int]] = None,
) -> None:
    """Append VTK cell data and optional CGNS element-number mappings."""
    cgnsElementType = int(np.asarray(elementsNode[1]).ravel()[0])
    connectivityNode = _cgns_element_connectivity_node(elementsNode)
    if connectivityNode is None or connectivityNode[1] is None:
        return
    cgnsConnectivity = np.asarray(connectivityNode[1], dtype=np.int64).ravel(order="C")

    def registerCell(localCgnsType: int) -> None:
        vtkCellIndex = len(cellTypes) - 1
        if vtkCellDimensions is not None:
            vtkCellDimensions.append(CGNSNumberDimension[localCgnsType])
        if cgnsElementToVtkCell is not None:
            localIndex = vtkCellIndex - initialCellCount
            if localIndex < elementNumbers.size:
                cgnsElementToVtkCell[int(elementNumbers[localIndex])] = vtkCellIndex

    initialCellCount = len(cellTypes)
    estimatedCells = 0
    if cgnsElementType == 20:
        cursor = 0
        while cursor < cgnsConnectivity.size:
            localType = int(cgnsConnectivity[cursor])
            if localType not in CGNSNumberOfNodes:
                break
            estimatedCells += 1
            cursor += 1 + CGNSNumberOfNodes[localType]
    elif cgnsElementType in CGNSNumberOfNodes:
        estimatedCells = cgnsConnectivity.size // CGNSNumberOfNodes[cgnsElementType]
    elementNumbers = _cgns_element_range(elementsNode, estimatedCells)

    if cgnsElementType == 20:
        cursor = 0
        while cursor < cgnsConnectivity.size:
            localCgnsType = int(cgnsConnectivity[cursor])
            cursor += 1
            if (
                localCgnsType not in CGNSNumberToVtkNumber
                or localCgnsType not in CGNSNumberOfNodes
            ):
                raise NotImplementedError(
                    f"CGNS element type {localCgnsType} is not supported by direct VTK conversion"
                )
            numberOfNodes = CGNSNumberOfNodes[localCgnsType]
            localConnectivity = cgnsConnectivity[cursor : cursor + numberOfNodes] - 1
            cursor += numberOfNodes
            permutation = CGNSNumberToVtkPermutation.get(localCgnsType)
            if permutation is not None:
                localConnectivity = localConnectivity[permutation]
            cellTypes.append(CGNSNumberToVtkNumber[localCgnsType])
            offsets.append(offsets[-1] + numberOfNodes)
            connectivity.extend(localConnectivity.tolist())
            registerCell(localCgnsType)
        return

    if (
        cgnsElementType not in CGNSNumberToVtkNumber
        or cgnsElementType not in CGNSNumberOfNodes
    ):
        raise NotImplementedError(
            f"CGNS element type {cgnsElementType} is not supported by direct VTK conversion"
        )

    numberOfNodes = CGNSNumberOfNodes[cgnsElementType]
    localConnectivity = cgnsConnectivity.reshape((-1, numberOfNodes)) - 1
    permutation = CGNSNumberToVtkPermutation.get(cgnsElementType)
    if permutation is not None:
        localConnectivity = localConnectivity[:, permutation]

    vtkCellType = CGNSNumberToVtkNumber[cgnsElementType]
    for cellConnectivity in localConnectivity:
        cellTypes.append(vtkCellType)
        offsets.append(offsets[-1] + numberOfNodes)
        connectivity.extend(cellConnectivity.tolist())
        registerCell(cgnsElementType)


def _cgns_structured_zone_to_vtk(zoneNode: list, physicalDim: int):
    """Convert one CGNS structured Zone_t node directly to vtkStructuredGrid."""
    vtkStructuredGrid, _, vtkPoints, _, _, numpy_support = _import_vtk_for_direct_cgns()
    output = vtkStructuredGrid()
    points, coordinateShape = _cgns_zone_points_to_vtk_points(
        zoneNode, physicalDim, numpy_support, vtkPoints
    )
    output.SetPoints(points)
    # The coordinates set the numbering order of the 1D fields and tags of the zone.
    order = "C" if len(coordinateShape) > 1 else "F"

    zsize = np.asarray(zoneNode[1])
    dimensions = [1, 1, 1]
    for i, value in enumerate(np.asarray(zsize[:, 0], dtype=int).ravel()[:3]):
        dimensions[i] = int(value)
    output.SetDimensions(dimensions)
    zoneSizes = tuple(dimensions[: len(zsize)])
    _cgns_add_flow_solutions_to_vtk(zoneNode, output, numpy_support, zoneSizes, order)
    topologicalDim = max(sum(value > 1 for value in dimensions), 1)
    vtkCellDimensions = np.full(
        output.GetNumberOfCells(), topologicalDim, dtype=np.int8
    )
    _cgns_add_tags_to_vtk(
        zoneNode,
        output,
        numpy_support,
        vtkCellDimensions=vtkCellDimensions,
        dimensions=zoneSizes,
        order=order,
    )
    return output


def _cgns_unstructured_zone_to_vtk(zoneNode: list, physicalDim: int):
    """Convert one CGNS unstructured Zone_t node directly to vtkUnstructuredGrid."""
    _, vtkUnstructuredGrid, vtkPoints, vtkCellArray, _, numpy_support = (
        _import_vtk_for_direct_cgns()
    )
    output = vtkUnstructuredGrid()
    points, _ = _cgns_zone_points_to_vtk_points(
        zoneNode, physicalDim, numpy_support, vtkPoints
    )
    output.SetPoints(points)

    cellTypes = []
    offsets = [0]
    connectivity = []
    cgnsElementToVtkCell = {}
    vtkCellDimensions = []
    elementNames = {}
    ambiguousTypes = set()
    # Cell fields follow the element numbers, not the order of the sections.
    for elementsNode in sorted(
        _cgns_children_by_label(zoneNode, "Elements_t"),
        key=_cgns_first_element,
    ):
        elementType = int(np.asarray(elementsNode[1]).ravel()[0])
        if elementType == 20:
            ambiguousTypes.update(elementNames)
        elif elementType in elementNames:
            ambiguousTypes.add(elementType)
        else:
            elementNames[elementType] = elementsNode[0]
        _cgns_insert_cells_from_elements_node(
            elementsNode,
            cellTypes,
            offsets,
            connectivity,
            cgnsElementToVtkCell,
            vtkCellDimensions,
        )

    if cellTypes:
        vtkOffsets = numpy_support.numpy_to_vtkIdTypeArray(
            np.asarray(offsets, dtype=np.int64), deep=True
        )
        vtkConnectivity = numpy_support.numpy_to_vtkIdTypeArray(
            np.asarray(connectivity, dtype=np.int64), deep=True
        )
        cellArray = vtkCellArray()
        cellArray.SetData(vtkOffsets, vtkConnectivity)
        output.SetCells(cellTypes, cellArray)

    # Mixed sections can contribute cells of any type; their names have no
    # one-to-one correspondence with the grouped VTK cell sections.
    if any(
        int(np.asarray(node[1]).ravel()[0]) == 20
        for node in _cgns_children_by_label(zoneNode, "Elements_t")
    ):
        elementNames = {}
    _vtk_write_names_metadata(
        output,
        PLAID_CGNS_ELEMENT_NAMES,
        {
            str(elementType): name
            for elementType, name in elementNames.items()
            if elementType not in ambiguousTypes
        },
        numpy_support,
    )
    _cgns_add_flow_solutions_to_vtk(zoneNode, output, numpy_support)
    _cgns_add_tags_to_vtk(
        zoneNode,
        output,
        numpy_support,
        cgnsElementToVtkCell,
        np.asarray(vtkCellDimensions, dtype=np.int8),
    )
    return output


def CGNSBaseExtractGlobals(baseNode: list) -> dict:
    """Extract global fields from a CGNSBase_t node as a dictionary of name -> numpy array.

    Only DataArray_t nodes are globals: others, such as ``Time``, are ignored.

    Arguments:
        baseNode (list): CGNS ``CGNSBase_t`` node.

    Returns:
        dict: A dictionary mapping field names to numpy arrays.

    """
    globals = {}
    for xNode in baseNode[2]:
        if xNode[3] == "DataArray_t" and xNode[1] is not None:
            globals[xNode[0]] = np.asarray(xNode[1])
    return globals


def CGNSTreeToVtk(treeNode: list) -> Any:
    """Convert a full CGNS tree to VTK objects, one per base, and return either the single base or a multi-block of bases.

    Arguments:
        treeNode (list): CGNS tree as read by cgns_tree_from_json_payload.

    Returns:
        vtkStructuredGrid, vtkUnstructuredGrid, or vtkMultiBlockDataSet: the VTK
        representation of the tree. A single-zone base returns the zone object;
        a multi-zone base returns one block per zone; a multi-base tree returns
        one block per base.
    """
    _, _, _, _, vtkMultiBlockDataSet, numpy_support = _import_vtk_for_direct_cgns()

    bases = _cgns_children_by_label(treeNode, "CGNSBase_t")
    globals: dict[str, Any] = {}

    for baseNode in bases:
        if baseNode[0] == "Global":
            globals.update(CGNSBaseExtractGlobals(baseNode))

    baseVtkObjects = []
    basenames = []
    for baseNode in bases:
        if baseNode[0] == "Global":
            continue
        baseVtkObjects.append(CGNSBaseToVtk(baseNode))
        basenames.append(baseNode[0])

    if len(baseVtkObjects) == 1:
        new_output = baseVtkObjects[0]
    else:
        new_output = vtkMultiBlockDataSet()
        new_output.SetNumberOfBlocks(len(baseVtkObjects))
        for i, (name, baseVtkObject) in enumerate(zip(basenames, baseVtkObjects)):
            new_output.SetBlock(i, baseVtkObject)
            new_output.GetMetaData(i).Set(new_output.NAME(), name)

    # Add field Data on the root object, where VtkToCGNSTree reads the globals
    field_data = new_output.GetFieldData()

    for key, value in globals.items():
        if value.dtype == "|S1" and value.ndim == 1:
            from vtkmodules.vtkCommonCore import vtkStringArray

            labels = vtkStringArray()
            labels.SetName(key)
            labels.SetNumberOfValues(len(value))
            for i, v in enumerate(value):
                labels.SetValue(i, v)
            field_data.AddArray(labels)
            continue

        array = _numpy_to_named_vtk(value, key, numpy_support)
        if array is not None:
            field_data.AddArray(array)

    return new_output


def CGNSBaseToVtk(baseNode: list) -> Any:
    """Convert a CGNSBase_t node directly to a VTK object.

    This function intentionally bypasses Muscat mesh/conversion functions.  It
    reads the CGNS/Python tree node lists directly and creates native VTK data
    objects using only VTK and NumPy.

    Args:
        baseNode (list): CGNS ``CGNSBase_t`` node.

    Returns:
        vtkStructuredGrid, vtkUnstructuredGrid, or vtkMultiBlockDataSet: the VTK
        representation of the base. A single-zone base returns the zone object;
        a multi-zone base returns one block per zone.
    """
    if (
        not isinstance(baseNode, list)
        or len(baseNode) < 4
        or baseNode[3] != "CGNSBase_t"
    ):
        raise ValueError("CGNSBaseToVtk expects a CGNSBase_t node")
    if baseNode[1] is None:
        raise ValueError(f"CGNS base '{baseNode[0]}' has no base dimensionality value")

    baseDims = np.asarray(baseNode[1], dtype=int).ravel()
    physicalDim = int(baseDims[1]) if baseDims.size > 1 else 3
    zones = _cgns_children_by_label(baseNode, "Zone_t")
    if not zones:
        raise ValueError(f"CGNS base '{baseNode[0]}' has no Zone_t children")

    numpy_support = _import_vtk_for_direct_cgns()[-1]
    zoneVtkObjects = []
    for zoneNode in zones:
        zoneType = (
            _cgns_value_as_string(_cgns_child_by_name(zoneNode, "ZoneType"))
            or "Unstructured"
        )
        if zoneType == "Structured":
            zoneVtkObject = _cgns_structured_zone_to_vtk(zoneNode, physicalDim)
        elif zoneType == "Unstructured":
            zoneVtkObject = _cgns_unstructured_zone_to_vtk(zoneNode, physicalDim)
        else:
            raise NotImplementedError(
                f"CGNS ZoneType '{zoneType}' is not supported by direct VTK conversion"
            )
        if hasattr(zoneVtkObject, "GetFieldData"):
            _vtk_add_cgns_grid_metadata(
                zoneVtkObject,
                baseNode[0],
                baseDims,
                zoneNode[0],
                numpy_support,
            )
        zoneVtkObjects.append(zoneVtkObject)

    if len(zoneVtkObjects) == 1:
        return zoneVtkObjects[0]

    _, _, _, _, vtkMultiBlockDataSet, _ = _import_vtk_for_direct_cgns()
    multiBlock = vtkMultiBlockDataSet()
    multiBlock.SetNumberOfBlocks(len(zoneVtkObjects))
    for i, (zoneNode, zoneVtkObject) in enumerate(zip(zones, zoneVtkObjects)):
        multiBlock.SetBlock(i, zoneVtkObject)
        multiBlock.GetMetaData(i).Set(multiBlock.NAME(), zoneNode[0])
    return multiBlock
