"""Tests for direct CGNS-to-VTK conversion helpers."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from plaid.utils import cgns_vtk
from plaid.utils.cgns_helper import compare_cgns_trees
from plaid.utils.cgns_json import cgns_tree_from_json_payload, cgns_tree_to_json_payload


class _FakeVtkArray:
    def __init__(self, data):
        self.data = np.asarray(data)
        self.name = None
        self.number_of_components = None

    def SetName(self, name):
        self.name = name

    def SetNumberOfComponents(self, number_of_components):
        self.number_of_components = number_of_components


class _FakeAttributes:
    def __init__(self):
        self.arrays = []

    def AddArray(self, array):
        self.arrays.append(array)


class _FakeFieldData(_FakeAttributes):
    pass


class _FakePoints:
    def __init__(self):
        self.data = None

    def SetData(self, data):
        self.data = data


class _FakeCellArray:
    def __init__(self):
        self.offsets = None
        self.connectivity = None

    def SetData(self, offsets, connectivity):
        self.offsets = offsets
        self.connectivity = connectivity


class _FakeMetadata:
    def __init__(self):
        self.values = {}

    def Set(self, key, value):
        self.values[key] = value


class _FakeVtkObject:
    def __init__(self):
        self.points = None
        self.dimensions = None
        self.cell_types = None
        self.cell_array = None
        self.point_data = _FakeAttributes()
        self.cell_data = _FakeAttributes()
        self.field_data = _FakeFieldData()

    def SetPoints(self, points):
        self.points = points

    def SetDimensions(self, dimensions):
        self.dimensions = dimensions

    def SetCells(self, cell_types, cell_array):
        self.cell_types = cell_types
        self.cell_array = cell_array

    def GetNumberOfPoints(self):
        if self.points is None:
            return 0
        return len(self.points.data.data)

    def GetNumberOfCells(self):
        return 0 if self.cell_types is None else len(self.cell_types)

    def GetPointData(self):
        return self.point_data

    def GetCellData(self):
        return self.cell_data

    def GetFieldData(self):
        return self.field_data


class _FakeMultiBlock:
    @staticmethod
    def NAME():
        return "name"

    def __init__(self):
        self.blocks = []
        self.metadata = []
        self.field_data = _FakeFieldData()

    def GetFieldData(self):
        return self.field_data

    def SetNumberOfBlocks(self, number_of_blocks):
        self.blocks = [None] * number_of_blocks
        self.metadata = [_FakeMetadata() for _ in range(number_of_blocks)]

    def SetBlock(self, index, block):
        self.blocks[index] = block

    def GetMetaData(self, index):
        return self.metadata[index]


class _FakeNumpySupport:
    @staticmethod
    def numpy_to_vtk(data, deep=False):
        _ = deep
        return _FakeVtkArray(data)

    @staticmethod
    def numpy_to_vtkIdTypeArray(data, deep=False):
        _ = deep
        return _FakeVtkArray(data)


class _FakeStringArray:
    def __init__(self):
        self.name = None
        self.values = []

    def SetName(self, name):
        self.name = name

    def SetNumberOfValues(self, number_of_values):
        self.values = [None] * number_of_values

    def SetValue(self, *args):
        if len(args) == 1:
            self.values.append(args[0])
            return
        index, value = args
        self.values[index] = value


def _patch_fake_vtk_import(monkeypatch):
    monkeypatch.setattr(
        cgns_vtk,
        "_import_vtk_for_direct_cgns",
        lambda: (
            _FakeVtkObject,
            _FakeVtkObject,
            _FakePoints,
            _FakeCellArray,
            _FakeMultiBlock,
            _FakeNumpySupport,
        ),
    )


def _node(name, value, children=None, label="DataArray_t"):
    return [name, value, children or [], label]


def test_cgns_child_helpers_find_children_by_label_and_name():
    parent = _node(
        "Parent",
        None,
        [
            _node("Grid", None, label="GridCoordinates_t"),
            _node("Flow", None, label="FlowSolution_t"),
        ],
        label="Zone_t",
    )

    assert cgns_vtk._cgns_children_by_label(parent, "FlowSolution_t") == [parent[2][1]]
    assert cgns_vtk._cgns_child_by_name(parent, "Grid") == parent[2][0]
    assert cgns_vtk._cgns_child_by_name(parent, "Missing") is None


def test_vtk_cell_conversion_validates_types_and_permutates_points():
    points = np.arange(15)
    cgns_type, converted = cgns_vtk._vtk_cell_to_cgns(26, points)
    assert cgns_type == 15
    np.testing.assert_array_equal(
        converted, points[np.argsort(cgns_vtk.CGNSNumberToVtkPermutation[15])]
    )
    with pytest.raises(NotImplementedError, match="999"):
        cgns_vtk._vtk_cell_to_cgns(999, points)


def test_vtk_string_arrays_and_binary_tag_contract():
    class StringArray:
        def IsA(self, name):
            return name == "vtkStringArray"

        def GetNumberOfValues(self):
            return 2

        def GetValue(self, index):
            return ("left", "right")[index]

    assert cgns_vtk._vtk_numpy_array(StringArray(), None).tolist() == ["left", "right"]

    class TagArray:
        def __init__(self, data, components=1, data_type="unsigned char"):
            self.data = np.asarray(data)
            self.components = components
            self.data_type = data_type

        def GetNumberOfComponents(self):
            return self.components

        def GetDataTypeAsString(self):
            return self.data_type

        def IsA(self, name):  # noqa: ARG002
            return False

    support = SimpleNamespace(vtk_to_numpy=lambda array: array.data)
    assert not cgns_vtk._vtk_array_is_binary_tag(None, 2, support)
    assert not cgns_vtk._vtk_array_is_binary_tag(TagArray([0], 2), 1, support)
    assert not cgns_vtk._vtk_array_is_binary_tag(
        TagArray([0], data_type="int"), 1, support
    )
    assert not cgns_vtk._vtk_array_is_binary_tag(TagArray([0]), 2, support)
    assert not cgns_vtk._vtk_array_is_binary_tag(TagArray([2]), 1, support)


def test_vtk_attributes_to_nodes_skips_texts_that_are_not_utf8():
    """Such a value has no CGNS equivalent when it is longer than one byte."""
    vtk = pytest.importorskip("vtk")
    from vtk.util import numpy_support

    array = vtk.vtkStringArray()
    array.SetName("text")
    array.InsertNextValue(b"\xe9t\xe9")
    data = vtk.vtkFieldData()
    data.AddArray(array)

    assert cgns_vtk._vtk_attributes_to_nodes(data, numpy_support) == []


def test_vtk_attributes_to_nodes_skips_missing_tags_and_metadata():
    class Array:
        def __init__(self, name, data):
            self.name = name
            self.data = np.asarray(data)

        def GetName(self):
            return self.name

        def IsA(self, name):  # noqa: ARG002
            return False

        def GetNumberOfComponents(self):
            return 1

        def GetDataTypeAsString(self):
            return "unsigned char" if self.data.dtype.kind in "iu" else "double"

    class Attributes:
        arrays = [
            None,
            Array(None, [3.0]),
            Array(cgns_vtk.PLAID_CGNS_ZONE_NAME, [4.0]),
            Array("Tag", [0, 1]),
        ]

        def GetNumberOfArrays(self):
            return len(self.arrays)

        def GetArray(self, index):
            return self.arrays[index]

    support = SimpleNamespace(vtk_to_numpy=lambda array: array.data)
    nodes = cgns_vtk._vtk_attributes_to_nodes(Attributes(), support, 2)
    assert [node[0] for node in nodes] == ["Array1"]


def test_vtk_coordinates_validates_and_pads_dimensions():
    support = SimpleNamespace(vtk_to_numpy=np.asarray)
    with pytest.raises(ValueError, match="no points"):
        cgns_vtk._vtk_coordinates(SimpleNamespace(GetPoints=lambda: None), support)
    bad_points = SimpleNamespace(GetData=lambda: np.ones(3))
    with pytest.raises(ValueError, match="two-dimensional"):
        cgns_vtk._vtk_coordinates(
            SimpleNamespace(GetPoints=lambda: bad_points), support
        )
    point_data = SimpleNamespace(GetData=lambda: np.ones((2, 1)))
    nodes = cgns_vtk._vtk_coordinates(
        SimpleNamespace(GetPoints=lambda: point_data), support, True
    )
    assert [node[0] for node in nodes] == ["CoordinateX", "CoordinateY", "CoordinateZ"]
    np.testing.assert_array_equal(nodes[1][1], [0.0, 0.0])


def test_vtk_uniform_elements_returns_none_for_non_grid_and_empty_grid():
    assert cgns_vtk._vtk_uniform_unstructured_elements(object(), False, None) is None

    class Grid:
        def IsA(self, name):
            return name == "vtkUnstructuredGrid"

        def GetNumberOfCells(self):
            return 0

    assert cgns_vtk._vtk_uniform_unstructured_elements(Grid(), False, None) is None


def test_vtk_uniform_elements_falls_back_for_unsupported_layouts(monkeypatch):
    support = SimpleNamespace(vtk_to_numpy=np.array)
    util = ModuleType("vtkmodules.util")
    util.numpy_support = support
    monkeypatch.setitem(sys.modules, "vtkmodules", ModuleType("vtkmodules"))
    monkeypatch.setitem(sys.modules, "vtkmodules.util", util)
    monkeypatch.setitem(sys.modules, "vtkmodules.util.numpy_support", support)
    monkeypatch.delitem(sys.modules, "paraview", raising=False)
    monkeypatch.delitem(sys.modules, "paraview.vtk", raising=False)

    class Cells:
        def __init__(self, offsets, connectivity):
            self.offsets = offsets
            self.connectivity = connectivity

        def GetOffsetsArray(self):
            return self.offsets

        def GetConnectivityArray(self):
            return self.connectivity

    class Grid:
        def __init__(self, types, offsets, connectivity):
            self.types = types
            self.cells = Cells(offsets, connectivity)

        def IsA(self, name):
            return name == "vtkUnstructuredGrid"

        def GetNumberOfCells(self):
            return len(self.types)

        def GetCellTypes(self):
            return self.types

        def GetCells(self):
            return self.cells

    assert (
        cgns_vtk._vtk_uniform_unstructured_elements(
            Grid([5, 9], [0, 3, 7], [0, 1, 2, 3, 4, 5, 6]), False, None
        )
        is None
    )
    assert (
        cgns_vtk._vtk_uniform_unstructured_elements(
            Grid([99], [0, 1], [0]), False, None
        )
        is None
    )
    assert (
        cgns_vtk._vtk_uniform_unstructured_elements(
            Grid([5], [0, 4], [0, 1, 2, 3]), False, None
        )
        is None
    )
    assert (
        cgns_vtk._vtk_uniform_unstructured_elements(
            Grid([5], [1, 4], [0, 1, 2]), False, None
        )
        is None
    )


def test_vtk_uniform_elements_permutates_and_returns_mapping(monkeypatch):
    support = SimpleNamespace(vtk_to_numpy=np.asarray)
    util = ModuleType("vtkmodules.util")
    util.numpy_support = support
    monkeypatch.setitem(sys.modules, "vtkmodules", ModuleType("vtkmodules"))
    monkeypatch.setitem(sys.modules, "vtkmodules.util", util)
    monkeypatch.setitem(sys.modules, "vtkmodules.util.numpy_support", support)
    monkeypatch.delitem(sys.modules, "paraview", raising=False)
    monkeypatch.delitem(sys.modules, "paraview.vtk", raising=False)

    class Cells:
        def GetOffsetsArray(self):
            return [0, 15]

        def GetConnectivityArray(self):
            return np.arange(15)

    class Grid:
        def IsA(self, name):
            return name == "vtkUnstructuredGrid"

        def GetNumberOfCells(self):
            return 1

        def GetCellTypes(self, types):  # noqa: ARG002 (as before VTK 9.6)
            raise AssertionError

        def GetCellTypesArray(self):
            return [26]

        def GetCells(self):
            return Cells()

    elements, cell_ids, dimensions = cgns_vtk._vtk_uniform_unstructured_elements(
        Grid(), True, {"15": "Penta15"}
    )
    assert elements[0][0] == "Penta15"
    np.testing.assert_array_equal(
        elements[0][2][1][1],
        (np.arange(15)[np.argsort(cgns_vtk.CGNSNumberToVtkPermutation[15])] + 1),
    )
    np.testing.assert_array_equal(cell_ids, [1])
    np.testing.assert_array_equal(dimensions, [3])
    elements_only = cgns_vtk._vtk_uniform_unstructured_elements(
        Grid(), False, {"15": "Penta15"}
    )
    assert elements_only[0][0] == "Penta15"


def test_cgns_value_as_string_decodes_supported_values():
    chars = np.array(list("Vertex\x00"), dtype="U1")

    assert cgns_vtk._cgns_value_as_string(None) is None
    assert (
        cgns_vtk._cgns_value_as_string(_node("Location", "CellCenter")) == "CellCenter"
    )
    assert cgns_vtk._cgns_value_as_string(_node("Location", chars)) == "Vertex"
    assert cgns_vtk._cgns_value_as_string(_node("Number", 3)) == "3"


def test_cgns_add_numpy_array_to_vtk_attributes_adds_scalar_and_vector_arrays():
    attributes = _FakeAttributes()

    assert cgns_vtk._cgns_add_numpy_array_to_vtk_attributes(
        attributes,
        "scalar",
        np.array([1.0, 2.0]),
        2,
        _FakeNumpySupport,
    )
    assert cgns_vtk._cgns_add_numpy_array_to_vtk_attributes(
        attributes,
        "vector",
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        2,
        _FakeNumpySupport,
    )
    assert [array.name for array in attributes.arrays] == ["scalar", "vector"]
    assert attributes.arrays[1].number_of_components == 2


@pytest.mark.parametrize(
    ("data", "number_of_tuples"),
    [(np.array(["a", "b"]), 2), (np.array([1, 2, 3]), 2), (np.array([1]), 0)],
)
def test_cgns_add_numpy_array_to_vtk_attributes_rejects_incompatible_arrays(
    data,
    number_of_tuples,
):
    attributes = _FakeAttributes()

    added = cgns_vtk._cgns_add_numpy_array_to_vtk_attributes(
        attributes,
        "bad",
        data,
        number_of_tuples,
        _FakeNumpySupport,
    )

    assert not added
    assert attributes.arrays == []


def test_cgns_insert_cells_from_elements_node_adds_linear_cells():
    elements = _node(
        "Triangles",
        np.array([5]),
        [_node("ElementConnectivity", np.array([1, 2, 3, 4, 5, 6]))],
        label="Elements_t",
    )
    cell_types = []
    offsets = [0]
    connectivity = []

    cgns_vtk._cgns_insert_cells_from_elements_node(
        elements,
        cell_types,
        offsets,
        connectivity,
    )

    assert cell_types == [5, 5]
    assert offsets == [0, 3, 6]
    assert connectivity == [0, 1, 2, 3, 4, 5]


def test_cgns_insert_cells_from_elements_node_supports_mixed_cells():
    elements = _node(
        "Mixed",
        np.array([20]),
        [_node("ElementConnectivity", np.array([3, 1, 2, 5, 3, 4, 5]))],
        label="Elements_t",
    )
    cell_types = []
    offsets = [0]
    connectivity = []

    cgns_vtk._cgns_insert_cells_from_elements_node(
        elements,
        cell_types,
        offsets,
        connectivity,
    )

    assert cell_types == [3, 5]
    assert offsets == [0, 2, 5]
    assert connectivity == [0, 1, 2, 3, 4]


def test_cgns_insert_cells_from_elements_node_applies_vtk_permutation():
    elements = _node(
        "Penta15",
        np.array([15]),
        [_node("ElementConnectivity", np.arange(1, 16))],
        label="Elements_t",
    )
    connectivity = []

    cgns_vtk._cgns_insert_cells_from_elements_node(elements, [], [0], connectivity)

    assert connectivity == [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 9, 10, 11]


def test_cgns_insert_cells_from_elements_node_raises_for_unknown_type():
    elements = _node(
        "Unknown",
        np.array([99]),
        [_node("ElementConnectivity", np.array([1]))],
        label="Elements_t",
    )

    with pytest.raises(NotImplementedError, match="99"):
        cgns_vtk._cgns_insert_cells_from_elements_node(elements, [], [0], [])


def test_cgns_insert_cells_from_elements_node_uses_fallback_connectivity_name():
    elements = _node(
        "Triangles",
        np.array([5]),
        [_node("TrianglesElementConnectivity", np.array([1, 2, 3]))],
        label="Elements_t",
    )
    cell_types = []
    offsets = [0]
    connectivity = []

    cgns_vtk._cgns_insert_cells_from_elements_node(
        elements,
        cell_types,
        offsets,
        connectivity,
    )

    assert cell_types == [5]
    assert offsets == [0, 3]
    assert connectivity == [0, 1, 2]


def test_cgns_insert_cells_from_elements_node_ignores_missing_connectivity():
    cell_types = []
    offsets = [0]
    connectivity = []

    cgns_vtk._cgns_insert_cells_from_elements_node(
        _node("NoConnectivity", np.array([5]), [], label="Elements_t"),
        cell_types,
        offsets,
        connectivity,
    )

    assert cell_types == []
    assert offsets == [0]
    assert connectivity == []


def test_cgns_insert_cells_from_elements_node_raises_for_unknown_mixed_type():
    elements = _node(
        "Mixed",
        np.array([20]),
        [_node("ElementConnectivity", np.array([99, 1]))],
        label="Elements_t",
    )

    with pytest.raises(NotImplementedError, match="99"):
        cgns_vtk._cgns_insert_cells_from_elements_node(elements, [], [0], [])


def test_cgns_insert_cells_from_elements_node_applies_mixed_permutation():
    elements = _node(
        "Mixed",
        np.array([20]),
        [_node("ElementConnectivity", np.concatenate(([15], np.arange(1, 16))))],
        label="Elements_t",
    )
    connectivity = []

    cgns_vtk._cgns_insert_cells_from_elements_node(elements, [], [0], connectivity)

    assert connectivity == [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 9, 10, 11]

    cells = SimpleNamespace(
        GetNumberOfPoints=lambda: 15,
        GetPointId=lambda index: index,
    )
    grid = SimpleNamespace(
        GetNumberOfCells=lambda: 1,
        GetCellType=lambda _cell: 26,
        GetCell=lambda _cell: cells,
    )
    converted = cgns_vtk._vtk_unstructured_elements(grid)
    assert converted[0][0] == "Elements_15"


def test_cgns_index_ranges_support_descending_and_multidimensional_values():
    descending = _node(
        "Tag",
        None,
        [_node("Range", np.array([3, 1]), label="IndexRange_t")],
    )
    np.testing.assert_array_equal(
        cgns_vtk._cgns_index_values(descending, (3,)), [3, 2, 1]
    )
    rectangle = _node(
        "Tag",
        None,
        [_node("Range", np.array([[1, 2], [2, 3]]), label="IndexRange_t")],
    )
    np.testing.assert_array_equal(
        cgns_vtk._cgns_index_values(rectangle, (3, 4)), [2, 3, 6, 7]
    )
    ignored = _node(
        "Tag",
        None,
        [_node("Range", np.array([1, 2, 3]), label="IndexRange_t")],
    )
    assert cgns_vtk._cgns_index_values(ignored, (3,)).size == 0

    null_then_indices = _node(
        "Tag",
        None,
        [
            _node("Empty", None, label="IndexArray_t"),
            _node("Indices", np.array([2, 3]), label="IndexArray_t"),
        ],
    )
    np.testing.assert_array_equal(
        cgns_vtk._cgns_index_values(null_then_indices, (3,)), [2, 3]
    )


def test_cgns_tag_helpers_merge_masks_and_validate_indices():
    attributes = _FakeAttributes()

    class ExistingArray(_FakeVtkArray):
        pass

    attributes.arrays.append(ExistingArray([1, 0, 0]))
    attributes.arrays[0].SetName("merged")
    attributes.GetArray = lambda name: next(
        (array for array in attributes.arrays if array.name == name), None
    )
    attributes.RemoveArray = lambda name: attributes.arrays.__setitem__(
        slice(None), [array for array in attributes.arrays if array.name != name]
    )
    support = SimpleNamespace(
        vtk_to_numpy=lambda array: array.data,
        numpy_to_vtk=_FakeNumpySupport.numpy_to_vtk,
    )
    cgns_vtk._cgns_add_tag_array(
        attributes, "merged", np.array([False, True, False]), support
    )
    np.testing.assert_array_equal(attributes.arrays[0].data, [1, 1, 0])
    assert (
        cgns_vtk._cgns_tag_name(_node("Named_ZSR", None, [], label="ZoneSubRegion_t"))
        == "Named"
    )

    vtk_object = _FakeVtkObject()
    vtk_object.points = _FakePoints()
    vtk_object.points.SetData(_FakeVtkArray(np.zeros((2, 3))))
    point_tag = _node(
        "invalid",
        None,
        [_node("PointList", np.array([0]), label="IndexArray_t")],
        label="BC_t",
    )
    with pytest.raises(ValueError, match="invalid indices"):
        cgns_vtk._cgns_add_tags_to_vtk(
            _node(
                "Zone",
                None,
                [_node("ZoneBC", None, [point_tag], label="ZoneBC_t")],
                label="Zone_t",
            ),
            vtk_object,
            support,
        )


@pytest.mark.parametrize(
    ("topological_dim", "selected_dim", "location"),
    [(3, 2, "FaceCenter"), (2, 1, "EdgeCenter")],
)
def test_vtk_dataset_cell_boundary_tags_use_boundary_conditions(
    topological_dim, selected_dim, location
):
    class TagArray:
        def __init__(self):
            self.data = np.array([1, 0], dtype=np.uint8)

        def IsA(self, name):  # noqa: ARG002
            return False

        def GetNumberOfComponents(self):
            return 1

        def GetDataTypeAsString(self):
            return "unsigned char"

        def GetName(self):
            return "boundary"

    class Attributes:
        def GetNumberOfArrays(self):
            return 1

        def GetArray(self, _index):
            return TagArray()

    empty_attributes = SimpleNamespace(
        GetNumberOfArrays=lambda: 0,
        GetArray=lambda _index: None,
    )
    data = SimpleNamespace(
        GetPointData=lambda: empty_attributes,
        GetCellData=lambda: Attributes(),
        GetNumberOfPoints=lambda: 0,
        GetNumberOfCells=lambda: 2,
    )
    children = cgns_vtk._vtk_dataset_tag_nodes(
        data,
        SimpleNamespace(vtk_to_numpy=lambda array: array.data),
        np.array([1, 2]),
        np.array([selected_dim, topological_dim]),
    )
    assert children[0][0] == "ZoneBC"
    assert cgns_vtk._cgns_value_as_string(children[0][2][0][2][1]) == location

    # Both dimensions are explicitly supplied so this helper's topological
    # dimension is inferred from the cell dimension array as expected.
    assert topological_dim in (2, 3)


def test_vtk_grid_metadata_removes_old_values_and_decodes_bad_name_metadata():
    class FieldData(_FakeFieldData):
        def GetArray(self, name):
            return next((array for array in self.arrays if array.name == name), None)

        def RemoveArray(self, name):
            self.arrays = [array for array in self.arrays if array.name != name]

    vtk_object = _FakeVtkObject()
    vtk_object.field_data = FieldData()
    for name in (
        cgns_vtk.PLAID_CGNS_BASE_NAME,
        cgns_vtk.PLAID_CGNS_BASE_DIMENSIONS,
        cgns_vtk.PLAID_CGNS_ZONE_NAME,
    ):
        old = _FakeVtkArray([0])
        old.SetName(name)
        vtk_object.field_data.AddArray(old)

    cgns_vtk._vtk_add_cgns_grid_metadata(
        vtk_object, "Base", np.array([3, 2]), "Zone", _FakeNumpySupport
    )
    assert len(vtk_object.field_data.arrays) == 3

    class MetadataArray:
        def __init__(self, value):
            self.value = value

    class MetadataFieldData:
        def __init__(self, value):
            self.value = value

        def GetArray(self, _key):
            return self.value

    class MetadataObject:
        def __init__(self, value):
            self.field = MetadataFieldData(value)

        def GetFieldData(self):
            return self.field

    support = SimpleNamespace(vtk_to_numpy=lambda array: array.value)
    assert (
        cgns_vtk._vtk_read_names_metadata(
            MetadataObject(MetadataArray(np.array([255], dtype=np.uint8))),
            "names",
            support,
        )
        == {}
    )
    assert (
        cgns_vtk._vtk_read_names_metadata(
            MetadataObject(MetadataArray(np.frombuffer(b"[]", dtype=np.uint8))),
            "names",
            support,
        )
        == {}
    )
    assert cgns_vtk._vtk_read_names_metadata(
        MetadataObject(
            MetadataArray(np.frombuffer(b'{"a": 1, "b": "B"}', dtype=np.uint8))
        ),
        "names",
        support,
    ) == {"b": "B"}


def test_vtk_dataset_blocks_skips_empty_blocks_and_default_names():
    class Metadata:
        def Has(self, _key):
            return False

    class Leaf:
        def IsA(self, _name):
            return False

    class MultiBlock:
        def __init__(self):
            self.leaf = Leaf()

        def IsA(self, name):
            return name == "vtkMultiBlockDataSet"

        def GetNumberOfBlocks(self):
            return 2

        def GetBlock(self, index):
            return (None, self.leaf)[index]

        def GetMetaData(self, _index):
            return Metadata()

        def NAME(self):
            return "name"

    multiblock = MultiBlock()
    assert cgns_vtk._vtk_dataset_blocks(multiblock) == [
        ("Block_1_Zone", multiblock.GetBlock(1))
    ]


def test_vtk_to_cgns_tree_validates_type_empty_blocks_and_base_dimensions(
    monkeypatch,
):
    fake_numpy_support = SimpleNamespace(
        vtk_to_numpy=lambda array: np.asarray(array.data)
    )
    vtkmodules_util = ModuleType("vtkmodules.util")
    vtkmodules_util.numpy_support = fake_numpy_support
    monkeypatch.setitem(sys.modules, "vtkmodules.util", vtkmodules_util)
    monkeypatch.setitem(
        sys.modules, "vtkmodules.util.numpy_support", fake_numpy_support
    )
    monkeypatch.delitem(sys.modules, "paraview", raising=False)
    monkeypatch.delitem(sys.modules, "paraview.vtk", raising=False)
    with pytest.raises(TypeError, match="expects a VTK dataset"):
        cgns_vtk.VtkToCGNSTree(SimpleNamespace(IsA=lambda _name: False))

    class EmptyMultiBlock:
        def IsA(self, name):
            return name == "vtkMultiBlockDataSet"

        def GetNumberOfBlocks(self):
            return 0

    with pytest.raises(ValueError, match="contains no data sets"):
        cgns_vtk.VtkToCGNSTree(EmptyMultiBlock())

    class Metadata:
        def __init__(self, values):
            self.values = values

        def GetArray(self, name):
            value = self.values.get(name)
            return None if value is None else SimpleNamespace(data=value)

    class Grid:
        def __init__(self, dimensions):
            self.field = Metadata(
                {
                    cgns_vtk.PLAID_CGNS_BASE_NAME: np.frombuffer(
                        b"Base", dtype=np.uint8
                    ),
                    cgns_vtk.PLAID_CGNS_BASE_DIMENSIONS: np.asarray(dimensions),
                    cgns_vtk.PLAID_CGNS_ZONE_NAME: np.frombuffer(
                        b"Zone", dtype=np.uint8
                    ),
                }
            )

        def IsA(self, name):
            return name == "vtkDataSet"

        def GetFieldData(self):
            return self.field

    monkeypatch.setattr(
        cgns_vtk,
        "_vtk_dataset_to_zone",
        lambda *_args, **_kwargs: ["Zone", None, [], "Zone_t"],
    )
    multiblock = SimpleNamespace(
        IsA=lambda name: name == "vtkMultiBlockDataSet",
        GetNumberOfBlocks=lambda: 2,
        GetBlock=lambda index: (Grid([2, 2]), Grid([3, 2]))[index],
        GetMetaData=lambda _index: None,
        NAME=lambda: "name",
    )
    with pytest.raises(ValueError, match="inconsistent dimensions"):
        cgns_vtk.VtkToCGNSTree(multiblock)


def test_cgns_add_tags_rejects_unknown_cell_number():
    cell_tag = _node(
        "missing_cell",
        None,
        [
            _node("PointList", np.array([4]), label="IndexArray_t"),
            _node("GridLocation", "CellCenter", label="GridLocation_t"),
        ],
        label="ZoneSubRegion_t",
    )
    with pytest.raises(ValueError, match="invalid element number 4"):
        cgns_vtk._cgns_add_tags_to_vtk(
            _node("Zone", None, [cell_tag], label="Zone_t"),
            _FakeVtkObject(),
            _FakeNumpySupport,
            cgnsElementToVtkCell={},
        )


def test_cgns_add_flow_solutions_to_vtk_routes_point_and_cell_data():
    point_data = _FakeAttributes()
    cell_data = _FakeAttributes()
    vtk_object = SimpleNamespace(
        GetNumberOfPoints=lambda: 2,
        GetNumberOfCells=lambda: 1,
        GetPointData=lambda: point_data,
        GetCellData=lambda: cell_data,
    )
    zone = _node(
        "Zone",
        None,
        [
            _node(
                "PointFlow",
                None,
                [_node("pressure", np.array([1.0, 2.0]))],
                label="FlowSolution_t",
            ),
            _node(
                "CellFlow",
                None,
                [
                    _node("GridLocation", "CellCenter", label="GridLocation_t"),
                    _node("density", np.array([3.0])),
                ],
                label="FlowSolution_t",
            ),
        ],
        label="Zone_t",
    )

    cgns_vtk._cgns_add_flow_solutions_to_vtk(zone, vtk_object, _FakeNumpySupport)

    assert [array.name for array in point_data.arrays] == ["pressure"]
    assert [array.name for array in cell_data.arrays] == ["density"]


def test_cgns_add_flow_solutions_to_vtk_skips_unsupported_locations_and_empty_data():
    point_data = _FakeAttributes()
    cell_data = _FakeAttributes()
    vtk_object = SimpleNamespace(
        GetNumberOfPoints=lambda: 1,
        GetNumberOfCells=lambda: 1,
        GetPointData=lambda: point_data,
        GetCellData=lambda: cell_data,
    )
    zone = _node(
        "Zone",
        None,
        [
            _node(
                "BadLocation",
                None,
                [
                    _node("GridLocation", "Unknown", label="GridLocation_t"),
                    _node("ignored", np.array([1.0])),
                ],
                label="FlowSolution_t",
            ),
            _node(
                "NoData",
                None,
                [_node("empty", None)],
                label="FlowSolution_t",
            ),
        ],
        label="Zone_t",
    )

    cgns_vtk._cgns_add_flow_solutions_to_vtk(zone, vtk_object, _FakeNumpySupport)

    assert point_data.arrays == []
    assert cell_data.arrays == []


def test_cgns_zone_points_to_vtk_points_reads_coordinates():
    zone = _node(
        "Zone",
        None,
        [
            _node(
                "GridCoordinates",
                None,
                [
                    _node("CoordinateX", np.array([1.0, 2.0])),
                    _node("CoordinateY", np.array([3.0, 4.0])),
                ],
                label="GridCoordinates_t",
            )
        ],
        label="Zone_t",
    )

    points, shape = cgns_vtk._cgns_zone_points_to_vtk_points(
        zone,
        2,
        _FakeNumpySupport,
        _FakePoints,
    )

    assert shape == (2,)
    np.testing.assert_allclose(points.data.data, [[1.0, 3.0, 0.0], [2.0, 4.0, 0.0]])


def test_cgns_zone_points_to_vtk_points_requires_coordinates():
    zone = _node("Zone", None, [], label="Zone_t")

    with pytest.raises(ValueError, match="GridCoordinates_t"):
        cgns_vtk._cgns_zone_points_to_vtk_points(
            zone,
            3,
            _FakeNumpySupport,
            _FakePoints,
        )


def test_cgns_zone_points_to_vtk_points_requires_coordinate_x():
    zone = _node(
        "Zone",
        None,
        [_node("GridCoordinates", None, [], label="GridCoordinates_t")],
        label="Zone_t",
    )

    with pytest.raises(ValueError, match="CoordinateX"):
        cgns_vtk._cgns_zone_points_to_vtk_points(
            zone,
            3,
            _FakeNumpySupport,
            _FakePoints,
        )


def test_cgns_base_extract_globals_returns_non_empty_values():
    base = _node(
        "Global",
        None,
        [_node("labels", np.array([1])), _node("empty", None)],
        label="CGNSBase_t",
    )

    globals_ = cgns_vtk.CGNSBaseExtractGlobals(base)

    assert list(globals_) == ["labels"]
    np.testing.assert_array_equal(globals_["labels"], np.array([1]))


def test_cgns_base_to_vtk_validates_base_node():
    with pytest.raises(ValueError, match="CGNSBase_t"):
        cgns_vtk.CGNSBaseToVtk(_node("NotBase", None, label="Zone_t"))


def test_cgns_base_to_vtk_dispatches_zone_type(monkeypatch):
    structured_zone = _node(
        "StructuredZone",
        np.array([[2], [1], [1]]),
        [_node("ZoneType", "Structured", label="ZoneType_t")],
        label="Zone_t",
    )
    base = _node("Base", np.array([3, 3]), [structured_zone], label="CGNSBase_t")
    structured_result = object()

    monkeypatch.setattr(
        cgns_vtk,
        "_cgns_structured_zone_to_vtk",
        lambda zone, physical_dim: (zone, physical_dim, structured_result),
    )

    assert cgns_vtk.CGNSBaseToVtk(base) == (structured_zone, 3, structured_result)


def test_cgns_base_to_vtk_converts_structured_zone(monkeypatch):
    _patch_fake_vtk_import(monkeypatch)
    zone = _node(
        "StructuredZone",
        np.array([[2], [1], [1]]),
        [
            _node("ZoneType", "Structured", label="ZoneType_t"),
            _node(
                "GridCoordinates",
                None,
                [_node("CoordinateX", np.array([1.0, 2.0]))],
                label="GridCoordinates_t",
            ),
        ],
        label="Zone_t",
    )
    base = _node("Base", np.array([3, 2]), [zone], label="CGNSBase_t")

    output = cgns_vtk.CGNSBaseToVtk(base)

    assert output.dimensions == [2, 1, 1]
    np.testing.assert_allclose(output.points.data.data[:, 0], [1.0, 2.0])


def test_cgns_base_to_vtk_converts_unstructured_zone(monkeypatch):
    _patch_fake_vtk_import(monkeypatch)
    zone = _node(
        "UnstructuredZone",
        np.array([[3, 1, 0]]),
        [
            _node(
                "GridCoordinates",
                None,
                [_node("CoordinateX", np.array([1.0, 2.0, 3.0]))],
                label="GridCoordinates_t",
            ),
            _node(
                "Triangles",
                np.array([5]),
                [_node("ElementConnectivity", np.array([1, 2, 3]))],
                label="Elements_t",
            ),
        ],
        label="Zone_t",
    )
    base = _node("Base", np.array([3, 3]), [zone], label="CGNSBase_t")

    output = cgns_vtk.CGNSBaseToVtk(base)

    assert output.cell_types == [5]
    np.testing.assert_array_equal(output.cell_array.connectivity.data, [0, 1, 2])


def test_unstructured_zone_mixed_section_omits_ambiguous_element_names(monkeypatch):
    _patch_fake_vtk_import(monkeypatch)
    zone = _node(
        "Zone",
        np.array([[3, 2, 0]]),
        [
            _node(
                "GridCoordinates",
                None,
                [_node("CoordinateX", np.array([0.0, 1.0, 0.0]))],
                label="GridCoordinates_t",
            ),
            _node(
                "Triangles",
                np.array([5]),
                [
                    _node("ElementRange", np.array([1, 1]), label="IndexRange_t"),
                    _node("ElementConnectivity", np.array([1, 2, 3])),
                ],
                label="Elements_t",
            ),
            _node(
                "Mixed",
                np.array([20]),
                [
                    _node("ElementRange", np.array([2, 2]), label="IndexRange_t"),
                    _node("ElementConnectivity", np.array([5, 1, 2, 3])),
                ],
                label="Elements_t",
            ),
        ],
        label="Zone_t",
    )

    output = cgns_vtk._cgns_unstructured_zone_to_vtk(zone, 2)

    assert output.cell_types == [5, 5]
    assert all(
        array.name != cgns_vtk.PLAID_CGNS_ELEMENT_NAMES
        for array in output.field_data.arrays
    )


def test_unstructured_zone_repeated_element_types_omit_original_names(monkeypatch):
    _patch_fake_vtk_import(monkeypatch)
    coordinates = _node(
        "GridCoordinates",
        None,
        [_node("CoordinateX", np.array([0.0, 1.0, 0.0]))],
        label="GridCoordinates_t",
    )
    sections = [
        _node(
            name,
            np.array([5]),
            [
                _node("ElementRange", np.array([index, index]), label="IndexRange_t"),
                _node("ElementConnectivity", np.array([1, 2, 3])),
            ],
            label="Elements_t",
        )
        for index, name in enumerate(("TrianglesA", "TrianglesB"), start=1)
    ]
    zone = _node(
        "Zone",
        np.array([[3, 2, 0]]),
        [coordinates, *sections],
        label="Zone_t",
    )

    output = cgns_vtk._cgns_unstructured_zone_to_vtk(zone, 2)

    assert output.cell_types == [5, 5]
    assert all(
        array.name != cgns_vtk.PLAID_CGNS_ELEMENT_NAMES
        for array in output.field_data.arrays
    )


def test_cgns_base_to_vtk_returns_multiblock_for_multiple_zones(monkeypatch):
    monkeypatch.setattr(
        cgns_vtk, "_cgns_unstructured_zone_to_vtk", lambda zone, _dim: zone[0]
    )
    _patch_fake_vtk_import(monkeypatch)
    zones = [
        _node("ZoneA", np.array([[0]]), label="Zone_t"),
        _node("ZoneB", np.array([[0]]), label="Zone_t"),
    ]
    base = _node("Base", np.array([3, 3]), zones, label="CGNSBase_t")

    output = cgns_vtk.CGNSBaseToVtk(base)

    assert output.blocks == ["ZoneA", "ZoneB"]
    assert output.metadata[0].values == {"name": "ZoneA"}


def test_cgns_base_to_vtk_rejects_missing_data_and_unknown_zone_type():
    with pytest.raises(ValueError, match="dimensionality"):
        cgns_vtk.CGNSBaseToVtk(_node("Base", None, [], label="CGNSBase_t"))
    with pytest.raises(ValueError, match="no Zone_t"):
        cgns_vtk.CGNSBaseToVtk(_node("Base", np.array([3, 3]), [], label="CGNSBase_t"))

    zone = _node(
        "Zone",
        np.array([[0]]),
        [_node("ZoneType", "Unsupported", label="ZoneType_t")],
        label="Zone_t",
    )
    with pytest.raises(NotImplementedError, match="Unsupported"):
        cgns_vtk.CGNSBaseToVtk(
            _node("Base", np.array([3, 3]), [zone], label="CGNSBase_t")
        )


def test_cgns_tree_to_vtk_adds_global_field_data(monkeypatch):
    _patch_fake_vtk_import(monkeypatch)
    vtk_object = _FakeVtkObject()
    monkeypatch.setattr(cgns_vtk, "CGNSBaseToVtk", lambda _base: vtk_object)
    tree = _node(
        "CGNSTree",
        None,
        [
            _node(
                "Global",
                None,
                [_node("ids", np.array([1, 2, 3]))],
                label="CGNSBase_t",
            ),
            _node("Base", np.array([3, 3]), [], label="CGNSBase_t"),
        ],
        label="CGNSTree_t",
    )

    output = cgns_vtk.CGNSTreeToVtk(tree)

    assert output is vtk_object
    assert [array.name for array in output.field_data.arrays] == ["ids"]
    np.testing.assert_array_equal(output.field_data.arrays[0].data, [1, 2, 3])


def test_cgns_tree_to_vtk_adds_global_string_field_data(monkeypatch):
    _patch_fake_vtk_import(monkeypatch)
    vtk_object = _FakeVtkObject()
    monkeypatch.setattr(cgns_vtk, "CGNSBaseToVtk", lambda _base: vtk_object)

    fake_core_module = ModuleType("vtkmodules.vtkCommonCore")
    fake_core_module.vtkStringArray = _FakeStringArray
    monkeypatch.setitem(sys.modules, "vtkmodules.vtkCommonCore", fake_core_module)
    labels = np.array([b"A", b"B"], dtype="|S1")
    tree = _node(
        "CGNSTree",
        None,
        [
            _node(
                "Global",
                None,
                [_node("labels", labels)],
                label="CGNSBase_t",
            ),
            _node("Base", np.array([3, 3]), [], label="CGNSBase_t"),
        ],
        label="CGNSTree_t",
    )

    cgns_vtk.CGNSTreeToVtk(tree)

    string_array = vtk_object.field_data.arrays[0]
    assert string_array.name == "labels"
    assert string_array.values == [np.bytes_(b"A"), np.bytes_(b"B")]


def test_cgns_tree_to_vtk_returns_multiblock_for_multiple_bases(monkeypatch):
    _patch_fake_vtk_import(monkeypatch)
    outputs = {"BaseA": _FakeVtkObject(), "BaseB": _FakeVtkObject()}
    monkeypatch.setattr(cgns_vtk, "CGNSBaseToVtk", lambda base: outputs[base[0]])
    tree = _node(
        "CGNSTree",
        None,
        [
            _node("BaseA", np.array([3, 3]), [], label="CGNSBase_t"),
            _node("BaseB", np.array([3, 3]), [], label="CGNSBase_t"),
        ],
        label="CGNSTree_t",
    )

    output = cgns_vtk.CGNSTreeToVtk(tree)

    assert output.blocks == [outputs["BaseA"], outputs["BaseB"]]
    assert output.metadata[1].values == {"name": "BaseB"}


def test_import_vtk_for_direct_cgns_uses_vtkmodules_fallback(monkeypatch):
    fake_numpy_support = object()
    vtkmodules = ModuleType("vtkmodules")
    vtkmodules_util = ModuleType("vtkmodules.util")
    vtkmodules_util.numpy_support = fake_numpy_support
    vtk_common_core = ModuleType("vtkmodules.vtkCommonCore")
    vtk_common_core.vtkPoints = "vtkPoints"
    vtk_common_data_model = ModuleType("vtkmodules.vtkCommonDataModel")
    vtk_common_data_model.vtkCellArray = "vtkCellArray"
    vtk_common_data_model.vtkMultiBlockDataSet = "vtkMultiBlockDataSet"
    vtk_common_data_model.vtkStructuredGrid = "vtkStructuredGrid"
    vtk_common_data_model.vtkUnstructuredGrid = "vtkUnstructuredGrid"
    modules = {
        "paraview": None,
        "paraview.vtk": None,
        "vtkmodules": vtkmodules,
        "vtkmodules.util": vtkmodules_util,
        "vtkmodules.util.numpy_support": fake_numpy_support,
        "vtkmodules.vtkCommonCore": vtk_common_core,
        "vtkmodules.vtkCommonDataModel": vtk_common_data_model,
    }
    for name, module in modules.items():
        if module is None:
            monkeypatch.delitem(sys.modules, name, raising=False)
        else:
            monkeypatch.setitem(sys.modules, name, module)

    assert cgns_vtk._import_vtk_for_direct_cgns() == (
        "vtkStructuredGrid",
        "vtkUnstructuredGrid",
        "vtkPoints",
        "vtkCellArray",
        "vtkMultiBlockDataSet",
        fake_numpy_support,
    )


def test_vtk_to_cgns_tree_round_trips_unstructured_data():
    """VTK geometry and point/cell data survive the CGNS JSON round trip."""
    vtk = pytest.importorskip("vtk")
    from vtk.util import numpy_support

    grid = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    points.SetData(
        numpy_support.numpy_to_vtk(
            np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            deep=True,
        )
    )
    grid.SetPoints(points)
    triangle = vtk.vtkTriangle()
    for index, point_id in enumerate((0, 1, 2)):
        triangle.GetPointIds().SetId(index, point_id)
    grid.InsertNextCell(triangle.GetCellType(), triangle.GetPointIds())

    pressure = numpy_support.numpy_to_vtk(np.asarray([1.0, 2.0, 3.0]), deep=True)
    pressure.SetName("Pressure")
    grid.GetPointData().AddArray(pressure)
    density = numpy_support.numpy_to_vtk(np.asarray([4.0]), deep=True)
    density.SetName("Density")
    grid.GetCellData().AddArray(density)

    tree = cgns_vtk.VtkToCGNSTree(grid)
    restored_tree = cgns_tree_from_json_payload(cgns_tree_to_json_payload(tree))
    restored = cgns_vtk.CGNSTreeToVtk(restored_tree)

    assert restored.GetNumberOfPoints() == 3
    assert restored.GetNumberOfCells() == 1
    assert restored.GetPointData().GetArray("Pressure").GetTuple1(2) == 3.0
    assert restored.GetCellData().GetArray("Density").GetTuple1(0) == 4.0


@pytest.mark.parametrize("cell_types", [(5, 5, 5), (5, 9, 5), (13, 13)])
def test_bulk_unstructured_elements_match_per_cell_conversion(cell_types):
    """Preserve CGNS connectivity, grouping, IDs, and dimensions for VTK grids."""
    vtk = pytest.importorskip("vtk")

    grid = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    for index in range(30):
        points.InsertNextPoint(index, 0, 0)
    grid.SetPoints(points)
    for cell_index, cell_type in enumerate(cell_types):
        cgns_type = cgns_vtk.VtkNumberToCGNSNumber[cell_type]
        ids = vtk.vtkIdList()
        for point_id in range(cgns_vtk.CGNSNumberOfNodes[cgns_type]):
            ids.InsertNextId(point_id + cell_index)
        grid.InsertNextCell(cell_type, ids)

    class PerCellGrid:
        """Proxy that disables the fast path without altering cell access."""

        def __init__(self, wrapped):
            self.wrapped = wrapped

        def IsA(self, name):  # noqa: ARG002
            return False

        def __getattr__(self, name):
            return getattr(self.wrapped, name)

    fast = cgns_vtk._vtk_unstructured_elements(
        grid, returnCellMapping=True, elementNames={"5": "Triangles"}
    )
    slow = cgns_vtk._vtk_unstructured_elements(
        PerCellGrid(grid), returnCellMapping=True, elementNames={"5": "Triangles"}
    )
    for fast_element, slow_element in zip(fast[0], slow[0], strict=True):
        assert fast_element[0] == slow_element[0]
        np.testing.assert_array_equal(fast_element[1], slow_element[1])
        for fast_child, slow_child in zip(
            fast_element[2], slow_element[2], strict=True
        ):
            np.testing.assert_array_equal(fast_child[1], slow_child[1])
    np.testing.assert_array_equal(fast[1], slow[1])
    np.testing.assert_array_equal(fast[2], slow[2])


def test_metadata_free_vtk_retains_legacy_third_coordinate_override():
    """Metadata-free VTK input can still request a third coordinate array."""
    vtk = pytest.importorskip("vtk")

    grid = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 4.0)
    grid.SetPoints(points)
    vertex = vtk.vtkVertex()
    vertex.GetPointIds().SetId(0, 0)
    grid.InsertNextCell(vertex.GetCellType(), vertex.GetPointIds())

    tree = cgns_vtk.VtkToCGNSTree(grid, ensure_3D_points=True)
    zone = tree[2][0][2][0]
    gridCoordinates = next(
        child for child in zone[2] if child[3] == "GridCoordinates_t"
    )

    assert [coordinate[0] for coordinate in gridCoordinates[2]] == [
        "CoordinateX",
        "CoordinateY",
        "CoordinateZ",
    ]
    np.testing.assert_array_equal(gridCoordinates[2][2][1], np.array([4.0]))


def test_vtk_to_cgns_tree_preserves_structured_dimensions_and_field_data():
    """Structured dimensions and global field arrays are converted correctly."""
    vtk = pytest.importorskip("vtk")
    from vtk.util import numpy_support

    grid = vtk.vtkStructuredGrid()
    grid.SetDimensions(2, 2, 1)
    points = vtk.vtkPoints()
    points.SetData(
        numpy_support.numpy_to_vtk(
            np.asarray(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
            ),
            deep=True,
        )
    )
    grid.SetPoints(points)
    field = numpy_support.numpy_to_vtk(np.asarray([7], dtype=np.int32), deep=True)
    field.SetName("CaseId")
    grid.GetFieldData().AddArray(field)

    tree = cgns_vtk.VtkToCGNSTree(grid)

    assert tree[2][0][0] == "Global"
    assert tree[2][0][2][0][0] == "CaseId"
    assert tree[2][1][2][0][1].tolist() == [[2, 1, 0], [2, 1, 0]]


def test_vtk_to_cgns_tree_converts_vertex_cells():
    """Supported VTK vertex cells retain their connectivity."""
    vtk = pytest.importorskip("vtk")

    grid = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    grid.SetPoints(points)
    vertex = vtk.vtkVertex()
    vertex.GetPointIds().SetId(0, 0)
    grid.InsertNextCell(vertex.GetCellType(), vertex.GetPointIds())

    tree = cgns_vtk.VtkToCGNSTree(grid)

    elements = tree[2][0][2][0][2][1]
    connectivity = elements[2][1]
    assert connectivity[1].tolist() == [1]


def test_cgns_tree_to_vtk_transfers_boundary_and_subregion_tags():
    """CGNS point and element tags become signed-character VTK masks."""
    pytest.importorskip("vtk")
    coordinates = _node(
        "GridCoordinates",
        None,
        [
            _node("CoordinateX", np.array([0.0, 1.0, 0.0, 1.0])),
            _node("CoordinateY", np.array([0.0, 0.0, 1.0, 1.0])),
        ],
        label="GridCoordinates_t",
    )
    elements = _node(
        "Elements_5",
        np.array([5], dtype=np.int32),
        [
            _node(
                "ElementRange",
                np.array([1, 2], dtype=np.int32),
                label="IndexRange_t",
            ),
            _node(
                "ElementConnectivity",
                np.array([1, 2, 3, 2, 4, 3], dtype=np.int32),
            ),
        ],
        label="Elements_t",
    )
    zone_bc = _node(
        "ZoneBC",
        None,
        [
            _node(
                "wall_nodes",
                np.array(list("Null"), dtype="|S1"),
                [
                    _node(
                        "PointList",
                        np.array([[1, 3]], dtype=np.int32),
                        label="IndexArray_t",
                    ),
                    _node(
                        "GridLocation",
                        np.array(list("Vertex"), dtype="|S1"),
                        label="GridLocation_t",
                    ),
                ],
                label="BC_t",
            )
        ],
        label="ZoneBC_t",
    )
    subregion = _node(
        "selected_cells_ZSR",
        np.array([[1, 2]], dtype=np.int32),
        [
            _node(
                "PointList",
                np.array([2], dtype=np.int32),
                label="IndexArray_t",
            ),
            _node(
                "GridLocation",
                np.array(list("CellCenter"), dtype="|S1"),
                label="GridLocation_t",
            ),
            _node(
                "FamilyName",
                np.array(list("selected_cells"), dtype="|S1"),
                label="FamilyName_t",
            ),
        ],
        label="ZoneSubRegion_t",
    )
    zone = _node(
        "Zone",
        np.array([[4, 2, 0]], dtype=np.int32),
        [
            coordinates,
            elements,
            _node("ZoneType", "Unstructured", label="ZoneType_t"),
            subregion,
            zone_bc,
        ],
        label="Zone_t",
    )
    tree = _node(
        "CGNSTree",
        None,
        [_node("Base", np.array([2, 2]), [zone], label="CGNSBase_t")],
        label="CGNSTree_t",
    )

    output = cgns_vtk.CGNSTreeToVtk(tree)
    point_tag = output.GetPointData().GetArray("wall_nodes")
    cell_tag = output.GetCellData().GetArray("selected_cells")

    assert point_tag.GetDataTypeAsString() == "signed char"
    assert cell_tag.GetDataTypeAsString() == "signed char"
    assert [point_tag.GetTuple1(i) for i in range(4)] == [1, 0, 1, 0]
    assert [cell_tag.GetTuple1(i) for i in range(2)] == [0, 1]


def test_vtk_to_cgns_tree_separates_char_tags_from_binary_float_fields():
    """Only binary character arrays are reconstructed as CGNS tags."""
    vtk = pytest.importorskip("vtk")
    from vtk.util import numpy_support

    grid = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    points.SetData(
        numpy_support.numpy_to_vtk(
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 1.0, 0.0],
                ]
            ),
            deep=True,
        )
    )
    grid.SetPoints(points)
    for point_ids in [(0, 1, 2), (1, 3, 2)]:
        triangle = vtk.vtkTriangle()
        for index, point_id in enumerate(point_ids):
            triangle.GetPointIds().SetId(index, point_id)
        grid.InsertNextCell(triangle.GetCellType(), triangle.GetPointIds())

    point_tag = numpy_support.numpy_to_vtk(
        np.array([1, 0, 1, 0], dtype=np.int8), deep=True
    )
    point_tag.SetName("wall_nodes")
    grid.GetPointData().AddArray(point_tag)
    cell_tag = numpy_support.numpy_to_vtk(np.array([0, 1], dtype=np.uint8), deep=True)
    cell_tag.SetName("selected_cells")
    grid.GetCellData().AddArray(cell_tag)
    binary_field = numpy_support.numpy_to_vtk(np.array([0.0, 1.0, 0.0, 1.0]), deep=True)
    binary_field.SetName("binary_field")
    grid.GetPointData().AddArray(binary_field)

    tree = cgns_vtk.VtkToCGNSTree(grid)
    zone = tree[2][0][2][0]
    zone_bc = next(child for child in zone[2] if child[3] == "ZoneBC_t")
    subregion = next(child for child in zone[2] if child[3] == "ZoneSubRegion_t")
    vertex_flow = next(
        child
        for child in zone[2]
        if child[3] == "FlowSolution_t" and child[0] == "VertexData"
    )

    assert [child[0] for child in zone_bc[2]] == ["wall_nodes"]
    np.testing.assert_array_equal(
        zone_bc[2][0][2][0][1], np.array([[1, 3]], dtype=np.int32)
    )
    assert subregion[0] == "selected_cells_ZSR"
    np.testing.assert_array_equal(subregion[2][0][1], np.array([[2]], dtype=np.int32))
    assert [child[0] for child in vertex_flow[2] if child[3] == "DataArray_t"] == [
        "binary_field"
    ]

    restored = cgns_vtk.CGNSTreeToVtk(tree)
    restored_point_tag = restored.GetPointData().GetArray("wall_nodes")
    restored_cell_tag = restored.GetCellData().GetArray("selected_cells")
    assert restored_point_tag.GetDataTypeAsString() == "signed char"
    assert restored_cell_tag.GetDataTypeAsString() == "signed char"
    assert [restored_point_tag.GetTuple1(i) for i in range(4)] == [1, 0, 1, 0]
    assert [restored_cell_tag.GetTuple1(i) for i in range(2)] == [0, 1]
    assert restored.GetPointData().GetArray("binary_field") is not None


def test_cgns_tree_to_vtk_transfers_zone_family_as_full_cell_tag():
    """A zone family becomes a tag on all top-dimensional cells."""
    pytest.importorskip("vtk")
    zone = _node(
        "Zone",
        np.array([[3, 1, 0]], dtype=np.int32),
        [
            _node(
                "GridCoordinates",
                None,
                [
                    _node("CoordinateX", np.array([0.0, 1.0, 0.0])),
                    _node("CoordinateY", np.array([0.0, 0.0, 1.0])),
                ],
                label="GridCoordinates_t",
            ),
            _node(
                "Elements_5",
                np.array([5], dtype=np.int32),
                [
                    _node(
                        "ElementRange",
                        np.array([1, 1], dtype=np.int32),
                        label="IndexRange_t",
                    ),
                    _node("ElementConnectivity", np.array([1, 2, 3])),
                ],
                label="Elements_t",
            ),
            _node("ZoneType", "Unstructured", label="ZoneType_t"),
            _node(
                "FamilyName",
                np.array(list("fluid"), dtype="|S1"),
                label="FamilyName_t",
            ),
        ],
        label="Zone_t",
    )
    tree = _node(
        "CGNSTree",
        None,
        [_node("Base", np.array([2, 2]), [zone], label="CGNSBase_t")],
        label="CGNSTree_t",
    )

    output = cgns_vtk.CGNSTreeToVtk(tree)
    family_tag = output.GetCellData().GetArray("fluid")

    assert family_tag.GetDataTypeAsString() == "signed char"
    assert family_tag.GetTuple1(0) == 1


def _metadata_test_zone(name: str, z_coordinate: float = 0.0) -> list:
    """Build a triangle zone for CGNS hierarchy metadata tests.

    Args:
        name: Name of the CGNS zone.
        z_coordinate: Constant third coordinate assigned to each point.

    Returns:
        A pyCGNS-style unstructured ``Zone_t`` node.
    """
    return _node(
        name,
        np.array([[3, 1, 0]], dtype=np.int32),
        [
            _node(
                "GridCoordinates",
                None,
                [
                    _node("CoordinateX", np.array([0.0, 1.0, 0.0])),
                    _node("CoordinateY", np.array([0.0, 0.0, 1.0])),
                    _node("CoordinateZ", np.full(3, z_coordinate)),
                ],
                label="GridCoordinates_t",
            ),
            _node(
                "Elements_5",
                np.array([5], dtype=np.int32),
                [
                    _node(
                        "ElementRange",
                        np.array([1, 1], dtype=np.int32),
                        label="IndexRange_t",
                    ),
                    _node("ElementConnectivity", np.array([1, 2, 3])),
                ],
                label="Elements_t",
            ),
            _node("ZoneType", "Unstructured", label="ZoneType_t"),
        ],
        label="Zone_t",
    )


def test_cgns_vtk_round_trip_restores_training_flow_and_element_paths():
    """A pre-existing VertexFields and TRI_3 section retain their CGNS paths."""
    pytest.importorskip("vtk")
    zone = _metadata_test_zone("TrainingZone")
    elements = next(child for child in zone[2] if child[3] == "Elements_t")
    elements[0] = "Elements_TRI_3"
    zone[2].extend(
        [
            _node(
                "VertexFields",
                None,
                [_node("existing_field", np.array([1.0, 2.0, 3.0]))],
                label="FlowSolution_t",
            ),
            _node(
                "CellFields",
                None,
                [
                    _node("GridLocation", "CellCenter", label="GridLocation_t"),
                    _node("cell_field", np.array([4.0])),
                ],
                label="FlowSolution_t",
            ),
        ]
    )
    tree = _node(
        "CGNSTree",
        None,
        [_node("Base", np.array([2, 2]), [zone], label="CGNSBase_t")],
        label="CGNSTree_t",
    )

    grid = cgns_vtk.CGNSTreeToVtk(tree)
    from vtk.util import numpy_support

    distance = numpy_support.numpy_to_vtk(np.array([0.2, 0.3, 0.4]), deep=True)
    distance.SetName("distance_to_boundary")
    grid.GetPointData().AddArray(distance)
    restored = cgns_vtk.VtkToCGNSTree(grid)[2][0][2][0]

    flows = {node[0]: node for node in restored[2] if node[3] == "FlowSolution_t"}
    assert set(flows) == {"VertexFields", "CellFields"}
    assert {
        node[0] for node in flows["VertexFields"][2] if node[3] == "DataArray_t"
    } == {"existing_field", "distance_to_boundary"}
    np.testing.assert_array_equal(
        next(
            node[1] for node in flows["VertexFields"][2] if node[0] == "existing_field"
        ),
        [1.0, 2.0, 3.0],
    )
    assert [node[0] for node in restored[2] if node[3] == "Elements_t"] == [
        "Elements_TRI_3"
    ]


def test_cgns_vtk_names_survive_vtk_serialization():
    """Reserved field data survives transport through a VTK XML grid."""
    vtk = pytest.importorskip("vtk")
    zone = _metadata_test_zone("Zone")
    next(child for child in zone[2] if child[3] == "Elements_t")[0] = "Elements_TRI_3"
    zone[2].append(
        _node(
            "VertexFields",
            None,
            [_node("field", np.array([1.0, 2.0, 3.0]))],
            label="FlowSolution_t",
        )
    )
    base = _node("Base", np.array([2, 2]), [zone], label="CGNSBase_t")
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetWriteToOutputString(True)
    writer.SetInputData(cgns_vtk.CGNSBaseToVtk(base))
    assert writer.Write() == 1
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.ReadFromInputStringOn()
    reader.SetInputString(writer.GetOutputString())
    reader.Update()

    restored = cgns_vtk.VtkToCGNSTree(reader.GetOutput())[2][0][2][0]
    assert "VertexFields" in [node[0] for node in restored[2]]
    assert "Elements_TRI_3" in [node[0] for node in restored[2]]


def test_cgns_vtk_round_trip_ambiguous_flow_names_use_generated_name():
    """Two vertex solutions cannot map unambiguously to one VTK point data set."""
    pytest.importorskip("vtk")
    zone = _metadata_test_zone("Zone")
    for name in ("First", "Second"):
        zone[2].append(
            _node(
                name,
                None,
                [_node(name.lower(), np.array([1.0, 2.0, 3.0]))],
                label="FlowSolution_t",
            )
        )
    base = _node("Base", np.array([2, 2]), [zone], label="CGNSBase_t")

    restored = cgns_vtk.VtkToCGNSTree(cgns_vtk.CGNSBaseToVtk(base))[2][0][2][0]
    assert [node[0] for node in restored[2] if node[3] == "FlowSolution_t"] == [
        "VertexData"
    ]


def test_cgns_vtk_round_trip_ambiguous_element_names_use_generated_name():
    """Separate same-type sections merged into VTK cannot retain both names."""
    pytest.importorskip("vtk")
    zone = _metadata_test_zone("Zone")
    first = next(child for child in zone[2] if child[3] == "Elements_t")
    first[0] = "FirstTriangles"
    second = _node(
        "SecondTriangles",
        np.array([5], dtype=np.int32),
        [
            _node("ElementRange", np.array([2, 2]), label="IndexRange_t"),
            _node("ElementConnectivity", np.array([1, 3, 2])),
        ],
        label="Elements_t",
    )
    zone[2].append(second)
    base = _node("Base", np.array([2, 2]), [zone], label="CGNSBase_t")

    restored = cgns_vtk.VtkToCGNSTree(cgns_vtk.CGNSBaseToVtk(base))[2][0][2][0]
    assert [node[0] for node in restored[2] if node[3] == "Elements_t"] == [
        "Elements_5"
    ]


def test_cgns_vtk_round_trip_preserves_base_dimensions_and_names():
    """Grid metadata restores base dimensions, base name, and zone name."""
    pytest.importorskip("vtk")
    tree = _node(
        "CGNSTree",
        None,
        [
            _node(
                "SurfaceBase",
                np.array([2, 3], dtype=np.int32),
                [_metadata_test_zone("SurfaceZone", z_coordinate=2.0)],
                label="CGNSBase_t",
            )
        ],
        label="CGNSTree_t",
    )

    vtk_grid = cgns_vtk.CGNSTreeToVtk(tree)
    field_data = vtk_grid.GetFieldData()
    assert field_data.GetArray(cgns_vtk.PLAID_CGNS_BASE_NAME) is not None
    assert field_data.GetArray(cgns_vtk.PLAID_CGNS_BASE_DIMENSIONS) is not None
    assert field_data.GetArray(cgns_vtk.PLAID_CGNS_ZONE_NAME) is not None

    restored = cgns_vtk.VtkToCGNSTree(vtk_grid)

    assert [base[0] for base in restored[2]] == ["SurfaceBase"]
    np.testing.assert_array_equal(restored[2][0][1], np.array([2, 3]))
    restoredZone = restored[2][0][2][0]
    assert restoredZone[0] == "SurfaceZone"
    gridCoordinates = next(
        child for child in restoredZone[2] if child[3] == "GridCoordinates_t"
    )
    assert [coordinate[0] for coordinate in gridCoordinates[2]] == [
        "CoordinateX",
        "CoordinateY",
        "CoordinateZ",
    ]
    np.testing.assert_array_equal(gridCoordinates[2][2][1], np.full(3, 2.0))


def test_stored_planar_base_dimensions_override_legacy_third_coordinate():
    """Stored physical dimension two suppresses the legacy third coordinate."""
    pytest.importorskip("vtk")
    tree = _node(
        "CGNSTree",
        None,
        [
            _node(
                "PlanarBase",
                np.array([2, 2], dtype=np.int32),
                [_metadata_test_zone("PlanarZone", z_coordinate=7.0)],
                label="CGNSBase_t",
            )
        ],
        label="CGNSTree_t",
    )

    vtk_grid = cgns_vtk.CGNSTreeToVtk(tree)
    restored = cgns_vtk.VtkToCGNSTree(vtk_grid, ensure_3D_points=True)
    restoredZone = restored[2][0][2][0]
    gridCoordinates = next(
        child for child in restoredZone[2] if child[3] == "GridCoordinates_t"
    )

    np.testing.assert_array_equal(restored[2][0][1], np.array([2, 2]))
    assert [coordinate[0] for coordinate in gridCoordinates[2]] == [
        "CoordinateX",
        "CoordinateY",
    ]


def test_cgns_vtk_round_trip_groups_zones_by_stored_base_metadata():
    """Leaf-grid metadata reconstructs multiple bases from VTK multiblocks."""
    pytest.importorskip("vtk")
    tree = _node(
        "CGNSTree",
        None,
        [
            _node(
                "SurfaceBase",
                np.array([2, 3], dtype=np.int32),
                [
                    _metadata_test_zone("SurfaceA"),
                    _metadata_test_zone("SurfaceB", z_coordinate=1.0),
                ],
                label="CGNSBase_t",
            ),
            _node(
                "PlanarBase",
                np.array([2, 2], dtype=np.int32),
                [_metadata_test_zone("PlanarZone")],
                label="CGNSBase_t",
            ),
        ],
        label="CGNSTree_t",
    )

    vtk_multiblock = cgns_vtk.CGNSTreeToVtk(tree)
    restored = cgns_vtk.VtkToCGNSTree(vtk_multiblock)

    assert [base[0] for base in restored[2]] == ["SurfaceBase", "PlanarBase"]
    np.testing.assert_array_equal(restored[2][0][1], np.array([2, 3]))
    np.testing.assert_array_equal(restored[2][1][1], np.array([2, 2]))
    assert [zone[0] for zone in restored[2][0][2]] == ["SurfaceA", "SurfaceB"]
    assert [zone[0] for zone in restored[2][1][2]] == ["PlanarZone"]


def _chars(text):
    return np.array(list(text), dtype="S1")


def _structured_test_zone(name, shape):
    """Return a structured zone with X varying fastest and one field per location."""
    axes = [np.arange(size, dtype=np.float64) for size in reversed(shape)]
    coordinates = [axis.ravel() for axis in np.meshgrid(*axes, indexing="ij")][::-1]
    return _node(
        name,
        np.array([[size, size - 1, 0] for size in shape], dtype=np.int32),
        [
            _node(
                "GridCoordinates",
                None,
                [
                    _node(f"Coordinate{axis}", values)
                    for axis, values in zip("XYZ", coordinates, strict=False)
                ],
                label="GridCoordinates_t",
            ),
            _node("ZoneType", _chars("Structured"), label="ZoneType_t"),
            *[
                _node(
                    f"{location}Fields",
                    None,
                    [
                        _node("GridLocation", _chars(location), label="GridLocation_t"),
                        _node("field", np.arange(size, dtype=np.float64)),
                    ],
                    label="FlowSolution_t",
                )
                for location, size in (
                    ("Vertex", np.prod(shape)),
                    ("CellCenter", np.prod(np.array(shape) - 1)),
                )
            ],
        ],
        label="Zone_t",
    )


@pytest.mark.parametrize("shape", [(3, 4), (3, 4, 5)])
def test_cgns_vtk_round_trip_preserves_structured_cells(shape):
    """Structured zones keep their dimensions, coordinates, and fields."""
    pytest.importorskip("vtk")
    dimension = np.array([len(shape)] * 2, dtype=np.int32)
    base = _node(
        "Base", dimension, [_structured_test_zone("Zone", shape)], label="CGNSBase_t"
    )
    tree = _node("CGNSTree", None, [base], label="CGNSTree_t")

    grid = cgns_vtk.CGNSTreeToVtk(tree)
    restored = cgns_vtk.VtkToCGNSTree(grid)

    assert compare_cgns_trees(tree, restored)
    exported = cgns_vtk.CGNSTreeToVtk(restored)
    assert grid.GetNumberOfCells() == np.prod(np.array(shape) - 1)
    assert exported.GetNumberOfCells() == grid.GetNumberOfCells()


def _tagged_structured_tree(shape, flat):
    """Return a structured tree whose fields encode the position of their support.

    Args:
        shape: Number of vertices along each index.
        flat: Whether coordinates are 1D (first index fastest) or have shape ``shape``.
    """
    order = "F" if flat else "C"
    weights = np.array([1.0, 10.0, 100.0])[: len(shape)]
    dimension = len(shape)
    flows, conditions = [], []
    for location, sizes, shift in (
        ("Vertex", np.array(shape), 0.0),
        ("CellCenter", np.array(shape) - 1, 0.5),
    ):
        indices = np.indices(sizes)
        code = np.tensordot(weights, indices + shift, axes=1)
        flows.append(
            _node(
                f"{location}Flow",
                None,
                [
                    _node("GridLocation", location, label="GridLocation_t"),
                    _node("flat", code.ravel(order=order)),
                    _node("grid", code),
                ],
                label="FlowSolution_t",
            )
        )
        # Second layer along the first index, and two single supports.
        layer = np.array([[2, 2], *([1, size] for size in sizes[1:])])
        pair = np.array([[1, 2], *([size, 1] for size in sizes[1:])])
        linear = np.ravel_multi_index(tuple(pair - 1), sizes, order=order) + 1
        for name, value, label in (
            ("range", layer, "IndexRange_t"),
            ("list", pair, "IndexArray_t"),
            ("linear", linear.reshape((1, -1)), "IndexArray_t"),
        ):
            conditions.append(
                _node(
                    f"{location}_{name}",
                    "Null",
                    [
                        _node("Indices", value, label=label),
                        _node("GridLocation", location, label="GridLocation_t"),
                    ],
                    label="BC_t",
                )
            )
    coordinates = [
        _node(f"Coordinate{axis}", values.ravel(order="F") if flat else values)
        for axis, values in zip("XYZ", np.indices(shape).astype(float), strict=False)
    ]
    zone = _node(
        "Zone",
        np.array([[size, size - 1, 0] for size in shape], dtype=np.int32),
        [
            _node("GridCoordinates", None, coordinates, label="GridCoordinates_t"),
            _node("ZoneType", "Structured", label="ZoneType_t"),
            *flows,
            _node("ZoneBC", None, conditions, label="ZoneBC_t"),
        ],
        label="Zone_t",
    )
    base = _node("Base", np.array([dimension] * 2), [zone], label="CGNSBase_t")
    return _node("CGNSTree", None, [base], label="CGNSTree_t")


def _check_tagged_structured_grid(grid, shape):
    """Check the geometry of all points and cells, then fields and tags against it."""
    from vtkmodules.util.numpy_support import vtk_to_numpy

    dimension = len(shape)
    weights = np.array([1.0, 10.0, 100.0])[:dimension]
    points = vtk_to_numpy(grid.GetPoints().GetData())[:, :dimension]
    corners = [
        points[[ids.GetId(i) for i in range(ids.GetNumberOfIds())]]
        for ids in (
            grid.GetCell(cell).GetPointIds() for cell in range(grid.GetNumberOfCells())
        )
    ]
    # Each cell is a unit square or cube, and the cells tile the grid.
    for cell in corners:
        assert len(np.unique(cell, axis=0)) == len(cell) == 2**dimension
        np.testing.assert_array_equal(np.ptp(cell, axis=0), np.ones(dimension))
    centers = np.array([cell.mean(axis=0) for cell in corners])
    assert len(np.unique(centers, axis=0)) == np.prod(np.array(shape) - 1)

    for location, data, positions, shift in (
        ("Vertex", grid.GetPointData(), points, 0.0),
        ("CellCenter", grid.GetCellData(), centers, 0.5),
    ):
        for name in ("flat", "grid"):
            values = vtk_to_numpy(data.GetArray(name))
            np.testing.assert_array_equal(values, positions @ weights)
        last = np.array(shape[1:]) - 1 - shift
        first = np.full(dimension - 1, shift)
        pair = {(shift, *last), (1 + shift, *first)}
        layer = {tuple(p) for p in positions if p[0] == 1 + shift}
        for name, expected in (("range", layer), ("list", pair), ("linear", pair)):
            mask = vtk_to_numpy(data.GetArray(f"{location}_{name}")) != 0
            assert {tuple(p) for p in positions[mask]} == expected


@pytest.mark.parametrize("flat", [True, False], ids=["flat", "grid"])
@pytest.mark.parametrize("shape", [(3, 4), (4, 3), (3, 4, 5)])
def test_structured_zone_keeps_geometry_fields_and_tags(shape, flat):
    """Both coordinate layouts give the same VTK grid, also after a round trip."""
    pytest.importorskip("vtk")
    grid = cgns_vtk.CGNSTreeToVtk(_tagged_structured_tree(shape, flat))
    _check_tagged_structured_grid(grid, shape)

    restored = cgns_vtk.VtkToCGNSTree(grid, ensure_3D_points=len(shape) == 3)
    coordinates = restored[2][0][2][0][2][0][2]
    expected = np.indices(shape).astype(float)
    for node, values in zip(coordinates, expected, strict=True):
        np.testing.assert_array_equal(node[1], values.ravel(order="F"))
    _check_tagged_structured_grid(cgns_vtk.CGNSTreeToVtk(restored), shape)


def test_structured_zone_ignores_face_tags():
    """Face indices of a structured zone do not number its cells."""
    pytest.importorskip("vtk")
    tree = _tagged_structured_tree((3, 4), flat=True)
    condition = tree[2][0][2][0][2][-1][2][-1]
    condition[2][-1][1] = "FaceCenter"
    grid = cgns_vtk.CGNSTreeToVtk(tree)
    assert grid.GetCellData().HasArray("CellCenter_list")
    assert not grid.GetCellData().HasArray(condition[0])


@pytest.mark.parametrize(
    ("dimensions", "expected"),
    [((3, 1, 4), [[3, 2, 0], [4, 3, 0]]), ((1, 1, 1), [[1, 0, 0]])],
)
def test_vtk_to_cgns_tree_keeps_only_active_structured_axes(dimensions, expected):
    """Flat axes are dropped, but a single-point grid keeps one row."""
    vtk = pytest.importorskip("vtk")
    grid = vtk.vtkStructuredGrid()
    grid.SetDimensions(dimensions)
    points = vtk.vtkPoints()
    points.SetNumberOfPoints(int(np.prod(dimensions)))
    grid.SetPoints(points)

    assert cgns_vtk.VtkToCGNSTree(grid)[2][0][2][0][1].tolist() == expected


@pytest.mark.parametrize(
    "zones_per_base", [(1,), (2,), (1, 1), (2, 1)], ids=lambda zones: f"zones{zones}"
)
def test_cgns_vtk_round_trip_preserves_globals(zones_per_base):
    """Numeric and string globals survive for any number of bases and zones."""
    pytest.importorskip("vtk")
    global_base = _node(
        "Global",
        None,
        [
            _node("pressure", np.array([1.5])),
            _node("matrix", np.asfortranarray(np.arange(6).reshape(2, 3))),
            _node("label", np.array(list("two words"), dtype="|S1")),
            _node("accent", np.frombuffer("\u00e9t\u00e9".encode(), dtype="|S1")),
        ],
        label="CGNSBase_t",
    )
    bases = [
        _node(
            f"Base{index}",
            np.array([2, 2], dtype=np.int32),
            [_structured_test_zone(f"Zone{zone}", (3, 4)) for zone in range(count)],
            label="CGNSBase_t",
        )
        for index, count in enumerate(zones_per_base)
    ]
    tree = _node("CGNSTree", None, [global_base, *bases], label="CGNSTree_t")

    restored = cgns_vtk.VtkToCGNSTree(cgns_vtk.CGNSTreeToVtk(tree))

    assert compare_cgns_trees(tree, restored)


@pytest.mark.parametrize("times", [[0.0], [0.0, 1.5]])
def test_cgns_vtk_round_trip_keeps_global_names(times):
    """The nodes of the Global base that are not globals do not become globals."""
    pytest.importorskip("vtk")
    from plaid import Sample

    sample, restored = Sample(), Sample()
    for time in times:
        sample.init_base(2, 2, "Base", time=time)
        sample.get_base("Base", time=time)[2].append(
            _structured_test_zone("Zone", (3, 4))
        )
        sample.add_global("g", 1.0, time=time)
        vtk_object = cgns_vtk.CGNSTreeToVtk(sample.get_tree(time))
        restored.add_tree(cgns_vtk.VtkToCGNSTree(vtk_object), time=time)

    assert restored.get_all_time_values() == times
    for time in [None, *times]:
        assert restored.get_global_names(time=time) == ["g"]


class _TwoQuadsFromVtk:
    """Picklable constructor of samples whose mesh comes from VTK."""

    def __call__(self, index):
        import vtk

        from plaid import Sample

        grid = vtk.vtkUnstructuredGrid()
        points = vtk.vtkPoints()
        for x, y in [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]:
            points.InsertNextPoint(x, y, 0)
        grid.SetPoints(points)
        quads = [[0, 1, 4, 3], [1, 2, 5, 4]]
        for quad in quads if index == 0 else quads[::-1]:
            grid.InsertNextCell(vtk.VTK_QUAD, 4, quad)
        for name, values in (("p", [1.5 + index, 2.5]), ("tag", [0, 1])):
            array = vtk.vtkDoubleArray() if name == "p" else vtk.vtkSignedCharArray()
            array.SetName(name)
            for value in values:
                array.InsertNextValue(value)
            grid.GetCellData().AddArray(array)
        sample = Sample()
        sample.add_tree(cgns_vtk.VtkToCGNSTree(grid))
        return sample


@pytest.mark.parametrize("backend", [None, "cgns", "zarr", "hf_datasets"])
def test_connectivity_from_vtk_survives_saving(tmp_path, backend):
    """VTK gives cells as longlong, which pyCGNS does not write."""
    pytest.importorskip("vtk")
    from plaid import Sample
    from plaid.storage import init_from_disk, save_to_disk

    if backend is None:
        for index in range(2):
            _TwoQuadsFromVtk()(index).save_to_dir(tmp_path / str(index))
        samples = [Sample.load_from_dir(tmp_path / str(index)) for index in range(2)]
    else:
        ids = {"train": [0, 1]}
        save_to_disk(tmp_path / "ds", _TwoQuadsFromVtk(), ids, backend=backend)
        datasets, converters = init_from_disk(tmp_path / "ds")
        samples = [
            converters["train"].to_plaid(datasets["train"], index) for index in range(2)
        ]

    # ``get_elements`` counts nodes from 0
    quads = [[0, 1, 4, 3], [1, 2, 5, 4]]
    assert samples[0].get_elements()["QUAD_4"].tolist() == quads
    assert samples[1].get_elements()["QUAD_4"].tolist() == quads[::-1]
    # The samples that never went through the disk are used the same way.
    for index, sample in enumerate([*samples, *map(_TwoQuadsFromVtk(), range(2))]):
        assert sample.get_field("p", "CellCenter").tolist() == [1.5 + index % 2, 2.5]
        assert sample.get_zone_type() == "Unstructured"
        assert sample.get_element_tags()["tag_ZSR"].tolist() == [1]
        assert str(sample) == "Sample(0 globals, 1 timestamp, 1 field)"


def test_vtk_to_cgns_tree_skips_strings_without_cgns_equivalent():
    """Field-data strings that are not single ASCII characters stay ignored."""
    vtk = pytest.importorskip("vtk")
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(vtk.vtkPoints())
    for name, value in (("word", "left"), ("accent", "\u00e9")):
        array = vtk.vtkStringArray()
        array.SetName(name)
        array.InsertNextValue(value)
        grid.GetFieldData().AddArray(array)

    assert [base[0] for base in cgns_vtk.VtkToCGNSTree(grid)[2]] == ["Base_2_2"]


@pytest.mark.parametrize("grid_coordinates", [False, True])
def test_structured_tags_read_by_sample_after_vtk_round_trip(grid_coordinates):
    """Sample reads the linear point lists written by VtkToCGNSTree."""
    import CGNS.PAT.cgnslib as CGL

    from plaid import Sample

    x, y = np.meshgrid(np.arange(3.0), np.arange(4.0), indexing="ij")
    tree = CGL.newCGNSTree()
    base = CGL.newCGNSBase(tree, "Base_2_2", 2, 2)
    zone = CGL.newZone(
        base, "Zone", np.array([[3, 2, 0], [4, 3, 0]], order="F"), "Structured"
    )
    grid = CGL.newGridCoordinates(zone, "GridCoordinates")
    for name, values in (("CoordinateX", x), ("CoordinateY", y)):
        values = np.asfortranarray(values)
        CGL.newDataArray(
            grid, name, values if grid_coordinates else values.ravel(order="F")
        )
    points = ["PointRange", np.array([[3, 3], [1, 4]], order="F"), [], "IndexRange_t"]
    boundary = ["imax", None, [points], "BC_t"]
    zone[2].append(["ZoneBC", None, [boundary], "ZoneBC_t"])

    for current in (tree, cgns_vtk.VtkToCGNSTree(cgns_vtk.CGNSTreeToVtk(tree))):
        sample = Sample()
        sample.add_tree(current, time=0.0)
        tags = sample.get_nodal_tags(base="Base_2_2", time=0.0)["imax"]
        nodes = sample.get_nodes(base="Base_2_2", time=0.0)[tags]
        assert sorted(map(tuple, nodes[:, :2])) == [(2.0, j) for j in range(4)]


# Node numbering of the CGNS standard (SIDS, "Unstructured Grid Element
# Numbering Conventions"), written as the 1-based corners whose mean gives the
# position of each node after the corners.
_WEDGE_CORNERS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)]
_WEDGE_EDGES = [(1, 2), (2, 3), (3, 1), (1, 4), (2, 5), (3, 6), (4, 5), (5, 6), (6, 4)]
_WEDGE_QUADS = [(1, 2, 5, 4), (2, 3, 6, 5), (3, 1, 4, 6)]
_HEXA_CORNERS = [
    *((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
    *((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
]
_HEXA_EDGES = [
    *((1, 2), (2, 3), (3, 4), (4, 1)),
    *((1, 5), (2, 6), (3, 7), (4, 8)),
    *((5, 6), (6, 7), (7, 8), (8, 5)),
]
_HEXA_FACES = [
    *((1, 4, 3, 2), (1, 2, 6, 5), (2, 3, 7, 6)),
    *((3, 4, 8, 7), (1, 5, 8, 4), (5, 6, 7, 8)),
]
_HEXA_CENTRE = [(1, 2, 3, 4, 5, 6, 7, 8)]


@pytest.mark.parametrize(
    ("cgns_type", "corners", "other_nodes"),
    [
        pytest.param(15, _WEDGE_CORNERS, _WEDGE_EDGES, id="PENTA_15"),
        pytest.param(16, _WEDGE_CORNERS, _WEDGE_EDGES + _WEDGE_QUADS, id="PENTA_18"),
        pytest.param(18, _HEXA_CORNERS, _HEXA_EDGES, id="HEXA_20"),
        pytest.param(
            19, _HEXA_CORNERS, _HEXA_EDGES + _HEXA_FACES + _HEXA_CENTRE, id="HEXA_27"
        ),
    ],
)
def test_quadratic_cell_nodes_keep_their_position(cgns_type, corners, other_nodes):
    """Each node is where the CGNS and VTK numberings expect it, both ways."""
    vtk = pytest.importorskip("vtk")
    from vtk.util import numpy_support

    corners = np.array(corners, dtype=float)
    middles = [corners[np.array(nodes) - 1].mean(axis=0) for nodes in other_nodes]
    cgns_points = np.vstack([corners, middles])
    count = len(cgns_points)

    zone = _metadata_test_zone("Zone")
    zone[1] = np.array([[count, 1, 0]], dtype=np.int32)
    grid_coordinates, elements, _ = zone[2]
    for node, values in zip(grid_coordinates[2], cgns_points.T, strict=True):
        node[1] = values.copy()
    elements[1] = np.array([cgns_type], dtype=np.int32)
    elements[2][1][1] = np.arange(1, count + 1)
    base = _node("Base_3_3", np.array([3, 3]), [zone], label="CGNSBase_t")
    tree = _node("CGNSTree", None, [base], label="CGNSTree_t")

    cell = cgns_vtk.CGNSTreeToVtk(tree).GetCell(0)
    assert cell.GetNumberOfPoints() == count
    parametric = np.array([cell.GetParametricCoords()[i] for i in range(3 * count)])
    vtk_points = parametric.reshape(-1, 3)
    converted = [cell.GetPoints().GetPoint(i) for i in range(count)]
    np.testing.assert_allclose(converted, vtk_points)

    # The way back starts from a cell built by VTK alone.
    grid = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(vtk_points, deep=True))
    grid.SetPoints(points)
    grid.InsertNextCell(cell.GetCellType(), count, range(count))
    tree = cgns_vtk.VtkToCGNSTree(grid, ensure_3D_points=True)
    zone = tree[2][-1][2][0]
    nodes = {child[0]: child for child in zone[2]}
    coordinates = np.transpose([node[1] for node in nodes["GridCoordinates"][2]])
    (elements,) = [child for child in zone[2] if child[3] == "Elements_t"]
    assert elements[1][0] == cgns_type
    (connectivity,) = [c[1] for c in elements[2] if c[0] == "ElementConnectivity"]
    np.testing.assert_allclose(coordinates[connectivity - 1], cgns_points)


def _cell_centers(sample):
    """Return the mean position of the nodes of each cell, in CGNS order."""
    nodes = sample.get_nodes()
    return np.concatenate(
        [nodes[cells].mean(axis=1) for cells in sample.get_elements().values()]
    )


@pytest.mark.parametrize(
    ("cell_types", "boundary"),
    [
        pytest.param([9, 5, 9], [], id="2D"),
        pytest.param([5, 3, 9, 3, 5], [1, 3], id="2D-edges"),
        pytest.param([12, 10, 13, 10, 12, 14], [], id="3D"),
        pytest.param([10, 5, 12, 9, 10, 5], [1, 3, 5], id="3D-faces"),
    ],
)
def test_cell_data_follow_their_cells(cell_types, boundary):
    """Cell fields and tags stay at the same position when VTK mixes cell types."""
    vtk = pytest.importorskip("vtk")
    from vtk.util import numpy_support

    from plaid import Sample

    sizes = {3: 2, 5: 3, 9: 4, 10: 4, 12: 8, 13: 6, 14: 5}
    grid = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    positions = np.random.default_rng(0).random((sum(sizes[t] for t in cell_types), 3))
    for position in positions:
        points.InsertNextPoint(position)
    grid.SetPoints(points)
    centers, start = [], 0
    for cell_type in cell_types:
        ids = range(start, start + sizes[cell_type])
        grid.InsertNextCell(cell_type, len(ids), list(ids))
        centers.append(positions[list(ids)].mean(axis=0))
        start += len(ids)
    centers = np.array(centers)
    selected = boundary or [1]
    mask = np.isin(np.arange(len(cell_types)), selected).astype(np.int8)
    for name, values in (("x", centers[:, 0]), ("center", centers), ("tag", mask)):
        array = numpy_support.numpy_to_vtk(values, deep=True)
        array.SetName(name)
        grid.GetCellData().AddArray(array)

    sample = Sample()
    sample.add_tree(cgns_vtk.VtkToCGNSTree(grid, ensure_3D_points=True))

    cgns_centers = _cell_centers(sample)
    assert not np.allclose(cgns_centers, centers)  # CGNS groups cells by type
    np.testing.assert_allclose(
        sample.get_field("center", "CellCenter"), cgns_centers, atol=1e-6
    )
    np.testing.assert_allclose(
        sample.get_field("x", "CellCenter"), cgns_centers[:, 0], atol=1e-6
    )
    tag = sample.get_element_tags()["tag" if boundary else "tag_ZSR"]
    np.testing.assert_allclose(
        sorted(cgns_centers[tag].tolist()),
        sorted(centers[selected].tolist()),
        atol=1e-6,
    )

    # And back: CGNSTreeToVtk keeps the CGNS order of the cells.
    restored = cgns_vtk.CGNSTreeToVtk(sample.get_tree())
    cells = restored.GetCellData()
    for index in range(len(cell_types)):
        nodes = numpy_support.vtk_to_numpy(
            restored.GetCell(index).GetPoints().GetData()
        )
        np.testing.assert_allclose(
            cells.GetArray("center").GetTuple(index), nodes.mean(0), atol=1e-6
        )


def _two_section_zone():
    """Return a unit square cut in two triangles, whose sections are in reverse order."""
    zone = _metadata_test_zone("Zone")
    zone[1] = np.array([[4, 2, 0]], dtype=np.int32)
    coordinates, first, _ = zone[2]
    for node, values in zip(
        coordinates[2], [[0.0, 1, 1, 0], [0.0, 0, 1, 1], [0.0] * 4], strict=True
    ):
        node[1] = np.array(values)
    second = _node(
        "last",
        np.array([5], dtype=np.int32),
        [
            _node("ElementRange", np.array([2, 2]), label="IndexRange_t"),
            _node("ElementConnectivity", np.array([1, 3, 4])),
        ],
        label="Elements_t",
    )
    zone[2].insert(zone[2].index(first), second)
    return zone


def _solution(location, name, values):
    return _node(
        f"{location}Fields",
        None,
        [
            _node("GridLocation", _chars(location), label="GridLocation_t"),
            _node(name, values),
        ],
        label="FlowSolution_t",
    )


def _bc(name, indices, location):
    return _node(
        name,
        None,
        [
            _node("PointList", np.array([indices]), label="IndexArray_t"),
            _node("GridLocation", _chars(location), label="GridLocation_t"),
        ],
        label="BC_t",
    )


def _tree(zone, **global_values):
    bases = [_node("Base", np.array([2, 2]), [zone], label="CGNSBase_t")]
    if global_values:
        nodes = [_node(name, value) for name, value in global_values.items()]
        bases.append(_node("Global", None, nodes, label="CGNSBase_t"))
    return _node("CGNSTree", None, bases, label="CGNSTree_t")


def test_cell_fields_follow_element_numbers():
    """The first value of a cell field is the one of element 1, stored last here."""
    pytest.importorskip("vtk")
    from vtk.util import numpy_support

    zone = _two_section_zone()
    zone[2].append(_solution("CellCenter", "number", np.array([1.0, 2.0])))
    grid = cgns_vtk.CGNSTreeToVtk(_tree(zone))

    numbers = numpy_support.vtk_to_numpy(grid.GetCellData().GetArray("number"))
    cells = {
        number: [grid.GetCell(cell).GetPointId(i) for i in range(3)]
        for cell, number in enumerate(numbers.tolist())
    }
    assert cells == {1.0: [0, 1, 2], 2.0: [0, 2, 3]}


@pytest.mark.parametrize("location", ["Vertex", "CellCenter"])
def test_field_and_tags_of_the_same_name_are_kept(location, caplog):
    """Tags are merged with each other, but not with a field."""
    pytest.importorskip("vtk")
    from vtk.util import numpy_support

    values = np.array([1.5, 0.0, 2.5, 0.0])[: 4 if location == "Vertex" else 2]
    zone = _two_section_zone()
    zone[2].append(_solution(location, "wall", values))
    region = _bc("wall_ZSR", [1], location)
    region[3] = "ZoneSubRegion_t"
    boundary = _node("ZoneBC", None, [_bc("wall", [2], location)], label="ZoneBC_t")
    zone[2] += [boundary, region]

    grid = cgns_vtk.CGNSTreeToVtk(_tree(zone))
    data = grid.GetPointData() if location == "Vertex" else grid.GetCellData()

    assert data.GetNumberOfArrays() == 2
    field = numpy_support.vtk_to_numpy(data.GetArray("wall"))
    tag = numpy_support.vtk_to_numpy(data.GetArray("wall_tag"))
    assert field.tolist() == values.tolist()
    assert tag.tolist() == [1, 1, 0, 0][: len(values)]
    assert "'wall' has the name of a field" in caplog.text


def test_big_endian_arrays_keep_their_values():
    pytest.importorskip("vtk")
    from vtk.util import numpy_support

    zone = _two_section_zone()
    zone[2].append(_solution("Vertex", "p", np.array([1, 2, 3, 4], dtype=">f8")))
    grid = cgns_vtk.CGNSTreeToVtk(_tree(zone, g=np.array([5, 6], dtype=">i4")))

    for data, name, expected in [
        (grid.GetPointData(), "p", [1.0, 2.0, 3.0, 4.0]),
        (grid.GetFieldData(), "g", [5, 6]),
    ]:
        assert numpy_support.vtk_to_numpy(data.GetArray(name)).tolist() == expected


@pytest.mark.parametrize(
    "value",
    [np.ones((2, 2, 2)), np.array([1j]), np.array([[b"a", b"b"]])],
    ids=["3D", "complex", "text-table"],
)
def test_unsupported_arrays_are_ignored_with_a_warning(value, caplog):
    """The mesh and the other values are still displayed."""
    pytest.importorskip("vtk")
    zone = _two_section_zone()
    zone[2].append(_solution("Vertex", "wave", np.arange(4) * 1j))
    grid = cgns_vtk.CGNSTreeToVtk(_tree(zone, bad=value, good=np.array([2.0])))

    assert grid.GetNumberOfCells() == 2
    assert grid.GetPointData().GetArray("wave") is None
    assert grid.GetFieldData().GetAbstractArray("bad") is None
    assert grid.GetFieldData().GetArray("good").GetTuple1(0) == 2.0
    assert "'bad' is ignored" in caplog.text and "'wave' is ignored" in caplog.text


def test_point_and_edge_tags_of_the_same_name_can_be_saved(tmp_path):
    """CGNS siblings need distinct names, VTK arrays of points and cells do not."""
    vtk = pytest.importorskip("vtk")
    from plaid import Sample

    grid = vtk.vtkUnstructuredGrid()
    points = vtk.vtkPoints()
    for point in [(0, 0, 0), (1, 0, 0), (0, 1, 0)]:
        points.InsertNextPoint(point)
    grid.SetPoints(points)
    grid.InsertNextCell(vtk.VTK_TRIANGLE, 3, [0, 1, 2])
    grid.InsertNextCell(vtk.VTK_LINE, 2, [0, 1])
    for data, mask in ((grid.GetPointData(), [1, 1, 0]), (grid.GetCellData(), [0, 1])):
        array = vtk.vtkSignedCharArray()
        array.SetName("wall")
        for value in mask:
            array.InsertNextValue(value)
        data.AddArray(array)

    sample = Sample()
    sample.add_tree(cgns_vtk.VtkToCGNSTree(grid))
    sample.save_to_dir(tmp_path / "sample")
    loaded = Sample.load_from_dir(tmp_path / "sample")

    assert loaded.get_nodal_tags()["wall"].tolist() == [0, 1]
    assert loaded.get_element_tags()["wall_EdgeCenter"].tolist() == [1]
    restored = cgns_vtk.CGNSTreeToVtk(loaded.get_tree())
    tags = restored.GetCellData().GetArray("wall")
    assert [tags.GetTuple1(i) for i in range(2)] == [0, 1]
