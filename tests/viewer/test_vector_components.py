"""Exercise vector component selection with real VTK arrays and mappers."""

import numpy as np
import pytest
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from plaid.viewer.trame_app import server as srv


def _dataset(offset: float = 0.0):
    """Return a triangle carrying named point and unnamed cell vectors."""
    points = vtk.vtkPoints()
    for point in ((0, 0, 0), (1, 0, 0), (0, 1, 0)):
        points.InsertNextPoint(*point)
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(points)
    triangle = vtk.vtkTriangle()
    for index in range(3):
        triangle.GetPointIds().SetId(index, index)
    grid.InsertNextCell(triangle.GetCellType(), triangle.GetPointIds())
    array = numpy_to_vtk(
        np.array([[-3, 4, 0], [0, -2, 0], [1, 0, 0]], dtype=float) + offset,
        deep=True,
    )
    array.SetName("U")
    for index, name in enumerate(("x", "y", "dummy")):
        array.SetComponentName(index, name)
    grid.GetPointData().AddArray(array)
    cell = numpy_to_vtk(np.array([[-4.0, 2.0]]), deep=True)
    cell.SetName("force")
    grid.GetCellData().AddArray(cell)
    return grid


def test_component_options_and_multiblock_ranges():
    """Expose real components, hide padding, and aggregate signed ranges."""
    blocks = vtk.vtkMultiBlockDataSet()
    blocks.SetBlock(0, _dataset())
    blocks.SetBlock(1, _dataset(-1))
    assert srv._list_point_and_cell_fields(blocks) == (
        ["U", "U_x", "U_y"],
        ["force", "force_0", "force_1"],
    )
    assert srv._compute_field_range(blocks, "U_x", "point") == (-4, 1)
    assert srv._compute_field_range(blocks, "U_y", "point") == (-3, 4)
    assert srv._compute_field_range(blocks, "force_0", "cell") == (-4, -4)
    assert srv._compute_field_range(blocks, "U", "point") == (1, 26**0.5)
    assert srv._compute_field_range(blocks, "absent", "point") == (0, 1)
    assert srv._resolve_field_selection(blocks, "U_y", "point") == ("U", 1)
    assert srv._resolve_field_selection(blocks, "absent", "point") == ("absent", -1)
    assert srv._resolve_field_selection(None, "U", "point") == ("U", -1)


def test_non_numeric_arrays_do_not_create_components():
    """Keep string array names without attempting numeric component access."""
    attributes = vtk.vtkPointData()
    strings = vtk.vtkStringArray()
    strings.SetName("labels")
    strings.InsertNextValue("triangle")
    attributes.AddArray(strings)
    assert srv._field_array_options(attributes) == {"labels": ("labels", -1)}


def test_native_names_take_precedence():
    """Do not replace a real scalar with a generated component alias."""
    grid = _dataset()
    scalar = numpy_to_vtk(np.array([10.0, 11.0, 12.0]), deep=True)
    scalar.SetName("U_x")
    grid.GetPointData().AddArray(scalar)
    assert srv._field_array_options(grid.GetPointData())["U_x"] == ("U_x", -1)
    assert srv._compute_field_range(grid, "U_x", "point") == (10, 12)


@pytest.mark.parametrize(
    "association,field,source,component",
    [
        ("point", "U_x", "U", 0),
        ("point", "U_y", "U", 1),
        ("cell", "force_1", "force", 1),
    ],
)
def test_mapper_component_and_magnitude(association, field, source, component):
    """Select signed components and reset magnitude mode when switching back."""
    producer = vtk.vtkTrivialProducer()
    producer.SetOutput(_dataset())
    pipeline = srv._VtkPipeline.__new__(srv._VtkPipeline)
    pipeline.reader = producer
    pipeline.mapper = vtk.vtkCompositePolyDataMapper()
    pipeline.actor = vtk.vtkActor()
    pipeline.scalar_bar = vtk.vtkScalarBarActor()
    options = dict(
        association=association,
        cmap="viridis",
        show_edges=False,
        color_range=(-4, 4),
    )
    pipeline.update(field=field, **options)
    assert pipeline.mapper.GetArrayName() == source
    assert pipeline.lut.GetVectorComponent() == component
    assert pipeline.lut.GetVectorMode() == 1
    pipeline.update(field=source, **options)
    assert pipeline.lut.GetVectorMode() == 0
    pipeline.update(field=None, **options)
    assert not pipeline.mapper.GetScalarVisibility()


def test_component_ranges_follow_new_timestep():
    """Re-read current values instead of retaining a previous frame's range."""
    grid = _dataset()
    assert srv._compute_field_range(grid, "U_x", "point") == (-3, 1)
    array = grid.GetPointData().GetArray("U")
    array.SetComponent(0, 0, -8)
    array.Modified()
    assert srv._compute_field_range(grid, "U_x", "point") == (-8, 1)


def _add_scalars(attributes, names, values=(3.0, 4.0, 12.0), count=3):
    for name, value in zip(names, values, strict=True):
        array = numpy_to_vtk(np.full(count, value), deep=True)
        array.SetName(name)
        attributes.AddArray(array)


@pytest.mark.parametrize(
    "names,label",
    [
        (
            ("DisplacementX_error", "DisplacementY_error", "DisplacementZ_error"),
            "Displacement_error (norm)",
        ),
        (("U_X_error", "U_Y_error", "U_Z_error"), "U_error (norm)"),
        (("stress_x_mean", "stress_y_mean", "stress_z_mean"), "stress_mean (norm)"),
        (("XVelocity", "YVelocity", "ZVelocity"), "Velocity (norm)"),
        (("VelocityX", "VelocityY", "VelocityZ"), "Velocity (norm)"),
        (("X", "Y", "Z"), "Vector (norm)"),
    ],
)
def test_internal_axis_triplets(names, label):
    grid = _dataset()
    _add_scalars(grid.GetPointData(), names)
    fields, _ = srv._list_point_and_cell_fields(grid)
    assert set(names).issubset(fields)
    assert label in fields
    assert srv._compute_field_range(grid, label, "point") == (13, 13)
    display = srv._with_named_vector(grid, label, "point")
    assert display.GetPointData().GetArray(label).GetRange(-1) == (13, 13)
    assert grid.GetPointData().GetArray(label) is None
    grid.GetPointData().GetArray(names[0]).FillComponent(0, 0)
    assert srv._compute_field_range(grid, label, "point") == pytest.approx(
        (160**0.5, 160**0.5)
    )


def test_triplets_require_same_block_and_association():
    blocks = vtk.vtkMultiBlockDataSet()
    first, second = _dataset(), _dataset()
    _add_scalars(first.GetPointData(), ("U_X_err",), (3.0,))
    _add_scalars(second.GetPointData(), ("U_Y_err", "U_Z_err"), (4.0, 12.0))
    _add_scalars(first.GetCellData(), ("U_Y_err", "U_Z_err"), (4.0, 12.0), count=1)
    blocks.SetBlock(0, first)
    blocks.SetBlock(1, second)
    assert all(
        "U_err (norm)" not in fields
        for fields in srv._list_point_and_cell_fields(blocks)
    )
    _add_scalars(second.GetPointData(), ("U_X_err",), (3.0,))
    assert srv._compute_field_range(blocks, "U_err (norm)", "point") == (13, 13)
    display = srv._with_named_vector(blocks, "U_err (norm)", "point")
    assert display.GetBlock(0).GetPointData().GetArray("U_err (norm)") is None
    assert display.GetBlock(1).GetPointData().GetArray("U_err (norm)") is not None


@pytest.mark.parametrize(
    "names",
    [
        ("extra", "eytra", "eztra"),  # letters inside words are not axes
        ("U_X", "U_Y", "U_z"),  # inconsistent case
        ("U_X", "U_Y", "V_Z"),  # different stems
    ],
)
def test_unrelated_names_are_not_grouped(names):
    grid = _dataset()
    _add_scalars(grid.GetPointData(), names)
    assert srv._named_vector_groups(grid.GetPointData()) == {}


def test_native_norm_name_and_ambiguous_groups_are_preserved():
    grid = _dataset()
    data = grid.GetPointData()
    _add_scalars(data, ("U_X_error", "U_Y_error", "U_Z_error"))
    _add_scalars(data, ("U_error (norm)",), (42.0,))
    assert srv._compute_field_range(grid, "U_error (norm)", "point") == (42, 42)
    assert srv._named_vector_groups(data) == {}
    data.RemoveArray("U_error (norm)")
    _add_scalars(data, ("U_x_error", "U_y_error", "U_z_error"))
    assert srv._named_vector_groups(data) == {}


def test_mismatched_triplet_sizes_are_not_grouped():
    grid = _dataset()
    _add_scalars(grid.GetPointData(), ("U_X", "U_Y", "U_Z"))
    grid.GetPointData().GetArray("U_Z").SetNumberOfTuples(2)
    assert srv._named_vector_groups(grid.GetPointData()) == {}


@pytest.mark.parametrize("association", ["point", "cell"])
def test_virtual_norm_reaches_geometry_mapper(association):
    grid = _dataset()
    data = grid.GetPointData() if association == "point" else grid.GetCellData()
    _add_scalars(
        data,
        ("U_X_error", "U_Y_error", "U_Z_error"),
        count=3 if association == "point" else 1,
    )
    blocks = vtk.vtkMultiBlockDataSet()
    blocks.SetBlock(0, grid)
    producer = vtk.vtkTrivialProducer()
    producer.SetOutput(blocks)
    pipeline = srv._VtkPipeline.__new__(srv._VtkPipeline)
    pipeline.reader = producer
    pipeline.mapper = vtk.vtkCompositePolyDataMapper()
    pipeline.actor = vtk.vtkActor()
    pipeline.scalar_bar = vtk.vtkScalarBarActor()
    pipeline.update(
        field="U_error (norm)",
        association=association,
        cmap="viridis",
        show_edges=False,
        color_range=(0, 13),
    )
    assert pipeline.mapper.GetArrayName() == "U_error (norm)"
    assert pipeline.lut.GetVectorMode() == 0
    output = pipeline.mapper.GetInput()
    attrs = output.GetPointData() if association == "point" else output.GetCellData()
    assert attrs.GetArray("U_error (norm)").GetRange(-1) == (13, 13)
    assert data.GetArray("U_error (norm)") is None
