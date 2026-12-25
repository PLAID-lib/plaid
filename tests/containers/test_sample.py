# %% Imports

import copy
import logging
import shutil
import subprocess
from pathlib import Path

import CGNS.PAT.cgnskeywords as CGK
import CGNS.PAT.cgnslib as CGL
import CGNS.PAT.cgnsutils as CGU
import numpy as np
import pytest
from Muscat.Bridges.CGNSBridge import MeshToCGNS
from Muscat.MeshTools import MeshCreationTools as MCT

from plaid.containers.sample import Sample
from plaid.containers.utils import (
    _check_names,
    _read_index,
    _read_index_array,
    _read_index_range,
)
from plaid.utils.cgns_helper import compare_cgns_trees, summarize_cgns_tree

# %% Fixtures


@pytest.fixture()
def topological_dim() -> int:
    return 2


@pytest.fixture()
def physical_dim():
    return 3


@pytest.fixture()
def coordinates_dim():
    return [5, 3, 2]


@pytest.fixture()
def zone_shape():
    return np.array([5, 3, 0])


@pytest.fixture()
def other_sample():
    return Sample()


@pytest.fixture()
def sample_with_scalar(sample):
    sample.add_global("test_scalar_1", np.random.randn())
    return sample


@pytest.fixture()
def nodes3d():
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 1.5, 1.0],
        ]
    )


@pytest.fixture()
def tree3d(nodes3d, triangles, vertex_field, cell_center_field):
    Mesh = MCT.CreateMeshOfTriangles(nodes3d, triangles)
    Mesh.nodeFields["test_node_field_1"] = vertex_field
    Mesh.nodeFields["big_node_field"] = np.random.randn(50)
    Mesh.elemFields["test_elem_field_1"] = cell_center_field
    return MeshToCGNS(Mesh)


@pytest.fixture()
def sample_with_tree3d(sample, tree3d):
    sample.add_tree(tree3d)
    return sample


@pytest.fixture()
def sample_from_muscat_mesh_dent3D(sample):
    from Muscat.IO.GmshReader import ReadGmsh
    from Muscat.TestData import GetTestDataPath

    filename = GetTestDataPath() + "dent3D.msh"
    mesh = ReadGmsh(filename)
    cgnsmesh = MeshToCGNS(mesh)
    from Muscat.Bridges.CGNSBridge import CGNSToMesh

    print(mesh)
    print(CGNSToMesh(cgnsmesh))
    sample.add_tree(cgnsmesh)
    return sample


@pytest.fixture()
def sample_with_tree_and_scalar(
    sample_with_tree: Sample,
):
    sample_with_tree.add_global("r", np.random.randn())
    sample_with_tree.add_global("test_scalar_1", np.random.randn())
    return sample_with_tree


@pytest.fixture()
def full_sample(sample_with_tree_and_scalar: Sample, tree3d):
    sample_with_tree_and_scalar.add_global("r", np.random.randn())
    sample_with_tree_and_scalar.add_global("test_scalar_1", np.random.randn())
    sample_with_tree_and_scalar.add_field(
        name="test_field_1", field=np.random.randn(3), location="CellCenter"
    )
    sample_with_tree_and_scalar.init_zone(
        zone_shape=np.array([[5, 3, 0]]), zone="test_field_1"
    )
    sample_with_tree_and_scalar.init_base(
        topological_dim=2, physical_dim=3, base="test_base_1"
    )
    sample_with_tree_and_scalar.init_tree(time=1.0)
    sample_with_tree_and_scalar.add_tree(tree=tree3d)
    return sample_with_tree_and_scalar


# %% Test


def test_check_names():
    _check_names("test name")
    _check_names(["test name", "test_name_2"])
    _check_names(None)
    _check_names([None, "short_name"])
    _check_names("a" * 31)
    with pytest.raises(ValueError):
        _check_names("test/name")
    with pytest.raises(ValueError):
        _check_names(["test/name"])
    with pytest.raises(ValueError):
        _check_names([r"test\/name"])
    with pytest.raises(ValueError):
        _check_names("a" * 33)
    with pytest.raises(ValueError):
        _check_names(["ok", "b" * 40])
    with pytest.raises(ValueError, match="ASCII.*n\u00e9"):
        _check_names(["ok", "n\u00e9"])


_LOST_NAMES = ["", ".", "..", " a", "a\\b", "a\tb", "a\nb", "a\0b", "a\x7fb"]


@pytest.mark.parametrize("name", _LOST_NAMES)
def test_names_lost_by_a_backend_are_refused(small_sample, tmp_path, name):
    tree = small_sample.get_tree()
    refused = pytest.raises(ValueError, match="cannot be empty")

    with refused:
        small_sample.add_global(name, 1.0)
    with refused:
        small_sample.add_field(name, np.zeros(2))
    with refused:
        small_sample.init_base(2, 2, name)
    with refused:
        small_sample.init_zone(np.array([[2, 1, 0]]), zone=name)
    assert small_sample.get_global_names() == ["g"]
    assert small_sample.get_field_names() == ["f"]

    CGU.getNodeByPath(tree, "/Base/Zone/VertexFields/f")[0] = name
    with refused:
        Sample().add_tree(tree)
    with refused:
        Sample().set_trees({0.0: tree})
    # As read from an existing dataset
    with refused:
        Sample(data={0.0: tree}).save_to_dir(tmp_path / "refused")


@pytest.mark.parametrize("name", ["a b", "a ", "a.b", ".a", "a:b", "a-b", "a*[?]", "_"])
def test_other_names_are_kept(small_sample, tmp_path, name):
    small_sample.add_global(name, 1.5)
    small_sample.add_field(name, np.array([1.0, 2.0]))
    small_sample.save_to_dir(tmp_path / "sample")
    loaded = Sample.load_from_dir(tmp_path / "sample")
    assert loaded.get_global(name) == 1.5
    assert loaded.get_field(name).tolist() == [1.0, 2.0]


def test_load_sample_with_a_file_that_cannot_be_opened(tmp_path):
    mesh = tmp_path / "meshes" / "mesh_000000000.cgns"
    mesh.mkdir(parents=True)  # a folder fails for every user, on every system
    with pytest.raises(OSError, match="mesh_000000000.cgns"):
        Sample.load_from_dir(tmp_path)


def test_load_sample_with_a_name_now_refused(small_sample, tmp_path, monkeypatch):
    CGU.getNodeByPath(small_sample.get_tree(), "/Base/Zone/VertexFields/f")[0] = "a\\b"
    with monkeypatch.context() as patch:  # as written by an older version
        patch.setattr("plaid.containers.sample._check_names", lambda _: None)
        small_sample.save_to_dir(tmp_path / "sample")
    loaded = Sample.load_from_dir(tmp_path / "sample")
    assert loaded.get_field("a\\b").tolist() == [0.0, 0.0]


def test_add_tree_invalid_name_length(sample: Sample, tree):
    invalid_tree = copy.deepcopy(tree)
    base_path = CGU.getPathsByTypeSet(invalid_tree, ["CGNSBase_t"])[0]
    base_node = CGU.getNodeByPath(invalid_tree, base_path)
    base_node[0] = "B" * 33

    with pytest.raises(ValueError):
        sample.add_tree(invalid_tree)


def _index_node(**values) -> list:
    """BC_t node whose children hold the given PointList/PointRange values."""
    node = CGU.newNode("bc", None, [], CGK.BC_ts)
    for name, value in values.items():
        node_type = CGK.IndexRange_ts if "Range" in name else CGK.IndexArray_ts
        CGU.newNode(name, np.array(value), [], node_type, node)
    return node


def test_read_index():
    node = _index_node(PointList=[[7, 9]], PointRange=[[2, 4]])
    assert _read_index(node, [10]).tolist() == [7, 9, 2, 3, 4]


def test_read_index_array():
    assert _read_index_array(_index_node(PointList=[[3, 1]])).tolist() == [3, 1]
    node = _index_node(PointList=[[1, 2, 3], [4, 1, 2]], InwardNormalList=[[0.5]] * 2)
    assert _read_index_array(node, [3, 4]).tolist() == [4, 5, 10]


@pytest.mark.parametrize(
    ("point_range", "dim", "expected"),
    [
        ([2, 4], [5], [2, 3, 4]),
        ([[2, 4]], [5], [2, 3, 4]),
        ([[3, 3]], [5], [3]),
        ([[4, 2]], [5], [2, 3, 4]),
        ([[1, 0]], [5], []),
        ([[3, 2], [1, 2]], [3, 4], [5, 6, 9, 10]),
        ([[2, 3], [1, 4]], [3, 4], [5, 6, 7, 8, 9, 10, 11, 12]),
        ([[1, 3], [4, 4]], [3, 4], [4, 8, 12]),
        ([[1, 1], [1, 2], [1, 2]], [2, 3, 4], [1, 2, 5, 6]),
    ],
)
def test_read_index_range(point_range, dim, expected):
    node = _index_node(PointRange=point_range)
    assert _read_index_range(node, dim).tolist() == expected


def _add_bc(zone_node, name, location=None, **values):
    zone_bc = CGU.getNodeByPath(zone_node, "ZoneBC") or CGL.newZoneBC(zone_node)
    bc = _index_node(**values)
    bc[0] = name
    if location is not None:
        CGL.newGridLocation(bc, location)
    zone_bc[2].append(bc)


def _structured_sample(shape: tuple[int, ...], flat: bool = False) -> Sample:
    """Structured grid whose coordinates are the 0-based i, j, k indices.

    With ``flat``, coordinates are 1D, with the first index varying fastest.
    """
    sample = Sample()
    sample.init_base(len(shape), len(shape), "Fluid")
    zone_shape = np.array([[n, n - 1, 0] for n in shape], order="F")
    zone_node = sample.init_zone(zone_shape, CGK.Structured_s, "Zone", "Fluid")
    for axis, values in zip("XYZ", np.indices(shape, dtype=float), strict=False):
        values = values.ravel(order="F") if flat else np.asfortranarray(values)
        CGL.newCoordinates(zone_node, f"Coordinate{axis}", values)
    return sample


@pytest.fixture()
def sample_with_sections():
    """Two bases; ``Fluid`` has two TRI_3 sections, stored in reverse order."""
    sample = Sample()
    sample.init_base(3, 3, "Solid")
    sample.init_base(2, 2, "Fluid")
    zone_node = sample.init_zone(np.array([[5, 3, 0]]), zone="Zone", base="Fluid")
    for name, etype, erange, connectivity in [
        ("last", "TRI_3", [4, 4], [3, 4, 5]),
        ("edges", "BAR_2", [3, 3], [1, 2]),
        ("Elements_first", "TRI_3", [1, 2], [1, 2, 3, 1, 3, 4]),
    ]:
        CGL.newElements(
            zone_node, name, etype, np.array(erange), np.array(connectivity)
        )
    return sample


def _add_mixed(zone_node, erange, connectivity, offsets=None):
    CGL.newElements(
        zone_node,
        "mixed",
        "MIXED",
        np.array(erange),
        np.array(connectivity),
        None if offsets is None else np.array(offsets),
    )


@pytest.fixture()
def sample_with_mixed_section(sample_with_sections):
    """Add a MIXED section, elements 5 to 9, before the last TRI_3 one, element 10."""
    zone_node = sample_with_sections.get_zone("Zone", "Fluid")
    CGU.getNodeByPath(zone_node, "last/ElementRange")[1][:] = 10
    quad, triangle = [CGK.QUAD_4, 1, 2, 3, 4], [CGK.TRI_3, 2, 3, 5]
    node, bar = [CGK.NODE, 5], [CGK.BAR_2, 4, 5]
    _add_mixed(
        zone_node, [5, 9], quad + triangle + node + bar + quad[:1] + [2, 3, 4, 5]
    )
    return sample_with_sections


@pytest.fixture()
def current_directory() -> Path:
    return Path(__file__).absolute().parent


# %% Tests


class Test_Sample:
    # -------------------------------------------------------------------------#
    def test_load_from_dir_multiple_samples(self, current_directory):
        sample_path_1 = (
            current_directory / "dataset_cgns" / "data" / "test" / "sample_000000000"
        )
        sample_path_2 = (
            current_directory / "dataset_cgns" / "data" / "test" / "sample_000000001"
        )
        sample_path_3 = (
            current_directory / "dataset_cgns" / "data" / "test" / "sample_000000002"
        )
        sample_already_filled_1 = Sample.load_from_dir(sample_path_1)
        sample_already_filled_2 = Sample.load_from_dir(sample_path_2)
        sample_already_filled_3 = Sample.load_from_dir(sample_path_3)
        assert sample_already_filled_1
        assert sample_already_filled_2
        assert sample_already_filled_3

    def test_load_from_dir_unknown_directory(self, current_directory):
        sample_path = current_directory / "dataset" / "samples" / "sample_000000298"
        with pytest.raises(FileNotFoundError):
            Sample.load_from_dir(sample_path)

    def test_load_from_dir_file_provided(self, current_directory):
        sample_path = (
            current_directory
            / "dataset_cgns"
            / "data"
            / "test"
            / "sample_000000000"
            / "meshes"
            / "mesh_000000000.cgns"
        )
        with pytest.raises(FileExistsError):
            Sample.load_from_dir(sample_path)

    def test_load_from_dir_path(self, current_directory):
        sample_path = (
            current_directory / "dataset_cgns" / "data" / "test" / "sample_000000000"
        )
        Sample.load_from_dir(sample_path)

    @pytest.mark.parametrize("memory_safe", [False, True])
    def test_save_writes_the_time_of_each_tree(self, tmp_path, memory_safe):
        """Trees given to ``Sample(data=...)`` can hold the same time, or none."""
        source = Sample()
        source.add_global("g", 1.0, time=0.0)
        tree = source.get_tree(0.0)
        untimed = copy.deepcopy(tree)
        CGU.removeChildByName(untimed[2][-1], "Time")
        sample = Sample(data={0.0: tree, 1.0: copy.deepcopy(tree), 2.0: untimed})
        before = copy.deepcopy(sample.data)

        sample.save_to_dir(tmp_path / "sample", memory_safe=memory_safe)

        loaded = Sample.load_from_dir(tmp_path / "sample")
        assert loaded.get_all_time_values() == [0.0, 1.0, 2.0]
        assert [loaded.get_global("g", time) for time in loaded.data] == [1.0] * 3
        for time, expected in before.items():
            assert compare_cgns_trees(expected, sample.data[time])

    def test_save_refuses_a_base_with_several_times(self, sample, tmp_path):
        """A file has one time: the others would be lost."""
        sample.init_base(2, 2, "Fluid", time=0.0)
        CGU.getNodeByPath(sample.get_tree(0.0), "/CGNSTree/Fluid/Time/TimeValues")[
            1
        ] = np.array([0.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="'Fluid' has 3 time values"):
            sample.save_to_dir(tmp_path / "sample")
        assert not (tmp_path / "sample").exists()

    def test_load_warns_about_files_with_the_same_time(self, sample, tmp_path, caplog):
        """Older versions could write them: only the last one is kept."""
        for time in (0.0, 1.0):
            sample.add_global("g", time, time=time)
        sample.save_to_dir(tmp_path / "sample")
        assert not caplog.records
        meshes = tmp_path / "sample" / "meshes"
        shutil.copy(meshes / "mesh_000000001.cgns", meshes / "mesh_000000000.cgns")
        assert Sample.load_from_dir(tmp_path / "sample").get_all_time_values() == [1.0]
        assert "mesh_000000001.cgns has the same time (1.0)" in caplog.text

    def test_save_refuses_two_zones_with_the_same_name(self, sample, tmp_path):
        sample.init_base(2, 2, "Fluid")
        for n_nodes in (3, 4):
            sample.init_zone(np.array([[n_nodes, 1, 0]]), zone="Zone", base="Fluid")
        with pytest.raises(ValueError, match=r"'Fluid' has several .*'Zone'"):
            sample.save_to_dir(tmp_path / "sample")
        assert not (tmp_path / "sample").exists()

    def test_load_ignores_stray_files_but_not_missing_meshes(self, sample, tmp_path):
        for time in (0.0, 1.0, 2.0):
            sample.add_global("g", time, time=time)
        sample.save_to_dir(tmp_path / "sample")
        meshes_dir = tmp_path / "sample" / "meshes"
        (meshes_dir / ".DS_Store").touch()
        (meshes_dir / "notes.txt").touch()

        loaded = Sample.load_from_dir(tmp_path / "sample")
        assert [loaded.get_global("g", time) for time in loaded.data] == [0.0, 1.0, 2.0]

        (meshes_dir / "mesh_000000001.cgns").unlink()
        with pytest.raises(Exception, match="mesh_000000001.cgns"):
            Sample.load_from_dir(tmp_path / "sample")

    def test_copy(self, sample_with_tree_and_scalar):
        sample_with_tree_and_scalar.copy()

    # -------------------------------------------------------------------------#
    def test_set_default_base(self, sample: Sample, topological_dim, physical_dim):
        sample.init_base(topological_dim, physical_dim, time=0.5)

        sample.set_default_base(f"Base_{topological_dim}_{physical_dim}", 0.5)
        # check dims getters
        assert sample.get_topological_dim() == topological_dim
        assert sample.get_physical_dim() == physical_dim
        assert sample.resolve_base() == f"Base_{topological_dim}_{physical_dim}"
        assert sample.resolve_time() == 0.5
        assert sample.resolve_base("test") == "test"

        sample.set_default_base(f"Base_{topological_dim}_{physical_dim}")  # already set
        assert sample.resolve_base() == f"Base_{topological_dim}_{physical_dim}"
        with pytest.raises(ValueError):
            sample.set_default_base("Unknown base name")

    def test_set_default_zone_with_default_base(
        self,
        sample: Sample,
        topological_dim,
        physical_dim,
        base_name,
        zone_name,
        zone_shape,
    ):
        sample.init_base(topological_dim, physical_dim, base_name, time=0.5)
        sample.set_default_base(base_name)
        # No zone provided
        assert sample.get_zone() is None

        sample.init_zone(zone_shape, CGK.Structured_s, zone_name, base=base_name)
        # Look for the only zone in the default base
        assert sample.get_zone() is not None

        sample.init_zone(zone_shape, CGK.Structured_s, zone_name, base=base_name)
        # There is more than one zone in this base
        with pytest.raises(KeyError):
            sample.get_zone()

    def test_set_default_zone(
        self,
        sample: Sample,
        topological_dim,
        physical_dim,
        base_name,
        zone_name,
        zone_shape,
    ):
        sample.init_base(topological_dim, physical_dim, base_name, time=0.5)
        sample.init_zone(zone_shape, CGK.Structured_s, zone_name, base=base_name)

        sample.set_default_zone_base(zone_name, base_name, 0.5)
        # check dims getters
        assert sample.get_topological_dim() == topological_dim
        assert sample.get_physical_dim() == physical_dim
        assert sample.resolve_base() == base_name
        assert sample.resolve_time() == 0.5

        sample.set_default_base(base_name)  # already set
        assert sample.resolve_base() == base_name
        with pytest.raises(ValueError):
            sample.set_default_base("Unknown base name")

        assert sample.resolve_zone() == zone_name
        assert sample.resolve_time() == 0.5

        assert sample.get_zone() is not None
        sample.set_default_zone_base(zone_name, base_name)
        assert sample.resolve_zone() == zone_name
        with pytest.raises(ValueError):
            sample.set_default_zone_base("Unknown zone name", base_name)

    def test_default_zone_only_applies_to_its_base(self, sample: Sample):
        for base, zone in [("A", "ZoneA"), ("B", "ZoneB")]:
            sample.init_base(2, 2, base)
            sample.init_zone(np.array([[3, 1, 0]]), zone=zone, base=base)
            sample.add_field("p", np.full(3, float(ord(base))), base=base)
        sample.set_default_zone_base("ZoneA", "A")

        assert sample.get_field("p", base="B").tolist() == [66.0] * 3
        assert sample.resolve_zone() == sample.resolve_zone(base="A") == "ZoneA"

        sample.set_default_base("B")
        assert sample.resolve_zone() == "ZoneB"
        assert sample.get_field("p").tolist() == [66.0] * 3

    def test_set_default_time(self, sample: Sample, topological_dim, physical_dim):
        sample.init_base(topological_dim, physical_dim, time=0.5)
        sample.init_base(topological_dim, physical_dim, "OK_name", time=1.5)

        assert sample.resolve_time() == 0.5
        sample.set_default_time(1.5)
        assert sample.resolve_time() == 1.5, "here"

        sample.set_default_time(1.5)  # already set
        assert sample.resolve_time() == 1.5
        with pytest.raises(ValueError):
            sample.set_default_time(2.5)

    # -------------------------------------------------------------------------#

    def test_show_tree(self, sample_with_tree_and_scalar):
        sample_with_tree_and_scalar.show_tree()

    def test_init_tree(self, sample: Sample):
        sample.init_tree()
        sample.init_tree(0.5)

    def test_get_tree_empty(self, sample: Sample):
        sample.get_tree()
        sample.get_tree()

    def test_get_tree(self, sample_with_tree_and_scalar):
        sample_with_tree_and_scalar.get_tree()
        sample_with_tree_and_scalar.get_tree(only_mesh=True)

    def test_set_trees_empty(self, sample, tree):
        sample.set_trees({0.0: tree})

    def test_set_trees(self, sample_with_tree: Sample, tree):
        with pytest.raises(KeyError):
            sample_with_tree.set_trees({0.0: tree})

    def test_set_trees_sets_time_values(self, sample, tree, tmp_path):
        """The same tree at several times keeps all its time steps once loaded."""
        original = copy.deepcopy(tree)
        meshes = {0.5: tree, 1.5: tree}
        sample.set_trees(meshes)
        assert CGU.checkSameTree(tree, original)
        sample.add_global("P", 1.0, time=2.5)
        assert list(meshes) == [0.5, 1.5]
        path = "Base_2_2/Zone/VertexFields/test_node_field_1"
        assert sample.get_feature_by_path(path) is CGU.getValueByPath(tree, path)
        assert sample.get_feature_by_path(path).flags.writeable

        sample.save_to_dir(tmp_path / "sample")
        assert list(Sample.load_from_dir(tmp_path / "sample").data) == [0.5, 1.5, 2.5]

    def test_add_tree_empty(self, sample_with_tree: Sample):
        with pytest.raises(ValueError):
            sample_with_tree.add_tree([])

    def test_add_tree(self, sample: Sample, tree):
        sample.add_tree(tree)
        sample.add_tree(tree)
        sample.add_tree(tree, time=0.2)

    def test_add_tree_in_place_true_mutates_input_tree(self, sample: Sample, tree):
        base_path = CGU.getPathsByTypeSet(tree, ["CGNSBase_t"])[0]
        base_node = CGU.getNodeByPath(tree, base_path)
        assert CGU.getValueByPath(base_node, "Time/TimeValues") is None

        sample.add_tree(tree, in_place=True)

        # With in_place=True, the same object may be reused internally.
        assert CGU.getValueByPath(base_node, "Time/TimeValues") is not None

    @pytest.mark.parametrize("kwargs", [{}, {"in_place": False}])
    def test_add_tree_copies_input_structure(self, sample: Sample, tree, kwargs):
        base_path = CGU.getPathsByTypeSet(tree, ["CGNSBase_t"])[0]
        base_node = CGU.getNodeByPath(tree, base_path)
        assert CGU.getValueByPath(base_node, "Time/TimeValues") is None

        added_tree = sample.add_tree(tree, **kwargs)

        assert added_tree is not tree
        assert added_tree[2] is not tree[2]
        assert CGU.getValueByPath(base_node, "Time/TimeValues") is None
        added_base_node = sample.get_base(time=0.0)
        assert added_base_node is not base_node
        assert added_base_node[2] is not base_node[2]
        assert CGU.getValueByPath(added_base_node, "Time/TimeValues") is not None

    @pytest.mark.parametrize("in_place", [False, True])
    def test_add_tree_shared_array_writeability(self, sample: Sample, tree, in_place):
        def array_values(node):
            name, value, children, _ = node
            if isinstance(value, np.ndarray):
                yield name, value
            for child in children:
                for path, value in array_values(child):
                    yield f"{name}/{path}", value

        original_arrays = dict(array_values(tree))
        original_flags = {
            path: value.flags.writeable for path, value in original_arrays.items()
        }
        assert any(original_flags.values())
        added_tree = sample.add_tree(tree, in_place=in_place)
        added_arrays = dict(array_values(added_tree))

        for path, value in original_arrays.items():
            assert added_arrays[path] is value
            assert value.flags.writeable == (in_place and original_flags[path])

        new_paths = added_arrays.keys() - original_arrays.keys()
        assert any(path.endswith("/Time/TimeValues") for path in new_paths)
        assert all(added_arrays[path].flags.writeable == in_place for path in new_paths)

    def test_add_tree_reused_tree_gets_insertion_time(
        self, sample: Sample, tree, tmp_path
    ):
        tree_0 = sample.add_tree(tree, time=0.0)
        tree_1 = sample.add_tree(tree_0, time=1.0)

        coord_path = CGU.getPathsByTypeSet(tree_0, ["GridCoordinates_t"])[0]
        coord_x = coord_path + "/CoordinateX"
        assert np.shares_memory(
            CGU.getValueByPath(tree_1, coord_x), CGU.getValueByPath(tree_0, coord_x)
        )
        base_name = sample.get_base_names(time=0.0)[0]
        tv_path = f"{base_name}/Time/TimeValues"
        np.testing.assert_array_equal(CGU.getValueByPath(tree_0, tv_path), [0.0])
        np.testing.assert_array_equal(CGU.getValueByPath(tree_1, tv_path), [1.0])

        n_nodes = sample.get_nodes(time=0.0).shape[0]
        sample.add_field("u", np.zeros(n_nodes), time=0.0)
        sample.add_field("u", np.ones(n_nodes), time=1.0)

        sample.save_to_dir(tmp_path / "sample")
        loaded = Sample.load_from_dir(tmp_path / "sample")

        assert loaded.get_all_time_values() == [0.0, 1.0]
        np.testing.assert_array_equal(loaded.get_field("u", time=0.0), 0.0)
        np.testing.assert_array_equal(loaded.get_field("u", time=1.0), 1.0)

    def test_add_tree_ignored_base_keeps_writeable_arrays(
        self, sample: Sample, tree, caplog
    ):
        sample.add_tree(tree)
        base_name = sample.get_base_names()[0]

        other = copy.deepcopy(tree)
        ignored_base = CGU.getNodeByPath(other, "/CGNSTree/" + base_name)
        new_base = copy.deepcopy(ignored_base)
        new_base[0] = base_name + "_new"
        other[2].append(new_base)

        def arrays(node):
            if isinstance(node[1], np.ndarray):
                yield node[1]
            for child in node[2]:
                yield from arrays(child)

        assert all(a.flags.writeable for a in arrays(ignored_base))
        with caplog.at_level(logging.WARNING):
            sample.add_tree(other)

        assert f"base <{base_name}> already exists" in caplog.text
        assert all(a.flags.writeable for a in arrays(ignored_base))
        assert sample.get_base_names() == [base_name, base_name + "_new"]
        assert not any(
            a.flags.writeable for a in arrays(sample.get_base(base_name + "_new"))
        )

    def test_add_tree_completes_time_node_without_time_values(
        self, sample: Sample, tree
    ):
        base_node = next(CGU.getNodesFromTypeSet(tree, "CGNSBase_t"))[1]
        CGL.newBaseIterativeData(base_node, "Time", 1)

        sample.add_tree(tree, time=0.5)
        added_base = sample.get_base(base_node[0], time=0.5)

        assert [c[0] for c in added_base[2]].count("Time") == 1
        np.testing.assert_array_equal(
            CGU.getValueByPath(added_base, "Time/TimeValues"), [0.5]
        )

    def test_add_tree_earlier_writable_view_changes_shared_data(
        self, sample: Sample, tree
    ):
        coord_path = CGU.getPathsByTypeSet(tree, ["GridCoordinates_t"])[0]
        coords = CGU.getValueByPath(tree, coord_path + "/CoordinateX")
        view = coords[:]
        sample.add_tree(tree, time=0.0)
        sample.add_tree(tree, time=1.0)

        with pytest.raises(ValueError):
            coords[0] = 42.0
        view[0] = 42.0

        for time in (0.0, 1.0):
            stored = CGU.getValueByPath(
                sample.get_tree(time), coord_path + "/CoordinateX"
            )
            assert stored[0] == 42.0

    def test_del_tree(self, sample, tree):
        sample.add_tree(tree)
        sample.add_tree(tree, time=0.2)

        assert isinstance(sample.del_tree(0.2), list)
        assert list(sample.data.keys()) == [0.0]

        assert isinstance(sample.del_tree(0.0), list)
        assert list(sample.data.keys()) == []

    def test_del_tree_unsets_default_time(self, sample, tree):
        for time in (0.5, 1.5, 2.5):
            sample.add_tree(tree, time=time)
        sample.set_default_time(1.5)
        sample.del_tree(2.5)
        assert sample.resolve_time() == 1.5
        sample.del_tree(1.5)
        assert sample.resolve_time() == 0.5
        assert sample.get_base_names() == ["Base_2_2"]

    def test_on_error_del_tree(self, sample, tree):
        with pytest.raises(KeyError):
            sample.del_tree(0.0)

        sample.add_tree(tree)
        sample.add_tree(tree, time=0.2)
        with pytest.raises(KeyError):
            sample.del_tree(0.7)

    # -------------------------------------------------------------------------#
    def test_init_base(self, sample: Sample, base_name, topological_dim, physical_dim):
        sample.init_base(topological_dim, physical_dim, base_name)
        # check dims getters
        assert sample.get_topological_dim(base_name) == topological_dim
        assert sample.get_physical_dim(base_name) == physical_dim

    def test_init_base_sets_the_time(self, sample: Sample):
        base_node = sample.init_base(2, 2, "Fluid", time=1.5)
        assert CGU.getValueByPath(base_node, "Time/TimeValues").tolist() == [1.5]

    def test_init_base_existing(self, sample: Sample):
        for name in ("Fluid", "Other"):
            sample.init_base(2, 3, name)
        assert sample.init_base(2, 3, "Fluid") is sample.get_base("Fluid")
        assert sample.get_base_names() == ["Fluid", "Other"]

    def test_del_base_existing_base(
        self, sample: Sample, base_name, topological_dim, physical_dim
    ):
        second_base_name = base_name + "_2"
        sample.init_base(topological_dim, physical_dim, base_name)
        sample.init_base(topological_dim, physical_dim, second_base_name)

        # Delete first base
        updated_cgns_tree = sample.del_base(base_name, 0.0)
        assert updated_cgns_tree is not None and isinstance(updated_cgns_tree, list)

        # Testing the resulting tree
        new_sample = Sample()
        new_sample.add_tree(updated_cgns_tree, 0.1)
        assert new_sample.get_topological_dim() == topological_dim
        assert new_sample.get_physical_dim() == physical_dim
        assert new_sample.get_base_names() == [second_base_name]

        # Add 2 bases and delete one base at time 0.2
        sample.init_base(topological_dim, physical_dim, "tree", 0.2)
        sample.init_base(topological_dim, physical_dim, base_name, 0.2)
        updated_cgns_tree = sample.del_base("tree", 0.2)
        assert sample.get_base("tree", 0.2) is None
        assert sample.get_base(base_name, 0.2) is not None
        assert sample.get_base(second_base_name) is not None
        assert updated_cgns_tree is not None and isinstance(updated_cgns_tree, list)

        # Testing the resulting from time 0.2
        new_sample = Sample()
        new_sample.add_tree(updated_cgns_tree)
        assert new_sample.get_topological_dim() == topological_dim
        assert new_sample.get_physical_dim() == physical_dim
        assert new_sample.get_base_names() == [base_name]

        # Deleting the last base at time 0.0
        updated_cgns_tree = sample.del_base(second_base_name, 0.0)
        assert sample.get_base(second_base_name) is None
        assert updated_cgns_tree is not None and isinstance(updated_cgns_tree, list)

        # Deleting the last base at time 0.2
        updated_cgns_tree = sample.del_base(base_name, 0.2)
        assert sample.get_base(base_name) is None
        assert updated_cgns_tree is not None and isinstance(updated_cgns_tree, list)

    def test_del_base_nonexistent_base_nonexistent_time(
        self, sample: Sample, base_name, topological_dim, physical_dim
    ):
        sample.init_base(topological_dim, physical_dim, base_name, time=1.0)
        with pytest.raises(KeyError):
            sample.del_base(base_name, time=2.0)
        with pytest.raises(KeyError):
            sample.del_base("unknown", time=1.0)

    def test_del_base_no_cgns_tree(self, sample):
        with pytest.raises(KeyError):
            sample.del_base("unknwon", 0.0)

    def test_init_base_no_base_name(
        self, sample: Sample, topological_dim, physical_dim
    ):
        sample.init_base(topological_dim, physical_dim)

        # check dims getters
        assert (
            sample.get_topological_dim(f"Base_{topological_dim}_{physical_dim}")
            == topological_dim
        )
        assert (
            sample.get_physical_dim(f"Base_{topological_dim}_{physical_dim}")
            == physical_dim
        )

        # check setting default base
        sample.set_default_base(f"Base_{topological_dim}_{physical_dim}")
        assert sample.get_topological_dim() == topological_dim
        assert sample.get_physical_dim() == physical_dim

    def test_get_base_names(self, sample: Sample):
        assert sample.get_base_names() == []
        sample.init_base(3, 3, "base_name_1")
        sample.init_base(3, 3, "base_name_2")
        assert sample.get_base_names() == ["base_name_1", "base_name_2"]
        assert sample.get_base_names(full_path=True) == [
            "/base_name_1",
            "/base_name_2",
        ]
        # check dims getters
        assert sample.get_topological_dim("base_name_1") == 3
        assert sample.get_physical_dim("base_name_1") == 3
        assert sample.get_topological_dim("base_name_2") == 3
        assert sample.get_physical_dim("base_name_2") == 3

    def test_get_base(self, sample: Sample, base_name):
        sample.init_tree()
        assert sample.get_base() is None
        sample.init_base(3, 3, base_name)
        assert sample.get_base(base_name) is not None
        assert sample.get_base() is not None
        sample.init_base(3, 3, "other_base_name")
        assert sample.get_base(base_name) is not None
        assert sample.get_base(time=1.0) is None
        with pytest.raises(KeyError):
            sample.get_base()
        # check dims getters
        assert sample.get_topological_dim(base_name) == 3
        assert sample.get_physical_dim(base_name) == 3
        assert sample.get_topological_dim("other_base_name") == 3
        assert sample.get_physical_dim("other_base_name") == 3

    def test_get_physical_dim_multibase(self, sample: Sample):
        # Several bases sharing the same physical dimension: no default base needed.
        sample.init_base(2, 3, "base_a")
        sample.init_base(3, 3, "base_b")
        assert sample.get_physical_dim() == 3
        # The "Global" base is a special container and must be ignored when checking
        # for a common physical dimension.
        sample.add_global("scalar", 1.0)
        assert sample.get_physical_dim() == 3
        # The topological dimension is still ambiguous and must fail without a base.
        with pytest.raises(KeyError):
            sample.get_topological_dim()

    def test_get_physical_dim_multibase_diverging(self, sample: Sample):
        # Bases with differing physical dimensions: the ambiguity is real.
        sample.init_base(1, 1, "line")
        sample.init_base(3, 3, "volume")
        with pytest.raises(ValueError, match="differing"):
            sample.get_physical_dim()
        # Specifying a base resolves it.
        assert sample.get_physical_dim("line") == 1
        assert sample.get_physical_dim("volume") == 3

    def test_get_physical_dim_multibase_diverging_default_base(self, sample: Sample):
        # A default base is honoured even when physical dimensions diverge: the
        # explicit branch must not treat the diverging case as ambiguous.
        sample.init_base(1, 1, "line")
        sample.init_base(3, 3, "volume")
        sample.set_default_base("volume")
        assert sample.get_physical_dim() == 3
        sample.set_default_base("line")
        assert sample.get_physical_dim() == 1

    # -------------------------------------------------------------------------#
    def test_init_zone(self, sample: Sample, base_name, zone_name, zone_shape):
        with pytest.raises(KeyError):
            sample.init_zone(zone_shape, zone=zone_name, base=base_name)
        sample.init_base(3, 3, base_name)
        sample.init_zone(zone_shape, CGK.Structured_s, zone_name, base=base_name)
        sample.init_zone(zone_shape, CGK.Unstructured_s, zone_name, base=base_name)
        # check dims getters
        assert sample.get_topological_dim(base_name) == 3
        assert sample.get_physical_dim(base_name) == 3

    def test_init_zone_defaults_names(self, sample: Sample, zone_shape):
        sample.init_base(3, 3)
        sample.init_zone(zone_shape)

    def test_init_zone_without_name_creates_no_duplicate(self, sample: Sample):
        sample.init_base(2, 2, "Fluid")
        for n_nodes in (3, 4, 5):
            zone_node = sample.init_zone(np.array([[n_nodes, 1, 0]]))
            assert zone_node[1][0, 0] == n_nodes
        assert sample.get_zone_names() == ["Zone", "Zone_2", "Zone_3"]

    def test_failed_init_zone_and_add_field_create_no_tree(self, sample: Sample):
        with pytest.raises(KeyError):
            sample.init_zone(np.array([[3, 1, 0]]), base="Fluid", time=1.0)
        with pytest.raises(KeyError):
            sample.add_field("p", np.ones(3), base="Fluid", time=1.0)
        assert sample.data == {}

    def test_del_zone_existing_zone(
        self, sample: Sample, base_name, zone_name, zone_shape
    ):
        topological_dim, physical_dim = 3, 3
        sample.init_base(topological_dim, physical_dim, base_name)

        second_zone_name = zone_name + "_2"
        sample.init_zone(zone_shape, CGK.Structured_s, zone_name, base=base_name)
        sample.init_zone(
            zone_shape, CGK.Unstructured_s, second_zone_name, base=base_name
        )

        # Delete first zone
        updated_cgns_tree = sample.del_zone(zone_name, base_name, 0.0)
        assert updated_cgns_tree is not None and isinstance(updated_cgns_tree, list)

        # Testing the resulting tree
        new_sample = Sample()
        new_sample.add_tree(updated_cgns_tree, 0.1)
        assert new_sample.get_zone_names() == [second_zone_name]

        # Add 2 zones and delete one zone at time 0.2
        sample.init_base(topological_dim, physical_dim, base_name, 0.2)
        sample.init_zone(
            zone_shape, CGK.Structured_s, zone_name, base=base_name, time=0.2
        )
        sample.init_zone(
            zone_shape, CGK.Unstructured_s, "test", base=base_name, time=0.2
        )

        updated_cgns_tree = sample.del_zone("test", base_name, 0.2)
        assert sample.get_zone("tree", base_name, 0.2) is None
        assert sample.get_zone(zone_name, base_name, 0.2) is not None
        assert sample.get_zone(second_zone_name, base_name) is not None
        assert updated_cgns_tree is not None and isinstance(updated_cgns_tree, list)

        # Testing the resulting from time 0.2
        new_sample = Sample()
        new_sample.add_tree(updated_cgns_tree)
        assert new_sample.get_zone_names(base_name) == [zone_name]

        # Deleting the last zone at time 0.0
        updated_cgns_tree = sample.del_zone(second_zone_name, base_name, 0.0)
        assert sample.get_zone(second_zone_name, base_name) is None
        assert updated_cgns_tree is not None and isinstance(updated_cgns_tree, list)

        # Deleting the last zone at time 0.2
        updated_cgns_tree = sample.del_zone(zone_name, base_name, 0.2)
        assert sample.get_zone(zone_name, base_name) is None
        assert updated_cgns_tree is not None and isinstance(updated_cgns_tree, list)

    def test_del_zone_nonexistent_zone_nonexistent_time(
        self, sample: Sample, base_name, zone_shape, topological_dim, physical_dim
    ):
        sample.init_base(topological_dim, physical_dim, base_name, time=1.0)
        zone_name = "test123"
        sample.init_zone(
            zone_shape, CGK.Structured_s, zone_name, base=base_name, time=1.0
        )
        with pytest.raises(KeyError):
            sample.del_zone(zone_name, base_name, 2.0)
        with pytest.raises(KeyError):
            sample.del_zone("unknown", base_name, 1.0)

    def test_del_zone_no_cgns_tree(self, sample: Sample):
        sample.init_base(2, 3, "only_base")
        with pytest.raises(KeyError):
            sample.del_zone("unknwon", "only_base", 0.0)

    def test_has_zone(self, sample, base_name, zone_name):
        sample.init_base(3, 3, base_name)
        sample.init_zone(np.array([[5, 3, 0]]), zone=zone_name, base=base_name)
        sample.show_tree()
        assert sample.has_zone(zone_name, base_name)
        assert not sample.has_zone("not_present_zone_name", base_name)
        assert not sample.has_zone(zone_name, "not_present_base_name")
        assert not sample.has_zone("not_present_zone_name", "not_present_base_name")

    def test_get_zone_names(self, sample: Sample, base_name):
        sample.init_base(3, 3, base_name)
        sample.init_zone(
            np.array([[5, 3, 0]]),
            zone="zone_name_1",
            base=base_name,
        )
        sample.init_zone(
            np.array([[5, 3, 0]]),
            zone="zone_name_2",
            base=base_name,
        )
        assert sample.get_zone_names(base_name) == [
            "zone_name_1",
            "zone_name_2",
        ]
        assert sorted(sample.get_zone_names(base_name, unique=True)) == sorted(
            ["zone_name_1", "zone_name_2"]
        )
        assert sample.get_zone_names(base_name, full_path=True) == [
            f"{base_name}/zone_name_1",
            f"{base_name}/zone_name_2",
        ]

    def test_get_zone_type(self, sample: Sample, zone_name, base_name):
        with pytest.raises(KeyError):
            sample.get_zone_type(zone_name, base_name)
        sample.init_tree()
        with pytest.raises(KeyError):
            sample.get_zone_type(zone_name, base_name)
        sample.init_base(3, 3, base_name)
        with pytest.raises(KeyError):
            sample.get_zone_type(zone_name, base_name)
        sample.init_zone(np.array([[5, 3, 0]]), zone=zone_name, base=base_name)
        assert sample.get_zone_type(zone_name, base_name) == CGK.Unstructured_s

    def test_get_zone(self, sample: Sample, zone_name, base_name):
        assert sample.get_zone(zone_name, base_name) is None
        sample.init_base(3, 3, base_name)
        assert sample.get_zone(zone_name, base_name) is None
        sample.init_zone(np.array([[5, 3, 0]]), zone=zone_name, base=base_name)
        assert sample.get_zone() is not None
        assert sample.get_zone(zone_name, base_name) is not None
        sample.init_zone(
            np.array([[5, 3, 0]]),
            zone="other_zone_name",
            base=base_name,
        )
        assert sample.get_zone(zone_name, base_name) is not None
        with pytest.raises(KeyError):
            assert sample.get_zone() is not None

    # -------------------------------------------------------------------------#
    def test_get_scalar_names(self, sample: Sample):
        assert sample.get_global_names() == []

    def test_get_global_names_at_specific_time(self, sample: Sample):
        sample.add_global("g_t0", np.array([1.0]), time=0.0)
        sample.add_global("g_t1", np.array([2.0]), time=1.0)

        assert sample.get_global_names(time=0.0) == ["g_t0"]
        assert sample.get_global_names(time=1.0) == ["g_t1"]

    @pytest.mark.parametrize("value", [True, np.True_, np.array(True)])
    @pytest.mark.parametrize("existing", [False, True])
    def test_add_global_boolean_scalar(self, sample, tmp_path, value, existing):
        if existing:
            sample.add_global("g", 2.5)
        sample.add_global("g", value)
        sample.save_to_dir(tmp_path / "sample")
        for current in (sample, Sample.load_from_dir(tmp_path / "sample")):
            stored = current.get_feature_by_path("Global/g")
            assert stored.dtype == np.int64
            assert stored.tolist() == [1]

    @pytest.mark.parametrize("dtype", ["bool", "int16", "uint8", "complex128"])
    @pytest.mark.parametrize("existing", [False, True])
    def test_add_global_keeps_array_dtype(self, sample, dtype, existing):
        if existing:
            sample.add_global("g", 2.5)
        value = np.array([1, 0], dtype=dtype)
        sample.add_global("g", value)
        np.testing.assert_array_equal(sample.get_global("g"), value, strict=True)

    def test_add_global_replaces_empty_node(self, sample):
        sample.add_global("g", 2.5)
        CGU.getNodeByPath(sample.get_base("Global"), "g")[1] = None
        sample.add_global("g", 3.5)
        assert sample.get_global("g") == 3.5
        assert sample.get_global_names() == ["g"]

    def test_boolean_fields_are_not_dropped(self, sample_with_sections, tmp_path):
        sample, args = sample_with_sections, ("CellCenter", "Zone", "Fluid")
        value = np.array([True, False, True])
        for _ in range(2):  # new, then existing
            sample.add_field("f", value, *args)
            assert sample.get_field("f", *args).tolist() == value.tolist()
        sample.update_feature_by_path("Fluid/Zone/CellCenterFields/f", ~value)
        assert sample.get_field("f", *args).tolist() == [False, True, False]
        with pytest.raises(TypeError, match="'f' has dtype bool"):
            sample.save_to_dir(tmp_path / "sample")

    def test_add_global_zero_dimensional_array(self, sample: Sample):
        sample.add_global("g", np.array(5))
        assert sample.get_global("g") == 5

    def test_add_global_string_and_update_existing(self, sample: Sample):
        sample.add_global("g_str", "abc")
        value = sample.get_global("g_str")
        assert isinstance(value, np.ndarray)
        assert value.tobytes().decode("ascii") == "abc"

        sample.add_global("g_str", np.array([7.0]))
        assert sample.get_global("g_str") == 7.0

    @pytest.mark.parametrize("value", [42, 1.5, np.int64(7), np.float64(2.5)])
    def test_add_global_accepts_python_and_numpy_scalars(self, sample: Sample, value):
        """Store Python and NumPy numeric scalars with runtime checks enabled.

        Args:
            sample: Empty sample fixture.
            value: Numeric scalar to store as a global.
        """
        sample.add_global("scalar", value)

        assert sample.get_global("scalar") == value

    def test_get_global_size_one_str_and_bool(self, sample: Sample):
        """Size-1 str and bool globals come back as NumPy scalars allowed by the return hint."""
        sample.add_global("g_char", "a")
        assert sample.get_global("g_char") == b"a"

        sample.add_global("g_bool", np.array([True]))
        assert sample.get_global("g_bool") == np.True_

    def test_get_global_names_excludes_time_arrays(self, sample: Sample):
        sample.init_base(2, 2, "Base_2_2", time=0.0)
        sample.add_global("kept_name", np.array([1.0]), time=0.0)
        names = sample.get_global_names(time=0.0)
        assert names == ["kept_name"]

    def test_get_global_names_unique_and_keeps_time_in_names(self, sample: Sample):
        for time in (0.0, 1.0):
            sample.add_global("TimeStep", 0.1, time=time)
            sample.add_global("EndTime", 2.0, time=time)
        assert sample.get_global_names() == ["TimeStep", "EndTime"]

    def test_only_mesh_and_feature_paths_with_any_base_name(
        self, sample_with_sections: Sample
    ):
        sample_with_sections.add_global("Mach", 0.5)
        sample_with_sections.add_field("p", np.ones(5), base="Fluid")
        fields = sample_with_sections.get_feature_paths_by_type("field")
        assert fields == ["Fluid/Zone/VertexFields/p"]

        tree = sample_with_sections.get_tree(only_mesh=True)
        assert CGU.getNodeByPath(tree, "/Fluid/Zone/VertexFields/p") is None
        assert CGU.getNodeByPath(tree, "/Global") is None
        path = "/Fluid/Zone/edges/ElementConnectivity"
        assert CGU.getValueByPath(tree, path).tolist() == [1, 2]

    def test_get_scalar_empty(self, sample):
        assert sample.get_global("missing_scalar_name") is None

    def test_get_scalar(self, sample_with_scalar):
        assert sample_with_scalar.get_global("missing_scalar_name") is None
        assert sample_with_scalar.get_global("test_scalar_1") is not None
        assert isinstance(sample_with_scalar.get_global("test_scalar_1"), np.float64)

    def test_scalars_add_empty(self, sample_with_scalar):
        assert isinstance(sample_with_scalar.get_global("test_scalar_1"), float)

    def test_scalars_add(self, sample_with_scalar):
        sample_with_scalar.add_global("test_scalar_2", np.random.randn())

    def test_del_scalar_unknown_scalar(self, sample_with_scalar):
        with pytest.raises(KeyError):
            sample_with_scalar.del_global("non_existent_scalar")

    def test_del_scalar_no_scalar(self):
        sample = Sample()
        with pytest.raises(KeyError):
            sample.del_global("non_existent_scalar")

    @pytest.mark.parametrize(
        "value",
        [
            1,
            1.5,
            True,
            "a",
            "abc",
            np.float32(1),
            np.array("a"),
            np.array([True]),
            np.array([1.0, 2.0]),
        ],
        ids=repr,
    )
    def test_del_global_returns_the_value(self, sample, value):
        sample.add_global("name", value)
        expected = sample.get_global("name")
        assert np.array_equal(sample.del_global("name"), expected)
        assert sample.get_global("name") is None

    def test_del_global(self, sample_with_scalar):
        assert len(sample_with_scalar.get_global_names()) == 1

        sample_with_scalar.add_global("test_scalar_2", np.random.randn(5))
        assert len(sample_with_scalar.get_global_names()) == 2

        scalar = sample_with_scalar.del_global("test_scalar_1")
        assert len(sample_with_scalar.get_global_names()) == 1
        assert scalar is not None
        assert isinstance(scalar, float)

        scalar = sample_with_scalar.del_global("test_scalar_2")
        assert len(sample_with_scalar.get_global_names()) == 0
        assert scalar is not None
        assert isinstance(scalar, np.ndarray)

    def test_del_feature(self, sample_with_scalar: Sample, sample_with_tree3d: Sample):
        sample_with_scalar.del_feature_by_path(path="Global/test_scalar_1")
        sample_with_tree3d.del_feature_by_path(
            "Base_2_3/Zone/VertexFields/test_node_field_1"
        )

    # -------------------------------------------------------------------------#
    def test_get_nodal_tags_empty(self, sample):
        assert sample.get_nodal_tags() == {}

    def test_get_nodal_tags(self, sample_with_tree, nodal_tags):
        assert np.all(sample_with_tree.get_nodal_tags()["tag"] == nodal_tags)

    def test_get_element_tags_empty(self, sample):
        assert sample.get_element_tags() == {}

    def test_get_element_tags(self, sample_from_muscat_mesh_dent3D: Sample):

        element_tags = sample_from_muscat_mesh_dent3D.get_element_tags()
        assert "Top" in element_tags
        assert np.all(element_tags["Top"] == np.arange(729, 753))
        assert "Vol" in element_tags
        assert np.array_equal(element_tags["Vol"], np.arange(9, 669))

    def test_nodal_tags_without_bc_or_grid_location(self, sample_with_sections):
        zone_node = sample_with_sections.get_zone("Zone", "Fluid")
        region = _index_node(PointList=[[4, 2]])
        region[0], region[3] = "region", "ZoneSubRegion_t"
        zone_node[2].append(region)
        tags = sample_with_sections.get_nodal_tags("Zone", "Fluid")
        assert {k: v.tolist() for k, v in tags.items()} == {"region": [1, 3]}

        _add_bc(zone_node, "wall", PointRange=[[1, 3]])
        _add_bc(zone_node, "cells", "CellCenter", PointRange=[[1, 2]])
        tags = sample_with_sections.get_nodal_tags("Zone", "Fluid")
        assert {k: v.tolist() for k, v in tags.items()} == {
            "wall": [0, 1, 2],
            "region": [1, 3],
        }

    @pytest.mark.parametrize("time", [0.0, 1.0])
    def test_element_tags_with_free_section_names(
        self, sample_with_sections, capsys, time
    ):
        if time:  # not the default time, where "Fluid" has another dimension
            sample_with_sections.add_tree(sample_with_sections.data.pop(0.0), time=time)
            sample_with_sections.init_base(3, 3, "Fluid", time=0.0)
            sample_with_sections.set_default_time(0.0)
        zone_node = sample_with_sections.get_zone("Zone", "Fluid", time)
        CGL.newFamilyName(zone_node, "Bulk")
        _add_bc(zone_node, "faces", "FaceCenter", PointRange=[[3, 4]])
        _add_bc(zone_node, "cells", "CellCenter", PointList=[[2, 1]])
        _add_bc(zone_node, "nodes", PointList=[[1]])

        tags = sample_with_sections.get_element_tags("Zone", "Fluid", time)

        assert {k: v.tolist() for k, v in tags.items()} == {
            "faces": [2, 3],
            "cells": [0, 1],
            "Bulk": [0, 1, 3],
        }
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize("shape", [(4,), (3, 4), (2, 3, 4)])
    def test_tags_of_structured_zone(self, tmp_path, shape):
        """Tag the nodes, then the cells, of the last layer along the last axis."""
        sample = _structured_sample(shape)
        zone_node = sample.get_zone()
        nodes = [[1, n] for n in shape[:-1]] + [[shape[-1]] * 2]
        cells = [[1, n - 1] for n in shape[:-1]] + [[shape[-1] - 1] * 2]
        _add_bc(zone_node, "nodes", "Vertex", PointRange=nodes)
        _add_bc(zone_node, "cells", "CellCenter", PointRange=cells)
        sample.save_to_dir(tmp_path / "sample")
        sample = Sample.load_from_dir(tmp_path / "sample")

        last = np.flatnonzero(sample.get_nodes()[:, -1] == shape[-1] - 1)
        assert np.array_equal(sample.get_nodal_tags()["nodes"], last)
        layers = np.indices([n - 1 for n in shape])[-1].ravel()
        last = np.flatnonzero(layers == shape[-1] - 2)
        assert np.array_equal(sample.get_element_tags()["cells"], last)

    def test_tag_ignores_the_points_of_its_dataset(self, sample_with_sections):
        """A BCDataSet_t can have its own points."""
        zone_node = sample_with_sections.get_zone("Zone", "Fluid")
        _add_bc(zone_node, "wall", PointList=[[1, 2]])
        dataset = _index_node(PointList=[[3, 4]], PointRange=[[5, 5]])
        dataset[0], dataset[3] = "Data", "BCDataSet_t"
        CGU.getNodeByPath(zone_node, "ZoneBC/wall")[2].append(dataset)
        tags = sample_with_sections.get_nodal_tags("Zone", "Fluid")
        assert tags["wall"].tolist() == [0, 1]

    def test_edge_tags(self, sample_with_sections):
        zone_node = sample_with_sections.get_zone("Zone", "Fluid")
        _add_bc(zone_node, "wall", "EdgeCenter", PointList=[[3]])
        tags = sample_with_sections.get_element_tags("Zone", "Fluid")
        assert {k: v.tolist() for k, v in tags.items()} == {"wall": [2]}
        assert sample_with_sections.get_nodal_tags("Zone", "Fluid") == {}

    def test_zone_sizes_in_a_column(self):
        sample = Sample()
        sample.init_base(2, 2, "Fluid")
        zone_node = sample.init_zone(np.array([[5], [3], [0]]))
        assert sample.get_element_tags() == {}
        _add_bc(zone_node, "cells", "CellCenter", PointList=[[1, 3]])
        _add_bc(zone_node, "nodes", PointList=[[5]])
        sample.add_field("p", np.arange(5.0))
        sample.add_field("c", np.arange(3.0), "CellCenter")
        assert sample.get_element_tags()["cells"].tolist() == [0, 2]
        assert sample.get_nodal_tags()["nodes"].tolist() == [4]

    @pytest.mark.parametrize("flat", [True, False])
    @pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4)])
    def test_structured_tags_follow_coordinates(self, tmp_path, shape, flat):
        sample = _structured_sample(shape, flat)
        zone_node = sample.get_zone()
        # last layer along the first index, as a range and as a list
        nodes = [[shape[0]] * 2] + [[1, n] for n in shape[1:]]
        cells = [[shape[0] - 1] * 2] + [[1, n - 1] for n in shape[1:]]
        for name, location, ranges in [
            ("nodes", "Vertex", nodes),
            ("cells", "CellCenter", cells),
        ]:
            points = np.meshgrid(*[np.arange(b, e + 1) for b, e in ranges])
            points = np.array([p.ravel() for p in points])
            _add_bc(zone_node, name, location, PointRange=ranges)
            _add_bc(zone_node, f"{name}_list", location, PointList=points)
        order = "F" if flat else "C"
        cell_index = np.indices([n - 1 for n in shape])[0].ravel(order)

        sample.save_to_dir(tmp_path / "sample")
        for current in (sample, Sample.load_from_dir(tmp_path / "sample")):
            coordinates = current.get_nodes()
            for tag in ("nodes", "nodes_list"):
                expected = np.flatnonzero(coordinates[:, 0] == shape[0] - 1)
                assert np.array_equal(current.get_nodal_tags()[tag], expected)
            for tag in ("cells", "cells_list"):
                expected = np.flatnonzero(cell_index == shape[0] - 2)
                assert np.array_equal(current.get_element_tags()[tag], expected)

    def test_structured_tags_without_coordinates(self):
        sample = _structured_sample((3, 4))
        zone_node = sample.get_zone()
        _add_bc(zone_node, "imax", PointRange=[[3, 3], [1, 4]])
        CGU.removeChildByName(zone_node, "GridCoordinates")
        assert sample.get_nodal_tags()["imax"].tolist() == [8, 9, 10, 11]

    def test_structured_face_tags_are_not_element_tags(self):
        sample = _structured_sample((3, 4))
        _add_bc(sample.get_zone(), "imax", "FaceCenter", PointRange=[[3, 3], [1, 3]])
        assert sample.get_element_tags() == {}

    def test_element_tags_of_subregions(self, sample_with_sections):
        zone_node = sample_with_sections.get_zone("Zone", "Fluid")
        for name, location in [
            ("cells", "CellCenter"),
            ("faces", "FaceCenter"),
            ("nodes", "Vertex"),
            ("default", None),
        ]:
            region = _index_node(PointList=[[4, 2]])
            region[0], region[3] = name, "ZoneSubRegion_t"
            if location is not None:
                CGL.newGridLocation(region, location)
            zone_node[2].append(region)
        tags = sample_with_sections.get_element_tags("Zone", "Fluid")
        assert {k: v.tolist() for k, v in tags.items()} == {
            "cells": [1, 3],
            "faces": [1, 3],
        }

    @pytest.mark.parametrize(
        ("flat", "expected"), [(True, [1, 3, 5]), (False, [3, 4, 5])]
    )
    def test_element_tags_of_structured_subregion(self, flat, expected):
        sample = _structured_sample((3, 4), flat)
        region = _index_node(PointRange=[[2, 2], [1, 3]])
        region[0], region[3] = "imax", "ZoneSubRegion_t"
        CGL.newGridLocation(region, "CellCenter")
        sample.get_zone()[2].append(region)
        assert sample.get_element_tags()["imax"].tolist() == expected

    def test_family_tag_of_mixed_section(self, sample_with_mixed_section):
        zone_node = sample_with_mixed_section.get_zone("Zone", "Fluid")
        CGL.newFamilyName(zone_node, "Bulk")
        tags = sample_with_mixed_section.get_element_tags("Zone", "Fluid")
        assert tags["Bulk"].tolist() == [0, 1, 4, 5, 8, 9]

    # -------------------------------------------------------------------------#
    def test_get_nodes_empty(self, sample):
        assert sample.get_nodes() is None

    def test_get_nodes(self, sample_with_tree, nodes):
        assert np.all(sample_with_tree.get_nodes() == nodes)

    def test_get_nodes_1d(self):
        nodes = _structured_sample((3,)).get_nodes()
        assert np.array_equal(nodes, [[0.0], [1.0], [2.0]])

    def test_get_nodes3d(self, sample_with_tree3d, nodes3d):
        assert np.all(sample_with_tree3d.get_nodes() == nodes3d)

    def test_get_nodes_by_coordinate_name(self, sample_with_tree, nodes):
        assert np.all(sample_with_tree.get_nodes(name="CoordinateX") == nodes[:, 0])
        assert np.all(sample_with_tree.get_nodes(name="CoordinateY") == nodes[:, 1])
        sample_with_tree.get_nodes(name="CoordinateZ")

    def test_get_nodes_unknown_coordinate_name(self, sample_with_tree):
        with pytest.raises(ValueError):
            sample_with_tree.get_nodes(name="UnknownCoordinate")

    # def test_get_nodes_returns_none_without_gridcoordinates(
    #     self, sample: Sample, base_name: str, zone_name: str
    # ):
    #     sample.init_base(2, 2, base_name)
    #     sample.init_zone(np.array([3, 0, 0]), zone=zone_name, base=base_name)
    #     zone_node = sample.get_zone(zone=zone_name, base=base_name)
    #     gc_node = CGU.getNodeByPath(zone_node, "GridCoordinates")
    #     assert gc_node is not None
    #     CGU.nodeDelete(zone_node, gc_node)
    #    assert sample.get_nodes(zone=zone_name, base=base_name) is None

    def test_set_nodes(self, sample, nodes, zone_name, base_name):
        sample.init_base(3, 3, base_name)
        with pytest.raises(KeyError):
            sample.set_nodes(nodes, zone_name, base_name)
        sample.init_zone(np.array([len(nodes), 0, 0]), zone=zone_name, base=base_name)
        sample.set_nodes(nodes, zone_name, base_name)

    def test_set_nodes_replaces_existing_coordinates(
        self, sample: Sample, base_name: str, zone_name: str
    ):
        sample.init_base(3, 3, base_name)
        sample.init_zone(np.array([3, 0, 0]), zone=zone_name, base=base_name)

        nodes_a = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        nodes_b = np.array([[2.0, 2.0], [3.0, 2.0], [3.0, 3.0]])
        sample.set_nodes(nodes_a, zone=zone_name, base=base_name)
        sample.set_nodes(nodes_b, zone=zone_name, base=base_name)

        got = sample.get_nodes(zone=zone_name, base=base_name)
        assert np.allclose(got, nodes_b)

    # -------------------------------------------------------------------------#
    def test_get_elements_empty(self, sample: Sample):
        assert sample.get_elements() == {}

    def test_get_elements(self, sample_with_tree: Sample, triangles):
        assert list(sample_with_tree.get_elements().keys()) == ["TRI_3"]
        print(f"{triangles=}")
        print(f"{sample_with_tree.get_elements()=}")
        assert np.all(sample_with_tree.get_elements()["TRI_3"] == triangles)

    def test_get_elements_concatenates_sections(self, sample_with_sections: Sample):
        elements = sample_with_sections.get_elements("Zone", "Fluid")
        assert {k: v.tolist() for k, v in elements.items()} == {
            "TRI_3": [[0, 1, 2], [0, 2, 3], [2, 3, 4]],
            "BAR_2": [[0, 1]],
        }

    @pytest.mark.parametrize("offsets", [None, [0, 5, 9, 11, 14, 19]])
    def test_get_elements_splits_mixed_section(
        self, sample_with_mixed_section, tmp_path, offsets
    ):
        sample = sample_with_mixed_section
        if offsets is not None:
            zone_node = sample.get_zone("Zone", "Fluid")
            CGU.getNodeByPath(zone_node, "mixed/ElementStartOffset")[1] = np.array(
                offsets
            )
        sample.save_to_dir(tmp_path / "sample")
        for current in (sample, Sample.load_from_dir(tmp_path / "sample")):
            elements = current.get_elements("Zone", "Fluid")
            assert {k: v.tolist() for k, v in elements.items()} == {
                "TRI_3": [[0, 1, 2], [0, 2, 3], [1, 2, 4], [2, 3, 4]],
                "BAR_2": [[0, 1], [3, 4]],
                "QUAD_4": [[0, 1, 2, 3], [1, 2, 3, 4]],
                "NODE": [[4]],
            }
        assert "QUAD_4 (2)" in sample.summarize()

    @pytest.mark.parametrize(
        ("connectivity", "offsets"),
        [
            ([CGK.TRI_3, 1, 2], None),
            ([99, 1, 2, 3], None),
            ([-1, 1, 2, 3], None),
            ([CGK.NGON_n, 1, 2, 3], None),
            ([99, 1, 2, 3], [0, 4]),
            ([CGK.NGON_n], [0, 1]),
            ([CGK.TRI_3, 1, 2, 3], [0, 3]),
            ([CGK.TRI_3, 1, 2, 3], [0, 9, 4]),
            ([CGK.TRI_3, 1, 2, 3], [0, -4, 4]),
            ([CGK.TRI_3, 1, 2, 3, CGK.NODE, 1], [0, 3, 6]),
        ],
    )
    def test_get_elements_invalid_mixed_section(
        self, sample_with_sections, connectivity, offsets
    ):
        zone_node = sample_with_sections.get_zone("Zone", "Fluid")
        _add_mixed(zone_node, [5, 5], connectivity, offsets)
        with pytest.raises(ValueError, match="'mixed' has an invalid"):
            sample_with_sections.get_elements("Zone", "Fluid")

    def test_get_elements_empty_mixed_section(self, sample_with_sections):
        expected = list(sample_with_sections.get_elements("Zone", "Fluid"))
        zone_node = sample_with_sections.get_zone("Zone", "Fluid")
        _add_mixed(zone_node, [5, 4], np.empty(0, dtype=int))
        assert list(sample_with_sections.get_elements("Zone", "Fluid")) == expected

    @pytest.mark.parametrize(("etype", "size"), [("NODE", 1), ("BAR_5", 5)])
    def test_get_elements_of_unusual_size(self, sample_with_sections, etype, size):
        zone_node = sample_with_sections.get_zone("Zone", "Fluid")
        nodes = np.arange(1, size + 1)
        CGL.newElements(zone_node, "section", etype, np.array([5, 5]), nodes)
        elements = sample_with_sections.get_elements("Zone", "Fluid")
        assert elements[etype].tolist() == [list(range(size))]

    @pytest.mark.parametrize("etype", ["NGON_n", "NFACE_n"])
    def test_get_elements_refuses_polyhedral_sections(
        self, sample_with_sections, etype
    ):
        zone_node = sample_with_sections.get_zone("Zone", "Fluid")
        CGL.newElements(
            zone_node,
            "poly",
            etype,
            np.array([5, 5]),
            np.arange(1, 4),
            np.array([0, 3]),
        )
        with pytest.raises(ValueError, match=f"'poly' has element type {etype}"):
            sample_with_sections.get_elements("Zone", "Fluid")
        assert f"'poly' has element type {etype}" in sample_with_sections.summarize()

    # -------------------------------------------------------------------------#
    def test_get_field_names(self, sample: Sample):
        assert sample.get_field_names() == []
        assert sample.get_field_names(location="CellCenter") == []

    def test_get_field_names_full(self, full_sample):
        full_sample.get_field_names()

    def test_get_field_names_several_bases(self):
        sample = Sample()
        sample.init_tree(time=-0.1)
        sample.init_tree(time=1.0)
        sample.init_base(topological_dim=1, physical_dim=2, base="Base_1_2", time=-0.1)
        sample.init_base(topological_dim=2, physical_dim=2, base="Base_2_2", time=-0.1)
        sample.init_base(topological_dim=1, physical_dim=3, base="Base_1_3", time=1.0)
        sample.init_base(topological_dim=3, physical_dim=3, base="Base_3_3", time=1.0)
        sample.init_zone(
            zone_shape=np.array([[5, 3, 0]]),
            zone="Zone_1",
            base="Base_1_2",
            time=-0.1,
        )
        sample.init_zone(
            zone_shape=np.array([[5, 3, 0]]),
            zone="Zone_2",
            base="Base_1_2",
            time=-0.1,
        )
        sample.init_zone(
            zone_shape=np.array([[5, 3, 0]]),
            zone="Zone_1",
            base="Base_2_2",
            time=-0.1,
        )
        sample.init_zone(
            zone_shape=np.array([[5, 3, 0]]),
            zone="Zone_2",
            base="Base_2_2",
            time=-0.1,
        )
        sample.init_zone(
            zone_shape=np.array([[5, 3, 0]]),
            zone="Zone_1",
            base="Base_1_3",
            time=1.0,
        )
        sample.init_zone(
            zone_shape=np.array([[5, 3, 0]]),
            zone="Zone_2",
            base="Base_1_3",
            time=1.0,
        )
        sample.init_zone(
            zone_shape=np.array([[5, 3, 0]]),
            zone="Zone_1",
            base="Base_3_3",
            time=1.0,
        )
        sample.init_zone(
            zone_shape=np.array([[5, 3, 0]]),
            zone="Zone_2",
            base="Base_3_3",
            time=1.0,
        )
        sample.add_field(
            name="vertex_Zone_1_Base_1_2_t_m0.1",
            field=np.random.randn(5),
            location="Vertex",
            zone="Zone_1",
            base="Base_1_2",
            time=-0.1,
        )
        sample.add_field(
            name="cell_Zone_1_Base_1_2_t_m0.1",
            field=np.random.randn(3),
            location="CellCenter",
            zone="Zone_1",
            base="Base_1_2",
            time=-0.1,
        )
        sample.add_field(
            name="vertex_Zone_2_Base_1_2_t_m0.1",
            field=np.random.randn(5),
            location="Vertex",
            zone="Zone_2",
            base="Base_1_2",
            time=-0.1,
        )
        sample.add_field(
            name="cell_Zone_2_Base_1_2_t_m0.1",
            field=np.random.randn(3),
            location="CellCenter",
            zone="Zone_2",
            base="Base_1_2",
            time=-0.1,
        )
        sample.add_field(
            name="vertex_Zone_1_Base_2_2_t_m0.1",
            field=np.random.randn(5),
            location="Vertex",
            zone="Zone_1",
            base="Base_2_2",
            time=-0.1,
        )
        sample.add_field(
            name="cell_Zone_1_Base_2_2_t_m0.1",
            field=np.random.randn(3),
            location="CellCenter",
            zone="Zone_1",
            base="Base_2_2",
            time=-0.1,
        )
        sample.add_field(
            name="vertex_Zone_2_Base_2_2_t_m0.1",
            field=np.random.randn(5),
            location="Vertex",
            zone="Zone_2",
            base="Base_2_2",
            time=-0.1,
        )
        sample.add_field(
            name="cell_Zone_2_Base_2_2_t_m0.1",
            field=np.random.randn(3),
            location="CellCenter",
            zone="Zone_2",
            base="Base_2_2",
            time=-0.1,
        )
        sample.add_field(
            name="vertex_Zone_1_Base_1_3_t_1.0",
            field=np.random.randn(5),
            location="Vertex",
            zone="Zone_1",
            base="Base_1_3",
            time=1.0,
        )
        sample.add_field(
            name="cell_Zone_1_Base_1_3_t_1.0",
            field=np.random.randn(3),
            location="CellCenter",
            zone="Zone_1",
            base="Base_1_3",
            time=1.0,
        )
        sample.add_field(
            name="vertex_Zone_2_Base_1_3_t_1.0",
            field=np.random.randn(5),
            location="Vertex",
            zone="Zone_2",
            base="Base_1_3",
            time=1.0,
        )
        sample.add_field(
            name="cell_Zone_2_Base_1_3_t_1.0",
            field=np.random.randn(3),
            location="CellCenter",
            zone="Zone_2",
            base="Base_1_3",
            time=1.0,
        )
        sample.add_field(
            name="vertex_Zone_1_Base_3_3_t_1.0",
            field=np.random.randn(5),
            location="Vertex",
            zone="Zone_1",
            base="Base_3_3",
            time=1.0,
        )
        sample.add_field(
            name="cell_Zone_1_Base_3_3_t_1.0",
            field=np.random.randn(3),
            location="CellCenter",
            zone="Zone_1",
            base="Base_3_3",
            time=1.0,
        )
        sample.add_field(
            name="vertex_Zone_2_Base_3_3_t_1.0",
            field=np.random.randn(5),
            location="Vertex",
            zone="Zone_2",
            base="Base_3_3",
            time=1.0,
        )
        sample.add_field(
            name="cell_Zone_2_Base_3_3_t_1.0",
            field=np.random.randn(3),
            location="CellCenter",
            zone="Zone_2",
            base="Base_3_3",
            time=1.0,
        )
        expected_field_names = [
            "vertex_Zone_1_Base_1_2_t_m0.1",
            "cell_Zone_1_Base_1_2_t_m0.1",
            "vertex_Zone_2_Base_1_2_t_m0.1",
            "cell_Zone_2_Base_1_2_t_m0.1",
            "vertex_Zone_1_Base_2_2_t_m0.1",
            "cell_Zone_1_Base_2_2_t_m0.1",
            "vertex_Zone_2_Base_2_2_t_m0.1",
            "cell_Zone_2_Base_2_2_t_m0.1",
            "vertex_Zone_1_Base_1_3_t_1.0",
            "cell_Zone_1_Base_1_3_t_1.0",
            "vertex_Zone_2_Base_1_3_t_1.0",
            "cell_Zone_2_Base_1_3_t_1.0",
            "vertex_Zone_1_Base_3_3_t_1.0",
            "cell_Zone_1_Base_3_3_t_1.0",
            "vertex_Zone_2_Base_3_3_t_1.0",
            "cell_Zone_2_Base_3_3_t_1.0",
        ]
        assert sample.get_field_names() == sorted(set(expected_field_names))
        sample.add_field(
            name="field_of_ints",
            field=np.arange(5),
            zone="Zone_2",
            base="Base_3_3",
            time=1.0,
        )
        field = sample.get_field(
            "field_of_ints", zone="Zone_2", base="Base_3_3", time=1.0
        )
        assert field.dtype == np.float64

    def test_get_field_empty(self, sample: Sample):
        assert sample.get_field("missing_field_name") is None
        assert sample.get_field("missing_field_name", location="CellCenter") is None

    def test_get_field(self, sample_with_tree):
        assert sample_with_tree.get_field("missing_field") is None
        assert sample_with_tree.get_field("test_node_field_1").shape == (5,)
        assert sample_with_tree.get_field(
            "test_elem_field_1", location="CellCenter"
        ).shape == (3,)

    def test_get_field_from_user_defined_data_lowercase_gridlocation(
        self, sample: Sample, base_name: str, zone_name: str
    ):
        sample.init_base(2, 2, base_name)
        sample.init_zone(np.array([3, 0, 0]), zone=zone_name, base=base_name)

        zone_node = sample.get_zone(zone=zone_name, base=base_name)
        udd = CGL.newUserDefinedData(zone_node, "ItgPointData")
        CGL.newDataArray(
            udd,
            "gridlocation",
            value=np.frombuffer("Vertex".encode("ascii"), dtype="S1"),
        )
        CGL.newDataArray(udd, "my_udd_field", value=np.array([1.0, 2.0, 3.0]))

        assert (
            sample.get_field("my_udd_field", zone=zone_name, base=base_name) is not None
        )
        assert "my_udd_field" in sample.get_field_names(
            zone=zone_name, base=base_name, location="Vertex"
        )

    def test_add_field_not_an_array(self, sample: Sample):
        with pytest.raises(TypeError, match="field must be a numpy array, got list"):
            # Without the checks of beartype, which `python -O` disables
            Sample.add_field.__wrapped__(sample, "f", [1.0, 2.0])

    def test_add_field_vertex(self, sample: Sample, vertex_field, zone_name, base_name):
        sample.init_base(3, 3, base_name)
        with pytest.raises(KeyError):
            sample.add_field(
                name="test_node_field_2",
                field=vertex_field,
                zone=zone_name,
                base=base_name,
            )
        with pytest.raises(ValueError):
            sample.add_field(
                name="test_node_field_2",
                field=np.zeros((5, 2)),
                zone=zone_name,
                base=base_name,
            )
        sample.init_zone(np.array([[5, 3, 0]]), zone=zone_name, base=base_name)
        sample.add_field(
            name="test_node_field_2",
            field=vertex_field,
            zone=zone_name,
            base=base_name,
        )
        with pytest.raises(ValueError):
            sample.add_field(
                name="test_node_field_2",
                field=np.zeros(13),
                zone=zone_name,
                base=base_name,
            )

    def test_add_field_cell_center(
        self, sample: Sample, cell_center_field, zone_name, base_name
    ):
        sample.init_base(3, 3, base_name)
        with pytest.raises(KeyError):
            sample.add_field(
                name="test_elem_field_2",
                field=cell_center_field,
                location="CellCenter",
                zone=zone_name,
                base=base_name,
            )
        sample.init_zone(np.array([[5, 3, 0]]), zone=zone_name, base=base_name)
        sample.add_field(
            name="test_elem_field_2",
            location="CellCenter",
            field=cell_center_field,
            zone=zone_name,
            base=base_name,
        )
        with pytest.raises(ValueError):
            sample.add_field(
                name="test_elem_field_2",
                location="CellCenter",
                field=np.zeros(13),
                zone=zone_name,
                base=base_name,
            )

    def test_add_field_vertex_already_present(
        self, sample_with_tree: Sample, vertex_field
    ):
        # with pytest.raises(KeyError):
        sample_with_tree.show_tree()
        sample_with_tree.add_field(
            name="test_node_field_1",
            field=vertex_field,
            zone="Zone",
            base="Base_2_2",
        )

    def test_add_field_cell_center_already_present(
        self, sample_with_tree: Sample, cell_center_field
    ):
        # with pytest.raises(KeyError):
        sample_with_tree.show_tree()
        sample_with_tree.add_field(
            name="test_elem_field_1",
            field=cell_center_field,
            location="CellCenter",
            zone="Zone",
            base="Base_2_2",
        )

    def test_fields_without_grid_location(self, sample_with_sections: Sample):
        """A solution without GridLocation is at the vertices."""
        zone_node = sample_with_sections.get_zone("Zone", "Fluid")
        solution = CGL.newFlowSolution(zone_node, "Solution", "Vertex")
        solution[2].clear()
        CGL.newDataArray(solution, "p", np.zeros(5))
        CGL.newUserDefinedData(zone_node, "Notes")  # neither fields nor location
        kwargs = {"zone": "Zone", "base": "Fluid"}

        assert sample_with_sections.get_field_names(**kwargs) == ["p"]
        assert sample_with_sections.get_field_names("CellCenter", **kwargs) == []
        assert sample_with_sections.get_field("p", **kwargs).tolist() == [0.0] * 5

        sample_with_sections.add_field("q", np.ones(5), **kwargs)
        assert [child[0] for child in solution[2]] == ["p", "q"]
        sample_with_sections.add_field("c", np.ones(3), "CellCenter", **kwargs)
        assert sample_with_sections.get_field("c", "CellCenter", **kwargs).size == 3
        sample_with_sections.del_field("p", **kwargs)
        assert sample_with_sections.get_field_names("Vertex", **kwargs) == ["q"]

    def test_add_field_writes_in_one_solution(self, sample_with_sections: Sample):
        kwargs = {"zone": "Zone", "base": "Fluid"}
        zone_node = sample_with_sections.get_zone(**kwargs)
        partial, first, second = [
            CGL.newFlowSolution(zone_node, name, "Vertex")
            for name in ("Partial", "First", "Second")
        ]
        CGU.newNode("PointList", np.array([[1, 2]]), [], "IndexArray_t", partial)
        CGL.newDataArray(second, "p", np.zeros(5))
        p, q = np.arange(5.0), np.arange(5)

        sample_with_sections.add_field("p", p, **kwargs)
        sample_with_sections.add_field("q", q, **kwargs)

        assert sample_with_sections.get_field("p", **kwargs).tolist() == p.tolist()
        assert sample_with_sections.get_field("q", **kwargs).tolist() == q.tolist()
        assert CGU.hasChildName(first, "p") is None
        assert CGU.hasChildName(first, "q") is not None
        assert CGU.hasChildName(second, "q") is None
        assert p.tolist() == [0, 1, 2, 3, 4] and q.dtype == np.int64

        CGL.newDataArray(first, "p", np.zeros(5))
        CGL.newDataArray(partial, "r", np.zeros(2))
        for name in ("p", "r"):
            with pytest.raises(ValueError, match="solution nodes"):
                sample_with_sections.add_field(name, p, **kwargs)
            sample_with_sections.del_field(name, **kwargs)
            assert sample_with_sections.get_field(name, **kwargs) is None
            sample_with_sections.add_field(name, p, **kwargs)
            assert sample_with_sections.get_field(name, **kwargs).size == 5

    @pytest.mark.parametrize("name", ["GridLocation", "PointList"])
    def test_add_field_refuses_the_names_of_metadata(self, sample_with_sections, name):
        kwargs = {"zone": "Zone", "base": "Fluid"}
        for _ in range(2):  # without, then with a solution
            before = copy.deepcopy(sample_with_sections.get_zone(**kwargs))
            with pytest.raises(ValueError, match=name):
                sample_with_sections.add_field(name, np.ones(5), **kwargs)
            assert compare_cgns_trees(before, sample_with_sections.get_zone(**kwargs))
            sample_with_sections.add_field("p", np.ones(5), **kwargs)

    def test_add_field_refuses_an_occupied_solution_name(self, sample_with_sections):
        kwargs = {"zone": "Zone", "base": "Fluid"}
        zone_node = sample_with_sections.get_zone(**kwargs)
        CGL.newFlowSolution(zone_node, "CellCenterFields", "Vertex")
        with pytest.raises(ValueError, match="already exists"):
            sample_with_sections.add_field("c", np.ones(3), "CellCenter", **kwargs)

    @pytest.mark.parametrize(
        ("shape", "n_nodes", "n_cells"), [((3, 4), 12, 6), ((2, 3, 4), 24, 6)]
    )
    def test_add_field_structured_zone(self, shape, n_nodes, n_cells, capsys):
        sample = _structured_sample(shape)
        for location, size in [("Vertex", n_nodes), ("CellCenter", n_cells)]:
            sample.add_field("p", np.arange(float(size)), location)
            assert sample.get_field("p", location).size == size
            for wrong_size in (shape[0], shape[0] - 1, size + 1):
                with pytest.raises(ValueError, match="based on the zone"):
                    sample.add_field("p", np.zeros(wrong_size), location)
        summarize_cgns_tree(sample.get_tree(), verbose=False)
        out = capsys.readouterr().out
        assert f"Number of Nodes: {n_nodes}\n" in out
        assert f"Number of Elements: {n_cells}\n" in out

    def test_del_field_existing(self, sample_with_tree):
        with pytest.raises(KeyError):
            sample_with_tree.del_field(
                name="unknown",
                location="CellCenter",
                zone="Zone",
                base="Base_2_2",
            )
        with pytest.raises(KeyError):
            sample_with_tree.del_field(
                name="unknown",
                location="CellCenter",
                zone="unknown_zone",
                base="Base_2_2",
            )

    def test_del_field_nonexistent(self, base_name):
        sample = Sample()
        sample.init_base(2, 2, base_name)
        with pytest.raises(KeyError):
            sample.del_field(
                name="unknown",
                location="CellCenter",
                zone="unknown_zone",
                base=base_name,
            )

    def test_del_field_in_zone(self, zone_name, base_name, cell_center_field):
        sample = Sample()
        sample.init_base(3, 3, base_name)
        sample.init_zone(np.array([[5, 3, 0]]), zone=zone_name, base=base_name)
        sample.add_field(
            name="test_elem_field_1",
            field=cell_center_field,
            location="CellCenter",
            zone=zone_name,
            base=base_name,
        )

        # Add field 'test_elem_field_2'
        sample.add_field(
            name="test_elem_field_2",
            field=cell_center_field,
            location="CellCenter",
            zone=zone_name,
            base=base_name,
        )
        assert isinstance(
            sample.get_field(
                name="test_elem_field_2",
                location="CellCenter",
                zone=zone_name,
                base=base_name,
            ),
            np.ndarray,
        )

        # Del field 'test_elem_field_2'
        new_tree = sample.del_field(
            name="test_elem_field_2",
            location="CellCenter",
            zone=zone_name,
            base=base_name,
        )

        # Testing new tree on field 'test_elem_field_2'
        new_sample = Sample()
        new_sample.add_tree(new_tree)

        assert (
            new_sample.get_field(
                name="test_elem_field_2",
                location="CellCenter",
                zone=zone_name,
                base=base_name,
            )
            is None
        )
        fields = new_sample.get_field_names(
            location="CellCenter", zone=zone_name, base=base_name
        )

        assert "test_elem_field_2" not in fields
        assert "test_elem_field_1" in fields

        # Del field 'test_elem_field_1'
        new_tree = sample.del_field(
            name="test_elem_field_1",
            location="CellCenter",
            zone=zone_name,
            base=base_name,
        )

        # Testing new tree on field 'test_elem_field_1'
        new_sample = Sample()
        new_sample.add_tree(new_tree)

        assert (
            new_sample.get_field(
                name="test_elem_field_1",
                location="CellCenter",
                zone=zone_name,
                base=base_name,
            )
            is None
        )
        fields = new_sample.get_field_names(
            location="CellCenter", zone=zone_name, base=base_name
        )
        assert len(fields) == 0

    # -------------------------------------------------------------------------#
    def test_get_feature_by_path(self, sample_with_tree_and_scalar):
        sample_with_tree_and_scalar.get_feature_by_path(
            "Base_2_2/Zone/Elements_TRI_3/ElementConnectivity", 0.0
        )

    @pytest.mark.parametrize(
        "time", [None, 0, 0.0, np.float32(0), np.float64(0)], ids=repr
    )
    def test_get_feature_by_path_time_types(self, sample_with_tree, time):
        path = "Base_2_2/Zone/GridCoordinates/CoordinateX"
        value = sample_with_tree.get_feature_by_path(path, time)
        assert np.array_equal(value, sample_with_tree.get_nodes()[:, 0])

    def test_feature_paths_of_empty_sample(self, sample):
        assert sample.get_feature_paths_by_type("field") == []
        assert sample.get_feature_by_path("Base_2_2/Zone") is None
        with pytest.raises(KeyError):
            sample.del_feature_by_path("Base_2_2/Zone")

    def test_get_feature_from_identifier(self, sample_with_tree_and_scalar):
        assert (
            sample_with_tree_and_scalar.get_feature_by_path(
                "Base_2_2/Zone/GridCoordinates/CoordinateX"
            )
            is not None
        )
        print(sample_with_tree_and_scalar.show_tree())
        assert (
            sample_with_tree_and_scalar.get_feature_by_path(
                "Base_2_2/Zone/VertexFields/test_node_field_1"
            )
            is not None
        )
        assert (
            sample_with_tree_and_scalar.get_feature_by_path("Global/test_scalar_1")
            is not None
        )

    def test_update_feature_by_path(self, sample_with_tree):
        path = "Base_2_2/Zone/VertexFields/test_node_field_1"
        new_value = np.linspace(0.0, 1.0, 5)

        sample_with_tree.update_feature_by_path(path, new_value)

        assert np.allclose(sample_with_tree.get_feature_by_path(path), new_value)

    @pytest.mark.parametrize("ndim", [1, 2])
    def test_update_feature_by_path_reshapes_a_copy(self, sample, ndim):
        sample.init_base(2, 2, "Fluid")
        sample.get_base()[2].append(["a", np.zeros((2, 3)), [], "DataArray_t"])
        value = np.arange(6.0) if ndim == 1 else np.arange(6.0).reshape(2, 3)
        original = value.copy()

        sample.update_feature_by_path("Fluid/a", value)

        np.testing.assert_array_equal(value, original, strict=True)
        expected = [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
        assert sample.get_feature_by_path("Fluid/a").tolist() == expected
        for shape in [(3, 2), (1, 6), (5,)]:
            with pytest.raises(ValueError, match="incomming data has shape"):
                sample.update_feature_by_path("Fluid/a", np.zeros(shape))
        assert sample.get_feature_by_path("Fluid/a").tolist() == expected

    def test_update_feature_by_path_0d_and_empty_node(self, sample):
        sample.add_global("P", 1.0)
        sample.update_feature_by_path("Global/P", np.array(-45.0))
        assert sample.get_global("P") == -45.0
        sample.init_base(2, 2, "Fluid")
        sample.init_zone(np.array([[3, 1, 0]]), base="Fluid")
        sample.set_nodes(np.zeros((3, 2)), base="Fluid")
        with pytest.raises(ValueError, match="incomming data has shape"):
            sample.update_feature_by_path("Fluid/Zone/GridCoordinates", np.array(1.0))

    def test_update_feature_by_path_creates_no_tree(self, sample):
        with pytest.raises(KeyError):
            sample.update_feature_by_path("Global/P", np.ones(1))
        assert sample.data == {}
        sample.add_global("P", 1.0, time=1.0)
        for path, time in [("Global/P", 0.0), ("Other/P", 1.0)]:
            with pytest.raises(KeyError):
                sample.update_feature_by_path(path, np.ones(1), time=time)
        assert list(sample.data) == [1.0]

    def test_update_feature_by_path_at_specific_time(self, sample, tree):
        path = "Base_2_2/Zone/VertexFields/test_node_field_1"
        time_0_value = np.linspace(0.0, 1.0, 5)
        time_1_value = np.linspace(10.0, 14.0, 5)

        sample.add_tree(copy.deepcopy(tree), time=0.0)
        sample.add_tree(copy.deepcopy(tree), time=1.0)
        sample.update_feature_by_path(path, time_0_value, time=0.0)
        sample.update_feature_by_path(path, time_1_value, time=1.0)

        assert np.allclose(sample.get_feature_by_path(path, time=0.0), time_0_value)
        assert np.allclose(sample.get_feature_by_path(path, time=1.0), time_1_value)

    def test_update_feature_by_path_rejects_unknown_path(self, sample_with_tree):
        with pytest.raises(KeyError, match="There is no node at path"):
            sample_with_tree.update_feature_by_path(
                "Base_2_2/Zone/VertexFields/missing_field",
                np.zeros(5),
            )

    def test_update_feature_by_path_rejects_incompatible_shape(self, sample_with_tree):
        with pytest.raises(ValueError, match="incomming data has shape"):
            sample_with_tree.update_feature_by_path(
                "Base_2_2/Zone/VertexFields/test_node_field_1",
                np.zeros(6),
            )

    def test_get_feature_paths_by_type(self, sample_with_tree_and_scalar):

        feat_paths = sample_with_tree_and_scalar.get_feature_paths_by_type("field")
        assert "Base_2_2/Zone/VertexFields/big_node_field" in feat_paths
        assert "Base_2_2/Zone/VertexFields/test_node_field_1" in feat_paths
        assert "Base_2_2/Zone/VertexFields/OriginalIds" in feat_paths
        assert "Base_2_2/Zone/CellCenterFields/test_elem_field_1" in feat_paths
        assert "Base_2_2/Zone/CellCenterFields/OriginalIds" in feat_paths

        feat_paths = sample_with_tree_and_scalar.get_feature_paths_by_type("global")
        assert "Global/r" in feat_paths
        assert "Global/test_scalar_1" in feat_paths

        feat_paths = sample_with_tree_and_scalar.get_feature_paths_by_type("coordinate")
        assert "Base_2_2/Zone/GridCoordinates/CoordinateX" in feat_paths
        assert "Base_2_2/Zone/GridCoordinates/CoordinateY" in feat_paths

        feat_paths = sample_with_tree_and_scalar.get_feature_paths_by_type(
            "boundary_condition"
        )
        assert "Base_2_2/Zone/ZoneBC/tag" in feat_paths
        assert "Base_2_2/Zone/ZoneBC/tag/PointList" in feat_paths
        assert "Base_2_2/Zone/ZoneBC/tag/GridLocation" in feat_paths

        feat_paths = sample_with_tree_and_scalar.get_feature_paths_by_type("elements")
        assert "Base_2_2/Zone/Elements_TRI_3/ElementRange" in feat_paths
        assert "Base_2_2/Zone/Elements_TRI_3/ElementConnectivity" in feat_paths

    # -------------------------------------------------------------------------#
    def test_save(self, sample_with_tree_and_scalar, tmp_path):
        save_dir = tmp_path / "test_dir"
        sample_with_tree_and_scalar.save_to_dir(save_dir)
        assert save_dir.is_dir()
        with pytest.raises(ValueError):
            sample_with_tree_and_scalar.save_to_dir(save_dir, memory_safe=False)
        sample_with_tree_and_scalar.save_to_dir(save_dir, overwrite=True)
        sample_with_tree_and_scalar.save_to_dir(
            save_dir, overwrite=True, memory_safe=True
        )

    @pytest.mark.parametrize("memory_safe", [False, True])
    def test_save_keeps_arrays_and_caller_tree(self, sample, tmp_path, memory_safe):
        arrays = {
            "c_order": np.arange(6.0).reshape(2, 3),
            "f_order": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
            "strided": np.arange(12.0).reshape(3, 4)[:, ::2],
        }
        sample.init_base(2, 2, "Base")
        base = sample.get_base("Base")
        for name, value in arrays.items():
            base[2].append([name, value, [], "DataArray_t"])
        expected = copy.deepcopy(sample.get_tree())

        sample.save_to_dir(tmp_path / "sample", memory_safe=memory_safe)

        assert CGU.checkSameTree(sample.get_tree(), expected)
        assert [p.name for p in (tmp_path / "sample/meshes").iterdir()] == [
            "mesh_000000000.cgns"
        ]
        loaded = Sample.load_from_dir(tmp_path / "sample")
        for name, value in arrays.items():
            assert CGU.getNodeByPath(base, name)[1] is value
            assert value.flags.writeable
            actual = loaded.get_feature_by_path(f"Base/{name}")
            assert actual.dtype == value.dtype
            np.testing.assert_array_equal(actual, value, strict=True)

    def test_save_memory_safe_worker_failure(self, sample, tmp_path, monkeypatch):
        sample.add_global("value", 1.0)
        worker = tmp_path / "worker.py"
        worker.write_text("raise SystemExit(3)")
        monkeypatch.setattr("plaid.containers.sample.CGNS_WORKER", worker)
        with pytest.raises(subprocess.CalledProcessError):
            sample.save_to_dir(tmp_path / "sample", memory_safe=True)
        assert not (tmp_path / "sample").exists()

    def test_save_unicode_string(self, sample, tmp_path):
        sample.add_global("value", np.array(["abc"]))
        sample.save_to_dir(tmp_path / "sample")
        loaded = Sample.load_from_dir(tmp_path / "sample")
        assert loaded.get_feature_by_path("Global/value").tobytes() == b"abc"

    @pytest.mark.parametrize("memory_safe", [False, True])
    def test_save_longlong(self, sample, tmp_path, memory_safe):
        """NumPy says that longlong equals int64, but pyCGNS does not write it."""
        value = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.longlong)
        sample.add_global("value", value)
        sample.save_to_dir(tmp_path / "sample", memory_safe=memory_safe)
        loaded = Sample.load_from_dir(tmp_path / "sample").get_global("value")
        assert loaded.dtype == "int64"
        assert loaded.tolist() == [[1, 2, 3], [4, 5, 6]]

    @pytest.mark.parametrize("folder_exists", [False, True])
    def test_refused_save_leaves_nothing(self, sample, tmp_path, folder_exists):
        path = tmp_path / "sample"
        if folder_exists:
            path.mkdir()
        sample.add_global("value", 1.0, time=0.0)
        sample.add_global("bad", np.array([True]), time=1.0)
        with pytest.raises(TypeError, match="bad"):
            sample.save_to_dir(path)
        assert list(tmp_path.rglob("*")) == ([path] if folder_exists else [])

    @pytest.mark.parametrize("dtype", ["bool", "int16", "float16", ">f8", "ulonglong"])
    def test_save_unsupported_dtype(self, sample, tmp_path, dtype):
        sample.add_global("value", np.ones(3, dtype=dtype))
        with pytest.raises(TypeError, match="value"):
            sample.save_to_dir(tmp_path / "sample")

    @pytest.mark.parametrize("memory_safe", [False, True])
    def test_failed_overwrite_keeps_old_sample(
        self, sample, tmp_path, monkeypatch, memory_safe
    ):
        sample.add_global("value", 1.0)
        sample.save_to_dir(tmp_path / "sample")
        if memory_safe:
            worker = tmp_path / "worker.py"
            worker.write_text("raise SystemExit(3)")
            monkeypatch.setattr("plaid.containers.sample.CGNS_WORKER", worker)
            error = subprocess.CalledProcessError
        else:
            sample.add_global("bad", np.ones(3, dtype="int16"))
            error = TypeError
        before = sorted(tmp_path.iterdir())

        with pytest.raises(error):
            sample.save_to_dir(
                tmp_path / "sample", overwrite=True, memory_safe=memory_safe
            )

        assert sorted(tmp_path.iterdir()) == before
        assert Sample.load_from_dir(tmp_path / "sample").get_global("value") == 1.0

    def test_overwrite_replaces_old_sample(self, sample, tmp_path):
        for time in (0.0, 1.0):
            sample.add_global("value", time, time=time)
        sample.save_to_dir(tmp_path / "sample")
        sample.del_tree(0.0)
        sample.save_to_dir(tmp_path / "sample", overwrite=True)
        assert [p.name for p in tmp_path.iterdir()] == ["sample"]
        assert list(Sample.load_from_dir(tmp_path / "sample").data) == [1.0]

    def test_overwrite_restores_old_sample_if_swap_fails(
        self, sample, tmp_path, monkeypatch
    ):
        sample.add_global("value", 1.0, time=0.0)
        sample.save_to_dir(tmp_path / "sample")
        rename = Path.rename

        def failing_rename(source, target):
            if source.name == "new":
                raise OSError("no swap")
            return rename(source, target)

        monkeypatch.setattr(Path, "rename", failing_rename)
        with pytest.raises(OSError, match="no swap"):
            sample.save_to_dir(tmp_path / "sample", overwrite=True)
        assert [p.name for p in tmp_path.iterdir()] == ["sample"]
        assert list(Sample.load_from_dir(tmp_path / "sample").data) == [0.0]

    def test_save_zero_length_array(self, sample_with_sections, tmp_path, caplog):
        """CGNS files cannot store zero-length arrays: they are loaded as None."""
        sample = sample_with_sections
        zone_node = sample.get_zone("Zone", "Fluid")
        CGL.newElements(
            zone_node, "empty", "QUAD_4", np.array([5, 4]), np.zeros(0, dtype=int)
        )
        assert sample.get_elements("Zone", "Fluid")["QUAD_4"].shape == (0, 4)
        with caplog.at_level("WARNING", logger="plaid.containers.sample"):
            sample.save_to_dir(tmp_path / "sample")
        assert "'ElementConnectivity' has a zero-length array" in caplog.text

        loaded = Sample.load_from_dir(tmp_path / "sample")
        path = "Fluid/Zone/empty/ElementConnectivity"
        assert loaded.get_feature_by_path(path) is None
        assert loaded.get_elements("Zone", "Fluid")["QUAD_4"].shape == (0, 4)

    def test_load_from_dir(self, sample_with_tree_and_scalar, tmp_path):
        save_dir = tmp_path / "test_dir"
        sample_with_tree_and_scalar.save_to_dir(save_dir)
        new_sample = Sample.load_from_dir(save_dir)
        assert CGU.checkSameTree(
            sample_with_tree_and_scalar.get_tree(),
            new_sample.get_tree(),
        )

    # -------------------------------------------------------------------------#
    def test___repr___empty(self, sample):
        print(sample)

    def test___repr__with_scalar(self, sample_with_scalar):
        print(sample_with_scalar)

    def test___repr__with_tree(self, sample_with_tree):
        print(sample_with_tree)

    def test___repr__with_tree_and_scalar(self, sample_with_tree_and_scalar):
        print(sample_with_tree_and_scalar)

    def test___repr__full_sample(self, full_sample):
        print(full_sample)

    # -------------------------------------------------------------------------#

    def test_summarize_empty(self, sample):
        print(sample.summarize())

    def test_summarize_with_scalar(self, sample_with_scalar):
        value = sample_with_scalar.get_global("test_scalar_1")
        summary = sample_with_scalar.summarize()
        assert f"Scalars (1):\n  - test_scalar_1: {value}\n\n" in summary

    def test_summarize_globals_at_each_time(self, sample: Sample):
        """Show each global at its own time, regardless of the default time."""
        sample.add_global("pressure", 10.0, time=0.0)
        sample.add_global("pressure", 20.0, time=1.0)
        sample.add_global("temperature", 30.0, time=1.0)
        sample.set_default_time(0.0)

        summary = sample.summarize()

        assert (
            "Scalars (3):\n"
            "  - pressure (time=0.0): 10.0\n"
            "  - pressure (time=1.0): 20.0\n"
            "  - temperature (time=1.0): 30.0\n\n"
        ) in summary

    def test_summarize_with_tree(self, sample_with_tree):
        print(sample_with_tree.summarize())

    def test_summarize_with_tree_and_scalar(self, sample_with_tree_and_scalar):
        print(sample_with_tree_and_scalar.summarize())

    def test_check_completeness_empty(self, sample):
        print(sample.check_completeness())

    def test_check_completeness_with_scalar(self, sample_with_scalar):
        print(sample_with_scalar.check_completeness())

    def test_check_completeness_with_tree(self, sample_with_tree):
        print(sample_with_tree.check_completeness())

    def test_check_completeness_with_tree_and_scalar(self, sample_with_tree_and_scalar):
        print(sample_with_tree_and_scalar.check_completeness())


# %% Names outside ASCII


@pytest.fixture()
def small_sample() -> Sample:
    sample = Sample()
    sample.init_base(2, 2, "Base", time=0.0)
    sample.init_zone(np.array([[2, 0, 0]]), zone="Zone", base="Base")
    sample.add_field("f", np.zeros(2))
    sample.add_global("g", 1.0)
    return sample


def _renamed_tree(sample: Sample, path: str) -> list:
    """Copy the tree of a sample, with an accented name for the node at ``path``."""
    tree = copy.deepcopy(sample.get_tree())
    CGU.getNodeByPath(tree, path)[0] = "n\u00e9"
    return tree


def _add_tag(sample: Sample) -> None:
    tree = copy.deepcopy(sample.get_tree())
    zone_bc = CGL.newZoneBC(CGU.getNodeByPath(tree, "/Base/Zone"))
    CGU.newNode("n\u00e9", None, [], CGK.BC_ts, zone_bc)
    sample.add_tree(tree, time=1.0)


@pytest.mark.parametrize(
    "add",
    [
        lambda s: s.init_base(2, 2, "n\u00e9"),
        lambda s: s.init_base(2, 2, "n\u00e9", time=1.0),
        lambda s: s.init_zone(np.array([[2, 0, 0]]), zone="n\u00e9", base="Base"),
        lambda s: s.add_field("n\u00e9", np.zeros(2)),
        lambda s: s.add_global("n\u00e9", 1.0),
        lambda s: s.add_global("n\u00e9", 1.0, time=1.0),
        lambda s: s.set_default_base("n\u00e9", 0.0),
        lambda s: s.set_default_zone_base("n\u00e9", "Base", 0.0),
        lambda s: s.add_tree(_renamed_tree(s, "/Base"), time=0.0),
        lambda s: s.add_tree(_renamed_tree(s, "/Base/Zone"), time=1.0, in_place=True),
        lambda s: s.add_tree(_renamed_tree(s, "/Global/g"), time=1.0),
        _add_tag,
    ],
    ids=[
        "base",
        "base_new_time",
        "zone",
        "field",
        "global",
        "global_new_time",
        "default_base",
        "default_zone_base",
        "tree_base",
        "tree_zone",
        "tree_global",
        "tag",
    ],
)
def test_non_ascii_name_is_refused_and_sample_unchanged(small_sample, add):
    data = copy.deepcopy(small_sample.data)
    defaults = copy.copy(vars(small_sample.defaults))

    with pytest.raises(ValueError, match="n\u00e9"):
        add(small_sample)

    assert str(small_sample.data) == str(data)
    for name in ("time", "base", "zone"):
        key = f"_default_active_{name}"
        assert vars(small_sample.defaults)[key] == defaults[key]


def test_set_trees_refuses_non_ascii_name(small_sample):
    sample = Sample()
    trees = {
        0.0: small_sample.get_tree(),
        1.0: _renamed_tree(small_sample, "/Base/Zone/VertexFields/f"),
    }
    with pytest.raises(ValueError, match="ASCII.*n\u00e9"):
        sample.set_trees(trees)
    assert not sample.data


@pytest.mark.parametrize("memory_safe", [False, True])
def test_non_ascii_name_of_existing_data(small_sample, tmp_path, memory_safe):
    """Data read from a dataset stays usable, and can be saved once renamed."""
    tree = _renamed_tree(small_sample, "/Base/Zone/VertexFields/f")
    sample = Sample(data={0.0: tree})
    assert sample.get_field_names() == ["n\u00e9"]
    assert sample.get_field("n\u00e9").tolist() == [0.0, 0.0]

    with pytest.raises(ValueError, match="ASCII.*n\u00e9.*[Rr]ename"):
        sample.save_to_dir(tmp_path / "refused", memory_safe=memory_safe)

    sample.add_field("f", sample.get_field("n\u00e9"))
    sample.del_field("n\u00e9")
    sample.save_to_dir(tmp_path / "renamed", memory_safe=memory_safe)
    assert Sample.load_from_dir(tmp_path / "renamed").get_field_names() == ["f"]


def test_load_keeps_other_pycgns_errors(small_sample, tmp_path, monkeypatch):
    small_sample.save_to_dir(tmp_path / "sample")

    def failing(*_):
        raise SystemError("other cause")

    monkeypatch.setattr("plaid.containers.sample.CGM.load", failing)
    with pytest.raises(SystemError, match="other cause"):
        Sample.load_from_dir(tmp_path / "sample")


@pytest.mark.parametrize("memory_safe", [False, True])
def test_long_name_is_refused_instead_of_lost(small_sample, tmp_path, memory_safe):
    """PyCGNS silently drops the nodes whose name has more than 32 characters."""
    tree = small_sample.get_tree()
    name = "x" * 33
    CGU.getNodeByPath(tree, "/Base/Zone/VertexFields/f")[0] = name

    with pytest.raises(ValueError, match=f"32 characters.*{name}"):
        Sample().set_trees({0.0: tree})

    # As read from an existing ``zarr`` or ``hf_datasets`` dataset
    sample = Sample(data={0.0: tree})
    assert sample.get_field(name).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match=f"32 characters.*{name}"):
        sample.save_to_dir(tmp_path / "refused", memory_safe=memory_safe)


def test_load_cgns_file_with_non_ascii_name(small_sample, tmp_path):
    """PyCGNS cannot read such files: the error names the file and the cause."""
    h5py = pytest.importorskip("h5py")
    small_sample.save_to_dir(tmp_path / "sample")
    path = tmp_path / "sample" / "meshes" / "mesh_000000000.cgns"
    with h5py.File(path, "a") as file:
        fields = file["Base/Zone/VertexFields"]
        fields.move("f", "n\u00e9")
        fields["n\u00e9"].attrs["name"] = np.bytes_("n\u00e9".encode().ljust(32, b"\0"))

    with pytest.raises(ValueError, match=r"mesh_000000000\.cgns.*ASCII.*[Rr]ename"):
        Sample.load_from_dir(tmp_path / "sample")


@pytest.mark.parametrize(
    "value",
    ["\u00e9t\u00e9", np.array("\u00e9t\u00e9"), np.array(["\u00e9t\u00e9"])],
    ids=["str", "0d_array", "1d_array"],
)
def test_accented_text_value_round_trip(small_sample, tmp_path, value):
    small_sample.add_global("season", value)
    small_sample.save_to_dir(tmp_path / "sample")
    loaded = Sample.load_from_dir(tmp_path / "sample").get_global("season")
    assert loaded.dtype == "S1"
    assert loaded.tobytes().decode("utf-8") == "\u00e9t\u00e9"


def test_add_global_accented_str_is_utf8(small_sample):
    small_sample.add_global("season", "\u00e9t\u00e9")
    value = small_sample.get_global("season")
    assert value.tobytes().decode("utf-8") == "\u00e9t\u00e9"
