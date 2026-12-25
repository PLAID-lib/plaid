"""This file defines shared pytest fixtures and test configurations."""

import copy
import os
import socket
import sys
from collections import Counter

import pytest

# Each pytest-xdist worker would otherwise start one thread per core. Set it before the
# compiled libraries are imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from Muscat.Bridges.CGNSBridge import MeshToCGNS
from Muscat.MeshTools import MeshCreationTools as MCT

from plaid.containers.sample import Sample
from plaid.infos import Infos
from plaid.types import CGNSTree

_crashes = Counter()


@pytest.hookimpl(optionalhook=True)
def pytest_handlecrashitem(crashitem, report, sched):
    """Run a test again, twice at most, when it kills its pytest-xdist worker.

    On Windows, CGNS.MAP.save of pyCGNS 6.3.5 crashes at times, likely because it reads
    its context after freeing it. Remove this hook once pyCGNS is fixed.
    """
    _crashes[crashitem] += 1
    if sys.platform == "win32" and _crashes[crashitem] <= 2:
        sched.mark_test_pending(crashitem)
        report.outcome = "rerun"


@pytest.fixture()
def loopback(monkeypatch) -> str:
    """Address for the test servers, which every client connection then uses.

    WSL can send the connections to 127.0.0.1 through Windows, which refuses some of them
    or gives empty replies. Those between other loopback addresses stay in Linux.
    """
    if sys.platform != "linux":
        return "127.0.0.1"
    host = "127.0.0.2"
    connect = socket.create_connection

    def create_connection(address, *args, **kwargs):
        kwargs["source_address"] = (host, 0)
        return connect((host, address[1]), *args[:1], **kwargs)

    monkeypatch.setattr(socket, "create_connection", create_connection)
    # Called by HTTPServer: looking for the name of this address can take 30 s.
    monkeypatch.setattr(socket, "getfqdn", lambda name="": name)
    return host


@pytest.fixture()
def sample():
    return Sample()


def generate_samples_no_string(nb: int, zone_name: str, base_name: str) -> list[Sample]:
    """Generate a list of Sample objects with randomized scalar and field data."""
    sample_list = []
    for i in range(nb):
        sample = Sample()
        sample.init_base(3, 3, base_name)
        sample.init_zone(np.array([[17, 10, 0]]), zone=zone_name, base=base_name)
        sample.add_global("test_scalar", float(i))
        sample.add_global("test_scalar_2", float(i**2))
        sample.add_global("global_0", 0.5 + np.ones((2, 3)))
        sample.add_global("global_1", 1.5 + i + np.ones((2, 3, 2)))
        sample.add_field(
            name="test_field_same_size",
            field=float(i**4) * np.ones(17),
            zone=zone_name,
            base=base_name,
        )
        sample.add_field(
            name="test_field_2785",
            field=float(i**5) * np.ones(10),
            zone=zone_name,
            base=base_name,
            location="CellCenter",
        )
        sample_list.append(sample)
    return sample_list


def generate_samples(nb: int, zone_name: str, base_name: str) -> list[Sample]:
    sample_list = generate_samples_no_string(nb, zone_name, base_name)
    for i, sample in enumerate(sample_list):
        sample.add_global("global_2", "a_string")
        sample.add_global("global_3", f"another_string_{i}")
    return sample_list


@pytest.fixture()
def nb_samples() -> int:
    """Number of samples to generate for tests."""
    return 4


@pytest.fixture()
def base_name() -> str:
    """Base name for initializing samples' base hierarchy."""
    return "Base_Name"


@pytest.fixture()
def zone_name() -> str:
    """Zone name for initializing samples' zone hierarchy."""
    return "Zone_Name"


@pytest.fixture()
def samples(nb_samples: int, zone_name: str, base_name: str) -> list[Sample]:
    """A fixture providing a list of generated Sample objects."""
    return generate_samples(nb_samples, zone_name, base_name)


@pytest.fixture()
def samples_no_string(nb_samples: int, zone_name: str, base_name: str) -> list[Sample]:
    """A fixture providing a list of generated Sample objects."""
    return generate_samples_no_string(nb_samples, zone_name, base_name)


@pytest.fixture()
def other_samples(nb_samples: int, zone_name: str, base_name: str) -> list[Sample]:
    """An alternate fixture providing a different list of Sample objects."""
    return generate_samples(nb_samples, zone_name, base_name)


@pytest.fixture()
def infos():
    return Infos.model_validate(
        {
            "owner": "PLAID2",
            "license": "BSD-3",
            "data_production": {"type": "simulation", "simulator": "Z-set"},
            "num_samples": {},
            "storage_backend": "zarr",
        }
    )


@pytest.fixture()
def nodes():
    return np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, 1.5],
        ]
    )


@pytest.fixture()
def triangles():
    return np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [2, 4, 3],
        ]
    )


@pytest.fixture()
def nodal_tags():
    return np.array(
        [
            0,
            1,
        ]
    )


@pytest.fixture()
def vertex_field():
    return np.random.randn(5)


@pytest.fixture()
def cell_center_field():
    return np.random.randn(3)


@pytest.fixture()
def muscat_mesh(nodes, triangles, vertex_field, cell_center_field, nodal_tags):
    muscat_mesh = MCT.CreateMeshOfTriangles(nodes, triangles)
    muscat_mesh.GetNodalTag("tag").AddToTag(nodal_tags)
    muscat_mesh.nodeFields["test_node_field_1"] = vertex_field
    muscat_mesh.nodeFields["big_node_field"] = np.random.randn(5)
    muscat_mesh.elemFields["test_elem_field_1"] = cell_center_field
    return muscat_mesh


@pytest.fixture()
def tree(muscat_mesh):
    return MeshToCGNS(muscat_mesh)


@pytest.fixture()
def sample_with_tree(tree: CGNSTree) -> Sample:
    """Generate a Sample objects with a tree."""
    sample = Sample()
    sample.add_tree(tree)
    return sample


@pytest.fixture()
def samples_with_tree(nb_samples: int, sample_with_tree: Sample) -> list[Sample]:
    """Generate a list of Sample objects with a tree."""
    return [copy.deepcopy(sample_with_tree) for _ in range(nb_samples)]


@pytest.fixture()
def nb_scalars():
    return 5


@pytest.fixture()
def tabular(nb_samples, nb_scalars):
    return np.random.randn(nb_samples, nb_scalars)


@pytest.fixture()
def scalar_names(nb_scalars):
    return [f"test_scalar_{np.random.randint(1e8, 1e9)}" for _ in range(nb_scalars)]


@pytest.fixture
def empty_sample():
    return Sample()
