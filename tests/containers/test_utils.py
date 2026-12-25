# %% Imports

from pathlib import Path

import numpy as np
import pytest

from plaid.containers.utils import (
    get_feature_details_from_path,
    get_number_of_samples,
    get_sample_ids,
)
from plaid.infos import Infos

# %% Fixtures


@pytest.fixture()
def current_directory():
    return Path(__file__).absolute().parent


# %% Tests


class Test_Container_Utils:
    def test_get_sample_ids(self, current_directory):
        dataset_path = current_directory / "dataset_cgns" / "data" / "test"
        assert get_sample_ids(dataset_path) == list(np.arange(0, 10))

    def test_get_number_of_samples(self, current_directory):
        dataset_path = current_directory / "dataset_cgns" / "data" / "test"
        assert get_number_of_samples(dataset_path) == 10

    def test_get_sample_ids_with_str(self, current_directory):
        dataset_path = current_directory / "dataset_cgns" / "data" / "test"
        assert get_sample_ids(str(dataset_path)) == list(np.arange(0, 10))

    def test_get_number_of_samples_with_str(self, current_directory):
        dataset_path = current_directory / "dataset_cgns" / "data" / "test"
        assert get_number_of_samples(str(dataset_path)) == 10

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            (
                "CGNSLibraryVersion",
                {"type": "cgns", "sub_type": "library_version"},
            ),
            ("Global", {"type": "global", "sub_type": "root"}),
            (
                "Global/Time/IterationValues",
                {
                    "type": "global",
                    "sub_type": "time",
                    "name": "IterationValues",
                },
            ),
            ("Global/Time", {"type": "global", "sub_type": "time"}),
            (
                "Global/Mach",
                {"type": "global", "sub_type": "scalar", "name": "Mach"},
            ),
            (
                "Global_times/Q",
                {"type": "global", "sub_type": "scalar", "name": "Q"},
            ),
            ("Base_2_2", {"base": "Base_2_2", "type": "base"}),
            (
                "Base_2_2/Zone",
                {"base": "Base_2_2", "zone": "Zone", "type": "zone"},
            ),
            (
                "Base_2_2/Zone/GridCoordinates",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "coordinate",
                    "sub_type": "node",
                },
            ),
            (
                "Base_2_2/Zone/GridCoordinates/CoordinateX",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "coordinate",
                    "sub_type": "node",
                    "name": "CoordinateX",
                },
            ),
            (
                "Base_2_2/Zone/Elements_QUAD_4/ElementConnectivity",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "elements",
                    "element_type": "QUAD_4",
                    "sub_type": "connectivity",
                },
            ),
            (
                "Base_2_2/Zone/Elements_QUAD_4/ElementRange",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "elements",
                    "element_type": "QUAD_4",
                    "sub_type": "range",
                },
            ),
            (
                "Base_2_2/Zone/VertexFields/materialID",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "field",
                    "location": "Vertex",
                    "name": "materialID",
                },
            ),
            (
                "Base_2_2/Zone/PointData/rov",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "field",
                    "location": "Vertex",
                    "name": "rov",
                },
            ),
            (
                "Base_2_2/Zone/CellCenterFields/cell_pressure",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "field",
                    "location": "CellCenter",
                    "name": "cell_pressure",
                },
            ),
            (
                "Base_2_2/Zone/SurfaceData/wall_flux",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "field",
                    "location": "FaceCenter",
                    "name": "wall_flux",
                },
            ),
            (
                "Base_2_2/Zone/gauss_IntegrationPointFields/strain",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "field",
                    "location": "IntegrationPoint",
                    "name": "strain",
                },
            ),
            (
                "Base_2_2/Zone/ZoneBC/inlet",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "boundary_condition",
                    "name": "inlet",
                    "sub_type": "bc",
                },
            ),
            (
                "Base_2_2/Zone/ZoneBC/inlet/PointList",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "boundary_condition",
                    "name": "inlet",
                    "sub_type": "PointList",
                },
            ),
            (
                "Base_2_2/Zone/Elements_QUAD_4/UnexpectedLeaf",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "elements",
                    "element_type": "QUAD_4",
                },
            ),
            (
                "Base_2_2/Zone/Time/IterationValues",
                {
                    "base": "Base_2_2",
                    "zone": "Zone",
                    "type": "other",
                    "path": "Base_2_2/Zone/Time/IterationValues",
                },
            ),
        ],
    )
    def test_get_feature_details_from_path(self, url, expected):
        assert get_feature_details_from_path(url) == expected

    def test_get_feature_details_from_path_accepts_any_base_name(self):
        assert get_feature_details_from_path("Fluid/Zone/VertexFields/p") == {
            "base": "Fluid",
            "zone": "Zone",
            "type": "field",
            "location": "Vertex",
            "name": "p",
        }

    def test_validate_required_only(self):
        infos = {
            "owner": "Joh Doe",
            "license": "cc-by-sa-4.0",
            "num_samples": {"train": 1},
            "storage_backend": "zarr",
        }
        Infos.validate_required_only(infos)

        infos_missing_license = {
            "owner": "Joh Doe",
            "num_samples": {"train": 1},
            "storage_backend": "zarr",
        }
        with pytest.raises(ValueError):
            Infos.validate_required_only(infos_missing_license)
