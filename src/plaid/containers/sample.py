"""Implementation of the `Sample` container."""

# %% Imports
import logging
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Literal, Self

import CGNS.MAP as CGM
import CGNS.PAT.cgnskeywords as CGK
import CGNS.PAT.cgnslib as CGL
import CGNS.PAT.cgnsutils as CGU
import numpy as np
from CGNS.PAT.cgnsutils import __CHILDREN__, __NAME__, __VALUE__
from pydantic import BaseModel, model_validator
from pydantic import Field as PydanticField

from ..constants import CGNS_FIELD_LOCATIONS
from ..types import Array, CGNSNode
from ..types.cgns_types import CGNSTree
from ..types.common import FArray, IArray, ScalarOrArrayOrStr
from ..utils import cgns_helper as CGH
from .managers.default_manager import DefaultManager
from .utils import (
    _ELEMENT_SIZES,
    _check_names,
    _get_node,
    _get_zone_sizes,
    _read_grid_location,
    _read_index,
    _split_mixed_section,
    get_feature_details_from_path,
)

logger = logging.getLogger(__name__)

CGNS_WORKER = Path(__file__).parent.parent / "utils" / "cgns_worker.py"

# pyCGNS is not thread-safe: concurrent load/save calls crash the interpreter.
_CGNS_IO_LOCK = threading.Lock()
if hasattr(os, "register_at_fork"):  # not available on Windows
    # Fork only between two I/O calls, so that a child never inherits a held lock.
    os.register_at_fork(
        before=_CGNS_IO_LOCK.acquire,
        after_in_parent=_CGNS_IO_LOCK.release,
        after_in_child=_CGNS_IO_LOCK.release,
    )

# Other dtypes are silently dropped or corrupted by pyCGNS.
_CGNS_DTYPES = ("S1", "int32", "int64", "float32", "float64", "complex64", "complex128")

# Children of a solution node that say where its fields are defined.
_SOLUTION_METADATA_NAMES = (
    CGK.GridLocation_s,
    "gridlocation",  # written by Muscat
    CGK.PointList_s,
    CGK.PointRange_s,
)


def _copy_structure(node: CGNSNode, read_only: bool = False) -> CGNSNode:
    """Copy the node lists of a CGNS tree, sharing its arrays.

    Args:
        node (CGNSNode): The root node of the tree to copy.
        read_only (bool, optional): Whether the shared arrays are marked read-only
            in place. Defaults to False.

    Returns:
        CGNSNode: The copied tree.
    """
    if read_only and isinstance(node[__VALUE__], np.ndarray):
        node[__VALUE__].setflags(write=False)
    node = node.copy()
    node[__CHILDREN__] = [
        _copy_structure(child, read_only) for child in node[__CHILDREN__]
    ]
    return node


def _iter_node_names(node: CGNSNode) -> list[str]:
    """Get the names of a CGNS node and of all its descendants."""
    names = []
    if isinstance(node, list) and len(node) > 0:
        if isinstance(node[0], str):
            names.append(node[0])
        if len(node) > 2 and isinstance(node[2], list):
            for child in node[2]:
                names.extend(_iter_node_names(child))
    return names


def _get_solution_nodes(zone_node: CGNSNode, location: str) -> list[CGNSNode]:
    """Get the nodes of a zone that hold fields at a given location.

    Args:
        zone_node (CGNSNode): The Zone_t node to search.
        location (str): The grid location of the fields.

    Returns:
        list[CGNSNode]: The matching FlowSolution_t and UserDefinedData_t nodes.
    """
    nodes = []
    for path in CGU.getPathsByTypeSet(
        zone_node, [CGK.FlowSolution_ts, CGK.UserDefinedData_ts]
    ):
        node = _get_node(zone_node, path)
        # Muscat stores the location of integration point data in a descriptor.
        descriptor = CGU.hasChildName(node, "gridlocation")
        if descriptor is not None:
            node_location = CGU.getValueAsString(descriptor)
        elif node[3] == CGK.UserDefinedData_ts and not CGU.hasChildName(
            node, CGK.GridLocation_s
        ):
            continue  # arbitrary data, not fields
        else:
            node_location = _read_grid_location(node)
        if node_location == location:
            nodes.append(node)
    return nodes


def _is_partial(solution_node: CGNSNode) -> bool:
    """Check whether a solution node covers only a part of its zone."""
    return any(
        child[__NAME__] in (CGK.PointList_s, CGK.PointRange_s)
        for child in solution_node[__CHILDREN__]
    )


def _get_index_order(zone_node: CGNSNode) -> Literal["C", "F"]:
    """Get the numbering order of the nodes and cells of a structured zone.

    By convention, 1D coordinates vary fastest along the first index ("F"), whereas
    coordinates of shape ``(ni, nj[, nk])`` are flattened in C order by
    `Sample.get_nodes`. Without coordinates, the C order is used.
    """
    coordinate = CGU.getValueByPath(zone_node, "GridCoordinates/CoordinateX")
    return "F" if coordinate is not None and coordinate.ndim == 1 else "C"


def _to_saveable_tree(node: CGNSNode) -> CGNSNode:
    """Copy the structure of a CGNS tree, with its arrays in Fortran order.

    ``CGM.save`` reverses the dimensions of Fortran arrays only, whereas
    ``CGM.load`` always reverses them. Arrays already in Fortran order are shared
    with the input tree, which is not modified.

    Args:
        node (CGNSNode): The root node of the tree to copy.

    Raises:
        TypeError: If the dtype of a value cannot be stored in a CGNS file.
        ValueError: If a name is not a valid CGNS name, or if siblings share a name.

    Returns:
        CGNSNode: The tree to give to ``CGM.save``.
    """
    name, value, children, cgns_type = node
    _check_names(name)
    child_names = [child[__NAME__] for child in children]
    if len(set(child_names)) < len(child_names):
        duplicates = sorted({n for n in child_names if child_names.count(n) > 1})
        raise ValueError(
            f"CGNS node {name!r} has several children named {duplicates}, but a CGNS "
            "file keeps only one node per name. Rename or delete the others."
        )
    if value is not None:
        value = np.asfortranarray(value)
        # NumPy says that longlong equals int64, but pyCGNS drops it.
        value = value.view(value.dtype.str)
        if value.dtype.kind == "U" and value.size == 1:
            value = np.frombuffer(value.item().encode("utf-8"), dtype="S1")
        if value.dtype not in _CGNS_DTYPES:
            raise TypeError(
                f"CGNS node {name!r} has dtype {value.dtype}, which cannot be saved. "
                f"Supported dtypes: {', '.join(_CGNS_DTYPES)}."
            )
        if value.size == 0:
            logger.warning(
                f"CGNS node {name!r} has a zero-length array, which CGNS files cannot "
                "store: its value will be None once loaded."
            )
    return [name, value, [_to_saveable_tree(child) for child in children], cgns_type]


def _set_time_values(base_node: CGNSNode, time: float, read_only: bool = False) -> None:
    """Set ``Time/TimeValues`` of a CGNS base to ``[time]``.

    Missing ``Time`` or ``TimeValues`` nodes are created. A stale ``TimeValues``
    array is replaced, never written into, because it may be shared with another
    tree.

    Args:
        base_node (CGNSNode): The CGNSBase_t node to update.
        time (float): The time value to store.
        read_only (bool, optional): Whether created arrays are marked read-only.
            Defaults to False.
    """
    time_node: CGNSNode | None = CGU.getNodeByPath(base_node, "Time")
    if time_node is None:
        time_node = CGL.newBaseIterativeData(base_node, "Time", 1)
        for node in [time_node, *time_node[__CHILDREN__]]:  # incl. IterationValues
            node[__VALUE__].setflags(write=not read_only)
    values_node: CGNSNode | None = CGU.getNodeByPath(time_node, "TimeValues")
    if values_node is None:
        values_node = CGU.newNode("TimeValues", None, [], CGK.DataArray_ts, time_node)
    elif np.array_equal(values_node[__VALUE__], [time]):
        return
    values_node[__VALUE__] = np.array([time])
    values_node[__VALUE__].setflags(write=not read_only)


class Sample(BaseModel, arbitrary_types_allowed=True, extra="forbid"):
    """Represents a single sample. It contains data and information related to a single observation or measurement within a dataset.

    By default, the sample is empty. Use :meth:`Sample.load_from_dir` or
    :meth:`Sample.load` to load sample data from disk.

    Note:
        Mesh/field/global operations are directly implemented on ``Sample`` via
        inheritance from internal feature operations.
    """

    # Attributes
    data: dict[float, CGNSTree] = PydanticField(
        default_factory=dict,
        description="A dictionary mapping time steps to CGNS trees.",
    )

    defaults: DefaultManager | None = PydanticField(
        default=None,
        exclude=True,
        repr=False,
        description="Default selector manager (time/base/zone).",
    )

    @model_validator(mode="after")
    def initialize_defaults(self) -> "Sample":
        """Initialize the default manager if not already set."""
        if self.defaults is None:
            self.defaults = DefaultManager(self)
        return self

    @property
    def _manager(self) -> DefaultManager:
        """The default manager, always set once the sample is initialized."""
        assert self.defaults is not None
        return self.defaults

    def copy(self) -> Self:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Create a deep copy of the current `Sample` instance.

        Usage of `model_copy(deep=True)` from Pydantic to ensure all internal data is deeply copied.

        Returns:
            A new `Sample` instance with all internal data (scalars, fields, meshes, etc.)
            deeply copied to ensure full isolation from the original.

        Note:
            This operation may be memory-intensive for large samples.
        """
        return self.model_copy(deep=True)

    def get_feature_paths_by_type(self, type: str) -> list[str]:
        """Get the list of all CGNS paths of features of a given type (eg 'field', 'global', 'coordinate', etc...)."""
        tree = self.get_tree()
        if tree is None:
            return []
        flat_tree, _ = CGH.flatten_cgns_tree(tree)
        out = []
        for path in flat_tree:
            feature_details = get_feature_details_from_path(path)
            if feature_details["type"] == type:
                if type == "global":
                    if feature_details["sub_type"] == "scalar":
                        out.append(path)
                else:
                    out.append(path)
        return out

    def get_feature_by_path(
        self, path: str, time: float | np.floating | None = None
    ) -> np.number | np.ndarray | None:
        """Retrieve a feature value from the sample's CGNS mesh using a CGNS-style url.

        Args:
            path (str): CGNS node path relative to the mesh root (for example
                "BaseName/ZoneName/GridCoordinates/CoordinateX" or
                "BaseName/ZoneName/Solution/FieldName").
            time (Optional[float | np.floating], optional): Time selection for the mesh. If an integer,
                it is interpreted via the sample time-assignment logic
                (see ``resolve_time``). If None, the default time
                assignment is used. Defaults to None.

        Returns:
            Feature: The value stored at the given CGNS path. This may be a numpy array, a scalar, or None if the node has no value.

        Note:
            - This is a thin wrapper around CGNS.PAT.cgnsutils.getValueByPath and Sample.get_tree(time). Callers should handle a returned None when the path or value does not exist.
            - For field-like features, prefer using Sample.get_field which applies additional validation and selection logic.
        """
        # `resolve_time` refuses np.float32
        tree = self.get_tree(None if time is None else float(time))
        return None if tree is None else CGU.getValueByPath(tree, path)

    def del_feature_by_path(self, path: str, time: float | None = None) -> CGNSTree:
        """Delete a feature/node by CGNS-style path from the sample mesh tree.

        Args:
            path (str): CGNS node path relative to the mesh root (for example
                "BaseName/ZoneName/GridCoordinates/CoordinateX" or
                "BaseName/ZoneName/Solution/FieldName").
            time (Optional[int], optional): Time selection for the mesh. If an integer,
                it is interpreted via the sample time-assignment logic
                (see ``resolve_time``). If None, the default time
                assignment is used. Defaults to None.

        Returns:
            Feature: Updated tree after node deletion.

        Note:
            - This method resolves the requested time and deletes the node at
              ``path`` when present.
        """
        tree = self.get_tree(time)
        node = None if tree is None else CGU.getNodeByPath(tree, path)
        if tree is None or node is None:
            raise KeyError(f"There is no field with name {path} in the specified zone.")

        return CGU.nodeDelete(tree, node)

    # -------------------------------------------------------------------------#
    def save_to_dir(
        self, path: str | Path, overwrite: bool = False, memory_safe: bool = False
    ) -> None:
        """Save the Sample in directory `path`.

        Args:
            path (Union[str,Path]): relative or absolute directory path.
            overwrite (bool): target directory overwritten if True. The previous content is
                replaced only once the new one is written, so both are on disk for a while.
                If the replacement is interrupted and cannot be undone, the previous
                content is kept next to `path`, in a hidden directory ending with `-old`.
            memory_safe (bool): use pyCGNS save in a subprocess (requires an additional pickle of the sample) if True.

        Raises:
            ValueError: If the directory is not empty and ``overwrite`` is False, if a
                name is not a valid CGNS name, if two nodes with the same parent, such
                as two zones, have the same name, or if a base has several time values.
            TypeError: If an array has a dtype that CGNS files cannot store.
            subprocess.CalledProcessError: If the subprocess fails with ``memory_safe``.

        Note:
            If the save fails, everything it wrote is removed, including `path` if it did
            not exist.

            CGNS files cannot store zero-length arrays: the node is kept, but its value
            is None once loaded. A warning is logged for each of them.

            The ``Time/TimeValues`` of every base are written with the time step of the
            tree, whatever their single value in the sample, which is not modified.
        """
        path = Path(path)

        if path.is_dir():
            if overwrite:
                path = path.resolve()  # replace the target of a link, not the link
                with tempfile.TemporaryDirectory(
                    prefix=f".{path.name}_", dir=path.parent
                ) as tmpdir:
                    new_path = Path(tmpdir) / "new"
                    self.save_to_dir(new_path, memory_safe=memory_safe)
                    # Outside of ``tmpdir``, so that its cleanup can never remove it.
                    old_path = Path(f"{tmpdir}-old")
                    try:
                        path.rename(old_path)
                        new_path.rename(path)
                    except BaseException:
                        if old_path.exists() and not path.exists():
                            logger.error(
                                f"Cannot write {path}, restoring it from {old_path}."
                            )
                            old_path.rename(path)
                        raise
                logger.warning(f"Existing {path} directory has been reset.")
                try:
                    shutil.rmtree(old_path)
                except OSError as error:
                    logger.warning(
                        f"Cannot remove the previous sample {old_path}: {error}"
                    )
                return
            if any(path.iterdir()):
                raise ValueError(
                    f"directory {path} already exists and is not empty. Set `overwrite` to True if needed."
                )

        mesh_dir = path / "meshes"
        created = mesh_dir if path.exists() else path
        path.mkdir(exist_ok=True)

        if self.data:
            mesh_dir.mkdir()
            try:
                self._save_meshes(mesh_dir, memory_safe)
            except BaseException:
                # The times already written would be read as a complete sample.
                shutil.rmtree(created, ignore_errors=True)
                raise

    def _save_meshes(self, mesh_dir: Path, memory_safe: bool) -> None:
        """Write one CGNS file per time in `mesh_dir`, see `save_to_dir`."""
        for i, time in enumerate(self.data.keys()):
            outfname = mesh_dir / f"mesh_{i:09d}.cgns"
            tree = _to_saveable_tree(self.data[time])
            # `load` reads the time in the file.
            for node in tree[__CHILDREN__]:
                if node[3] != CGK.CGNSBase_ts:
                    continue
                values: CGNSNode | None = CGU.getNodeByPath(node, "Time/TimeValues")
                n_times = 0 if values is None else np.size(values[__VALUE__])
                if n_times > 1:
                    raise ValueError(
                        f"base {node[__NAME__]!r} has {n_times} time values, but a "
                        "sample has one tree per time: the others would be lost"
                    )
                _set_time_values(node, time)
            if memory_safe:
                tmpfile = mesh_dir / f"mesh_{i:09d}.pkl"
                cmd = [sys.executable, str(CGNS_WORKER), tmpfile, str(outfname)]
                try:
                    with open(tmpfile, "wb") as f:
                        pickle.dump(tree, f)
                    subprocess.run(cmd, check=True)
                finally:
                    tmpfile.unlink(missing_ok=True)
                logger.debug(f"save -> {outfname}")

            else:
                with _CGNS_IO_LOCK:
                    status = CGM.save(str(outfname), tree)
                logger.debug(f"save -> {status=}")

    @classmethod
    def load_from_dir(cls, path: str | Path) -> Self:
        """Load the Sample from directory `path`.

        This is a class method, you don't need to instantiate a `Sample` first.

        Args:
            path (Union[str,Path]): Relative or absolute directory path.

        Returns:
            Sample

        Example:
            .. code-block:: python

                from plaid import Sample
                sample = Sample.load_from_dir(dir_path)
                print(sample)
                >>> Sample(2 scalars, 1 timestamp, 5 fields)

        Note:
            It calls :meth:`Sample.load` method during execution.
        """
        path = Path(path)
        instance = cls()
        instance.load(path)
        return instance

    def load(self, path: str | Path) -> None:
        """Load the Sample from directory `path`.

        Args:
            path (Union[str,Path]): Relative or absolute directory path.

        Raises:
            FileNotFoundError: Triggered if the provided directory does not exist.
            FileExistsError: Triggered if the provided path is a file instead of a directory.
            OSError: Triggered if a file of the sample cannot be opened.
            ValueError: Triggered if a file has names outside ASCII, or no time value.

        Example:
            .. code-block:: python

                from plaid import Sample
                sample = Sample()
                sample.load(path)
                print(sample)
                >>> Sample(3 scalars, 1 timestamp, 3 fields)

        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f'Directory "{path}" does not exist. Abort')

        if not path.is_dir():
            raise FileExistsError(f'"{path}" is not a directory. Abort')

        meshes_dir = path / "meshes"
        if meshes_dir.is_dir():
            meshes_names = list(meshes_dir.glob("mesh_*.cgns"))
            nb_meshes = len(meshes_names)
            for i in range(nb_meshes):
                mesh_path = meshes_dir / f"mesh_{i:09d}.cgns"
                mesh_path.open("rb").close()  # clearer errors than those of pyCGNS
                try:
                    with _CGNS_IO_LOCK:
                        tree, _, _ = CGM.load(str(mesh_path))
                except SystemError as error:
                    if not isinstance(error.__cause__, UnicodeDecodeError):
                        raise
                    raise ValueError(
                        f"{mesh_path} has a node whose name contains characters outside ASCII, which pyCGNS cannot read. Rename it in the file with an HDF5 or CGNS tool."
                    ) from error
                time = CGH.get_time_values(tree)

                if time in self.data:
                    logger.warning(
                        f"{mesh_path} has the same time ({time}) as a mesh already "
                        "loaded, and replaces it"
                    )
                self.data[time] = tree

    # # -------------------------------------------------------------------------#
    def __str__(self) -> str:
        """Return a string representation of the sample.

        Returns:
            str: A string representation of the overview of sample content.
        """
        # TODO rewrite using self.get_all_features_identifiers()
        str_repr = "Sample("

        # globals
        nb_globals = len(self.get_global_names())
        str_repr += f"{nb_globals} global{'' if nb_globals == 1 else 's'}, "

        # fields
        times = self.get_all_time_values()
        nb_timestamps = len(times)
        str_repr += f"{nb_timestamps} timestamp{'' if nb_timestamps == 1 else 's'}, "

        field_names = set()
        for time in times:
            ## Need to include all possible location within the count
            base_names = self.get_base_names(time=time)
            for bn in base_names:
                zone_names = self.get_zone_names(base=bn, time=time)
                for zn in zone_names:
                    for location in CGNS_FIELD_LOCATIONS:
                        field_names = field_names.union(
                            self.get_field_names(
                                location=location, zone=zn, base=bn, time=time
                            )
                        )
        nb_fields = len(field_names)
        str_repr += f"{nb_fields} field{'' if nb_fields == 1 else 's'}, "

        if str_repr[-2:] == ", ":
            str_repr = str_repr[:-2]
        return str_repr + ")"

    __repr__ = __str__

    def summarize(self) -> str:
        """Provide detailed summary of the Sample content, showing feature names and mesh information.

        This provides more detailed information than the __repr__ method,
        including the name of each feature. When there are multiple time steps,
        each global entry is labeled with its timestamp.

        Returns:
            str: A detailed string representation of the sample content.

        Example:
            .. code-block:: bash

                Sample Summary:
                ==================================================
                Scalars (8):
                - Pr: 0.9729006564945664
                - Q: 0.2671142611487964
                - Tr: 0.9983394202616822
                - angle_in: 45.5066666666667
                - angle_out: 61.89519547386746
                - eth_is: 0.21238326882538008
                - mach_out: 0.81003
                - power: 0.0019118127462776008

                Meshes (1 timestamps):
                Time: 0.0
                    Base: Base_2_2
                        Nodes (36421)
                        Tags (6): Intrado (122), Extrado (122), Inflow (121), Outflow (121), Periodic_1 (120), Periodic_2 (238)
                        Fields (7): ro, sdf, rou, nut, mach, roe, rov
                        Elements (36000)
                        QUAD_4 (36000)
                    Base: Base_1_2
                        Nodes (244)
                        Fields (1): M_iso
                        Elements (242)
                        BAR_2 (242)
        """
        summary = "Sample Summary:\n"
        summary += "=" * 50 + "\n"
        times = self.get_all_time_values()

        # Scalars with names
        scalar_lines = []
        for time in times:
            time_label = f" (time={time})" if len(times) > 1 else ""
            for name in self.get_global_names(time=time):
                value = self.get_global(name, time=time)
                scalar_lines.append(f"  - {name}{time_label}: {value}\n")
        if scalar_lines:
            summary += f"Scalars ({len(scalar_lines)}):\n"
            summary += "".join(scalar_lines) + "\n"

        # Mesh information
        summary += f"Meshes ({len(times)} timestamps):\n"
        if times:
            for time in times:
                summary += f"    Time: {time}\n"
                base_names = self.get_base_names(time=time)
                for base_name in base_names:
                    summary += f"        Base: {base_name}\n"
                    zone_names = self.get_zone_names(base=base_name, time=time)
                    for zone_name in zone_names:
                        summary += f"            Zone: {zone_name}\n"
                        # Nodes, nodal tags and fields at verticies
                        nodes = self.get_nodes(
                            zone=zone_name, base=base_name, time=time
                        )
                        if nodes is not None:
                            nb_nodes = nodes.shape[0]
                            nodal_tags = self.get_nodal_tags(
                                zone=zone_name, base=base_name, time=time
                            )
                            summary += f"                Nodes ({nb_nodes})\n"
                            if len(nodal_tags) > 0:
                                summary += f"                Tags ({len(nodal_tags)}): {', '.join([f'{k} ({len(v)})' for k, v in nodal_tags.items()])}\n"

                        for location in CGNS_FIELD_LOCATIONS:
                            field_names = self.get_field_names(
                                location=location,
                                zone=zone_name,
                                base=base_name,
                                time=time,
                            )
                            if field_names:
                                summary += f"                Location: {location}\n                    Fields ({len(field_names)}): {', '.join(field_names)}\n"

                        # Elements and fields at elements
                        try:
                            elements = self.get_elements(
                                zone=zone_name, base=base_name, time=time
                            )
                        except ValueError as error:  # e.g. NGON_n
                            summary += f"                Elements: {error}\n"
                            continue
                        summary += f"                Elements ({sum([v.shape[0] for v in elements.values()])})\n"
                        if len(elements) > 0:
                            summary += f"                    {', '.join([f'{k} ({v.shape[0]})' for k, v in elements.items()])}\n"

        return summary

    def check_completeness(self) -> str:
        """Check the completeness of features in this sample.

        Returns:
            str: A report on feature completeness.

        Example:
            .. code-block:: bash

                Sample Completeness Check:
                ==============================
                Has scalars: True
                Has meshes: True
                Total unique fields: 8
                Field names: M_iso, mach, nut, ro, roe, rou, rov, sdf
        """
        report = "Sample Completeness Check:\n"
        report += "=" * 30 + "\n"

        # Check if sample has basic features
        has_scalars = len(self.get_global_names()) > 0
        has_meshes = len(self.get_all_time_values()) > 0

        report += f"Has scalars: {has_scalars}\n"
        report += f"Has meshes: {has_meshes}\n"

        if has_meshes:
            times = self.get_all_time_values()
            total_fields = set()
            for time in times:
                base_names = self.get_base_names(time=time)
                for base_name in base_names:
                    zone_names = self.get_zone_names(base=base_name, time=time)
                    for zone_name in zone_names:
                        for location in CGNS_FIELD_LOCATIONS:
                            field_names = self.get_field_names(
                                location=location,
                                zone=zone_name,
                                base=base_name,
                                time=time,
                            )
                            total_fields.update(field_names)

            report += f"Total unique fields: {len(total_fields)}\n"
            if total_fields:
                report += f"Field names: {', '.join(sorted(total_fields))}\n"

        return report

    # -------------------------------------------------------------------------#
    # Default time/base/zone management interface
    # -------------------------------------------------------------------------#

    def set_default_time(self, time: float) -> None:
        """Set the default active time. Calls the DefaultManager to set the default time.

        Args:
            time (float): The time to set as the default active time.
        """
        self._manager.set_default_time(time)

    def set_default_base(self, base: str, time: float | None = None) -> None:
        """Set the default active base. Calls the DefaultManager to set the default base.

        Args:
            base (str): The base name to set as the default active base.
            time (float, optional): The time at which to set the default base. Defaults to None.
        """
        self._manager.set_default_base(base, time=time)

    def get_default_base(self) -> str | None:
        """Get the default active base. Calls the DefaultManager to get the default base.

        Returns:
            Optional[str]: The default active base name, or ``None`` if no default
            base has been set.
        """
        return self._manager.get_default_base()

    def set_default_zone_base(
        self, zone: str, base: str, time: float | None = None
    ) -> None:
        """Set the default active zone within a base. Calls the DefaultManager to set the default zone and base.

        Args:
            zone (str): The zone name to set as the default active zone.
            base (str): The base name in which the zone is located.
            time (float, optional): The time at which to set the default zone and base. Defaults to None.
        """
        self._manager.set_default_zone_base(zone, base, time=time)

    def resolve_time(self, time: float | None = None) -> float:
        """Get the resolved time assignment. Calls the DefaultManager to resolve the time.

        Args:
            time (float, optional): The time to resolve. Defaults to None.

        Returns:
            float: The resolved time.
        """
        return self._manager.resolve_time(time)

    def resolve_base(
        self, base: str | None = None, time: float | None = None
    ) -> str | None:
        """Get the resolved base assignment. Calls the DefaultManager to resolve the base.

        Args:
            base (str, optional): The base name to resolve. Defaults to None.
            time (float, optional): The time at which to resolve the base. Defaults to None.

        Returns:
            Optional[str]: The resolved base name.
        """
        return self._manager.resolve_base(base=base, time=time)

    def resolve_zone(
        self,
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> str | None:
        """Get the resolved zone assignment. Calls the DefaultManager to resolve the zone.

        Args:
            zone (str, optional): The zone name to resolve. Defaults to None.
            base (str, optional): The base name in which the zone is located. Defaults to None.
            time (float, optional): The time at which to resolve the zone. Defaults to None.

        Returns:
            Optional[str]: The resolved zone name.
        """
        return self._manager.resolve_zone(zone=zone, base=base, time=time)

    # -------------------------------------------------------------------------#

    def get_all_time_values(self) -> list[float]:
        """Retrieve all time steps corresponding to the meshes, if available.

        Returns:
            list[float]: A list of all available time steps.
        """
        return list(self.data.keys())

    def init_tree(self, time: float | None = None) -> CGNSTree:
        """Initialize a CGNS tree structure at a specified time step or create a new one if it doesn't exist.

        Args:
            time (float, optional): The time step for which to initialize the CGNS tree structure. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            CGNSTree (list): The initialized or existing CGNS tree structure for the specified time step.
        """
        time = self.resolve_time(time)

        if not self.data:
            self.data = {time: CGL.newCGNSTree()}
        elif time not in self.data:
            self.data[time] = CGL.newCGNSTree()

        return self.data[time]

    def get_tree(
        self, time: float | None = None, only_mesh: bool = False
    ) -> CGNSTree | None:
        """Retrieve the CGNS tree structure for a specified time step, if available.

        Args:
            time (float, optional): The time step for which to retrieve the CGNS tree structure. If a specific time is not provided, the method will display the tree structure for the default time step.
            only_mesh (bool): If True, features of type global and fields are removed from the sample

        Returns:
            CGNSTree: The CGNS tree structure for the specified time step if available; otherwise, returns None.
        """
        if not self.data:
            return None

        time = self.resolve_time(time)
        tree = self.data[time]
        if only_mesh:
            flat_tree, cgns_types = CGH.flatten_cgns_tree(tree)
            updated_flat_tree = {
                path: value
                for path, value in flat_tree.items()
                if get_feature_details_from_path(path)["type"]
                not in ["global", "field"]
            }
            tree = CGH.unflatten_cgns_tree(updated_flat_tree, cgns_types)
        return tree

    def set_trees(self, meshes: dict[float, CGNSTree]) -> None:
        """Set all meshes with their corresponding time step.

        The ``Time/TimeValues`` metadata of every base is set to the time step of its
        tree. The structure of the trees is copied and their arrays are shared.

        Args:
            meshes (dict[float,CGNSTree]): Collection of time step with its corresponding CGNSTree.

        Raises:
            KeyError: If there is already a CGNS tree set.
            ValueError: If a name is not a valid CGNS name.
        """
        if not self.data:
            data = {}
            for time, tree in meshes.items():
                _check_names(_iter_node_names(tree))
                data[time] = _copy_structure(tree)
                for _, base_node in CGU.getNodesFromTypeSet(data[time], ["CGNSBase_t"]):
                    _set_time_values(base_node, time)
            self.data = data
        else:
            raise KeyError(
                "meshes is already set, you cannot overwrite it, delete it first or extend it with `Sample.add_tree`"
            )

    def add_tree(
        self,
        tree: CGNSTree,
        time: float | None = None,
        in_place: bool = False,
    ) -> CGNSTree:
        """Merge a CGNS tree into the tree stored at a given time.

        If there is no tree at ``time``, the added tree is stored as a whole. Otherwise, Base
        nodes from ``tree`` are appended only when their name does not already exist in
        the destination tree. Bases with duplicate names are ignored and a warning is
        emitted.

        The ``Time/TimeValues`` metadata of every inserted base is set to ``[time]``,
        so a tree reused from another time step is stored with the new timestamp. A
        stale ``TimeValues`` array is replaced, not modified, and the source tree
        keeps its own timestamp when ``in_place`` is ``False``.

        NumPy arrays are reused in both modes, never copied. When ``in_place`` is
        ``False``, the arrays of the inserted bases (including those in the caller's
        tree) and new time metadata are marked read-only; arrays of ignored bases
        keep their flags. To change shared data, store a new array instead of
        writing into the current one. When ``True``, existing array flags are left
        unchanged and new time metadata is writable.

        The read-only flag is set on the arrays themselves, not on views created
        earlier. A NumPy view that was already writable before the call can still
        modify the shared data, and the change is then visible at every time step
        that shares it. Copy the arrays first (for example with
        ``copy.deepcopy(tree)``) when the time steps must stay independent.

        Example:
            .. code-block:: python

                coords = CGU.getValueByPath(tree, path_to_coordinate_x)
                view = coords[:]  # writable view, created before add_tree
                sample.add_tree(tree, time=0.0)
                sample.add_tree(tree, time=1.0)
                coords[0] = 42.0  # ValueError: assignment destination is read-only
                view[0] = 42.0  # changes the coordinates at both time steps

        Args:
            tree (CGNSTree): CGNS tree to add.
            time (float, optional): Time step at which the tree is added. If omitted,
                the default time resolution is used.
            in_place (bool, optional): Controls ownership of the input tree. When
                ``False`` (default), only the tree structure is recursively copied.
                When ``True``, the provided structure may be used directly.

        Raises:
            ValueError: If ``tree`` is an empty list or contains an invalid CGNS name.

        Returns:
            CGNSTree: The resulting tree for the resolved ``time``.
        """
        if tree == []:
            raise ValueError("CGNS Tree should not be an empty list")

        all_names = _iter_node_names(tree)
        if all_names and all_names[0] == "CGNSTree":
            all_names = all_names[1:]
        _check_names(all_names)

        time = self.resolve_time(time)

        if self.data and time in self.data:
            # TODO: gérer le cas où il y a des bases de mêmes noms... + merge
            # récursif des nœuds
            local_bases = self.get_base_names(time=time)
            inserted_bases = []
            for _, node in CGU.getNodesFromTypeSet(tree, ["CGNSBase_t"]):
                if node[__NAME__] in local_bases:
                    logger.warning(
                        f"base <{node[__NAME__]}> already exists in self._tree --> ignored"
                    )
                else:
                    if not in_place:
                        node = _copy_structure(node, read_only=True)
                    inserted_bases.append(node)
            self.data[time][__CHILDREN__].extend(inserted_bases)
        else:
            if not in_place:
                tree = _copy_structure(tree, read_only=True)
            if not self.data:
                self.data = {}
            self.data[time] = tree
            inserted_bases = [
                node for _, node in CGU.getNodesFromTypeSet(tree, ["CGNSBase_t"])
            ]

        for base_node in inserted_bases:
            _set_time_values(base_node, time, read_only=not in_place)

        return self.data[time]

    def del_tree(self, time: float) -> CGNSTree:
        """Delete the CGNS tree for a specific time.

        If this time is the default time, the default time is unset.

        Args:
            time (float): The time step for which to delete the CGNS tree structure.

        Raises:
            KeyError: There is no CGNS tree in this Sample / There is no CGNS tree for the provided time.

        Returns:
            CGNSTree: The deleted CGNS tree.
        """
        if not self.data:
            raise KeyError("There is no CGNS tree in this sample.")

        if time not in self.data:
            raise KeyError(f"There is no CGNS tree for time {time}.")

        if time == self._manager._default_active_time:
            self._manager._default_active_time = None
        return self.data.pop(time)

    # -------------------------------------------------------------------------#
    def get_topological_dim(
        self, base: str | None = None, time: float | None = None
    ) -> int:
        """Get the topological dimension of a base node at a specific time.

        Args:
            base (str, optional): The name of the base node for which to retrieve the topological dimension. Defaults to None.
            time (float, optional): The time at which to retrieve the topological dimension. Defaults to None.

        Raises:
            ValueError: If there is no base node with the specified `base` at the given `time` in this sample.

        Returns:
            int: The topological dimension of the specified base node at the given time.
        """
        # get_base will look for default time and base
        base_node = self.get_base(base, time)

        if base_node is None:  # pragma: no cover
            raise ValueError(
                f"There is no base called {base} at the time {time} in this sample."
            )

        return int(base_node[1][0])

    def get_physical_dim(
        self, base: str | None = None, time: float | None = None
    ) -> int:
        """Get the physical dimension of a base node at a specific time.

        Unlike the topological dimension, when no ``base`` is given and several bases
        exist, this does not require a default base as long as all bases share the same
        physical dimension: the common value is returned. If the physical dimensions
        differ across bases, the ambiguity is real and a ``ValueError`` is raised asking
        the caller to specify a base.

        Args:
            base (str, optional): The name of the base node for which to retrieve the physical dimension. Defaults to None.
            time (float, optional): The time at which to retrieve the physical dimension. Defaults to None.

        Raises:
            ValueError: If there is no base node with the specified `base` at the given `time` in this sample, or if no base is specified and bases have differing physical dimensions.

        Returns:
            int: The physical dimension of the specified base node at the given time.
        """
        # When no base is specified, the physical dimension is usually still
        # well-defined even if several bases exist: it is a per-base CGNS attribute,
        # but bases typically share it. Branch explicitly on the resolution cases:
        #   - an explicit or default base, or a single base, is unambiguous;
        #   - several bases without a default are only ambiguous if their physical
        #     dimensions actually differ, in which case we raise.
        if base is None:
            base_names = self.get_base_names(time=time)
            if "Global" in base_names:
                base_names.remove("Global")
            if len(base_names) > 1 and self.get_default_base() is None:
                phys_dims = {
                    int(self.get_base(b, time)[1][1])  # type: ignore[index]
                    for b in base_names
                }
                if len(phys_dims) == 1:
                    return phys_dims.pop()
                raise ValueError(
                    "Cannot resolve the physical dimension: bases have differing "
                    f"physical dimensions {sorted(phys_dims)} among {base_names}. "
                    "Specify a base explicitly."
                )
            # 0 or 1 base, or a default base is set: resolution is unambiguous.
            base = self.resolve_base(base, time)

        base_node = self.get_base(base, time)
        if base_node is None:  # pragma: no cover
            raise ValueError(
                f"There is no base called {base} at the time {time} in this sample."
            )

        return int(base_node[1][1])

    def init_base(
        self,
        topological_dim: int,
        physical_dim: int,
        base: str | None = None,
        time: float | None = None,
    ) -> CGNSNode:
        """Create a Base node named `base` if it doesn't already exists.

        Args:
            topological_dim (int): Cell dimension, see [CGNS standard](https://pycgns.github.io/PAT/lib.html#CGNS.PAT.cgnslib.newCGNSBase).
            physical_dim (int): Ambient space dimension, see [CGNS standard](https://pycgns.github.io/PAT/lib.html#CGNS.PAT.cgnslib.newCGNSBase).
            base (str): If not specified, uses `mesh_base_name` specified in Sample initialization. Defaults to None.
            time (float, optional): The time at which to initialize the base. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            CGNSNode: The created Base node, or the existing one, whose dimensions are kept.
        """
        _check_names([base])

        time = self.resolve_time(time)

        if base is None:
            base = "Base_" + str(topological_dim) + "_" + str(physical_dim)

        self.init_tree(time)
        if not (self.has_base(base, time)):
            CGL.newCGNSBase(self.data[time], base, topological_dim, physical_dim)

        for name in self.get_base_names(time=time):
            _set_time_values(_get_node(self.data[time], f"/CGNSTree/{name}"), time)

        return _get_node(self.data[time], f"/CGNSTree/{base}")

    def del_base(self, base: str, time: float) -> CGNSTree:
        """Delete a CGNS base node for a specific time.

        Args:
            base (str): The name of the base node to be deleted.
            time (float): The time step for which to delete the CGNS base node.

        Raises:
            KeyError: There is no CGNS tree in this sample / There is no CGNS tree for the provided time.
            KeyError: If there is no base node with the given base name or time.

        Returns:
            CGNSTree: The tree at the provided time (without the deleted node)
        """
        if not self.data:
            raise KeyError("There is no CGNS tree in this sample.")

        if time not in self.data:
            raise KeyError(f"There is no CGNS tree for time {time}.")

        base_node = self.get_base(base, time)
        mesh_tree = self.data[time]

        if base_node is None:
            raise KeyError(f"There is no base node with name {base} for time {time}.")

        return CGU.nodeDelete(mesh_tree, base_node)

    def get_base_names(
        self,
        full_path: bool = False,
        unique: bool = False,
        time: float | None = None,
    ) -> list[str]:
        """Return Base names.

        Args:
            full_path (bool, optional): If True, returns full paths instead of only Base names. Defaults to False.
            unique (bool, optional): If True, returns unique names instead of potentially duplicated names. Defaults to False.
            time (float, optional): The time at which to check for the Base. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            list[str]:
        """
        time = self.resolve_time(time)

        if self.data and time in self.data and self.data[time] is not None:
            return CGH.get_base_names(
                self.data[time], full_path=full_path, unique=unique
            )
        return []

    def has_base(self, base: str, time: float | None = None) -> bool:
        """Check if a CGNS tree contains a Base with a given name at a specified time.

        Args:
            base (str): The name of the Base to check for in the CGNS tree.
            time (float, optional): The time at which to check for the Base. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            bool: `True` if the CGNS tree has a Base called `base`, else return `False`.
        """
        # get_base_names will look for the default time
        return base in self.get_base_names(time=time)

    def has_globals(self, time: float | None = None) -> bool:
        """Check if a CGNS tree contains globals a given name at a specified time.

        Args:
            time (float, optional): The time at which to check for the Base. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            bool: `True` if the CGNS tree has a Base called `Globals`, else return `False`.
        """
        return "Global" in self.get_base_names(time=time)

    def get_base(
        self, base: str | None = None, time: float | None = None
    ) -> CGNSNode | None:
        """Return Base node named `base`.

        If `base` is not specified, checks that there is **at most** one base, else raises an error.

        Args:
            base (str, optional): The name of the Base node to retrieve. Defaults to None. Defaults to None.
            time (float, optional): Time at which you want to retrieve the Base node. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            CGNSNode or None: The Base node with the specified name or None if it is not found.
        """
        time = self.resolve_time(time)
        if time not in self.data or self.data[time] is None:
            logger.warning(f"No mesh exists in the sample at {time=}")
            return None

        if base != "Global":
            base = self.resolve_base(base, time)
        return CGU.getNodeByPath(self.data[time], f"/CGNSTree/{base}")

    # -------------------------------------------------------------------------#
    def init_zone(
        self,
        zone_shape: Array,
        zone_type: str = CGK.Unstructured_s,
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> CGNSNode:
        """Initialize a new zone within a CGNS base.

        Args:
            zone_shape (Array): An array specifying the shape or dimensions of the zone.
            zone_type (str, optional): The type of the zone. Defaults to CGK.Unstructured_s.
            zone (str, optional): The name of the zone to initialize. If not provided, uses the first free name among "Zone", "Zone_2", "Zone_3", etc. Defaults to None.
            base (str, optional): The name of the base to which the zone will be added. If not provided, the zone will be added to the currently active base. Defaults to None.
            time (float, optional): The time at which to initialize the zone. If a specific time is not provided, the method will display the tree structure for the default time step.

        Raises:
            KeyError: If the specified base does not exist. You can create a base using `Sample.init_base(base)`.

        Returns:
            CGLNode: The newly initialized zone node within the CGNS tree.
        """
        _check_names([zone])

        # get_base will look for default base and time
        base_node = self.get_base(base, time)
        if base_node is None:
            raise KeyError(
                f"there is no base <{base}>, you should first create one with `Sample.init_base({base=})`"
            )

        if zone is None:
            zone = "Zone"
            suffix = 2
            while CGU.hasChildName(base_node, zone):
                zone = f"Zone_{suffix}"
                suffix += 1
        return CGL.newZone(base_node, zone, zone_shape, zone_type)

    def del_zone(self, zone: str, base: str, time: float) -> CGNSTree:
        """Delete a zone within a CGNS base.

        Args:
            zone (str): The name of the zone to be deleted.
            base (str, optional): The name of the base from which the zone will be deleted. If not provided, the zone will be deleted from the currently active base. Defaults to None.
            time (float, optional): The time step for which to delete the zone. Defaults to None.

        Raises:
            KeyError: There is no CGNS tree in this sample / There is no CGNS tree for the provided time.
            KeyError: If there is no base node with the given base name or time.

        Returns:
            CGNSTree: The tree at the provided time (without the deleted node)
        """
        if self.data is None:  # pragma: no cover
            raise KeyError("There is no CGNS tree in this sample.")

        if time not in self.data:
            raise KeyError(f"There is no CGNS tree for time {time}.")

        zone_node = self.get_zone(zone=zone, base=base, time=time)
        mesh_tree = self.data[time]

        if zone_node is None:
            raise KeyError(
                f"There is no zone node with name {zone} or base node with name {base}."
            )

        return CGU.nodeDelete(mesh_tree, zone_node)

    def get_zone_names(
        self,
        base: str | None = None,
        full_path: bool = False,
        unique: bool = False,
        time: float | None = None,
    ) -> list[str]:
        """Return list of Zone names in Base named `base` with specific time.

        Args:
            base (str, optional): Name of Base where to search Zones. If not specified, checks if there is at most one Base. Defaults to None.
            full_path (bool, optional): If True, returns full paths instead of only Zone names. Defaults to False.
            unique (bool, optional): If True, returns unique names instead of potentially duplicated names. Defaults to False.
            time (float, optional): The time at which to check for the Zone. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            list[str]: List of Zone names in Base named `base`, empty if there is none or if the Base doesn't exist.
        """
        zone_paths = []

        # get_base will look for default base and time
        base_node = self.get_base(base, time)
        if base_node is not None:
            z_paths = CGU.getPathsByTypeSet(base_node, ["Zone_t"])
            for pth in z_paths:
                s_pth = pth.split("/")
                assert len(s_pth) == 2
                assert s_pth[0] == base or base is None
                if full_path:
                    zone_paths.append(pth)
                else:
                    zone_paths.append(s_pth[1])

        if unique:
            return list(set(zone_paths))
        return zone_paths

    def has_zone(
        self,
        zone: str,
        base: str | None = None,
        time: float | None = None,
    ) -> bool:
        """Check if the CGNS tree contains a Zone with the specified name within a specific Base and time.

        Args:
            zone (str): The name of the Zone to check for.
            base (str, optional): The name of the Base where the Zone should be located. If not provided, the function checks all bases. Defaults to None.
            time (float, optional): The time at which to check for the Zone. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            bool: `True` if the CGNS tree has a Zone called `zone` in a Base called `base`, else return `False`.
        """
        # get_zone_names will look for default base and time
        return zone in self.get_zone_names(base, time=time)

    def get_zone(
        self,
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> CGNSNode | None:
        """Retrieve a CGNS Zone node by its name within a specific Base and time.

        Args:
            zone (str, optional): The name of the Zone node to retrieve. If not specified, checks that there is **at most** one zone in the base, else raises an error. Defaults to None.
            base (str, optional): The Base in which to seek to zone retrieve. If not specified, checks that there is **at most** one base, else raises an error. Defaults to None.
            time (float, optional): Time at which you want to retrieve the Zone node.

        Returns:
            CGNSNode: Returns a CGNS Zone node if found; otherwise, returns None.
        """
        # get_base will look for default base and time
        base_node = self.get_base(base, time)
        if base_node is None:
            return None

        # _zone_attribution will look for default base
        zone = self.resolve_zone(zone, base, time)
        if zone is None:
            return None

        return CGU.getNodeByPath(base_node, zone)

    def get_zone_type(
        self,
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> str:
        """Get the type of a specific zone at a specified time.

        Args:
            zone (str, optional): The name of the zone whose type you want to retrieve. Default is None.
            base (str, optional): The name of the base in which the zone is located. Default is None.
            time (float, optional): The timestamp for which you want to retrieve the zone type. Default is 0.0.

        Raises:
            KeyError: Raised when the specified zone or base does not exist. You should first create the base/zone using `Sample.init_zone(zone, base)`.

        Returns:
            str: The type of the specified zone as a string.
        """
        # get_zone will look for default base, zone and time
        zone_node = self.get_zone(zone=zone, base=base, time=time)

        if zone_node is None:
            raise KeyError(
                f"There is no base/zone <{base}/{zone}>, you should first create one with `Sample.init_zone({zone=},{base=})`."
            )
        return _get_node(zone_node, "ZoneType")[__VALUE__].tobytes().decode()

    # -------------------------------------------------------------------------#
    def get_nodal_tags(
        self,
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Get the nodal tags for a specified base and zone at a given time.

        Args:
            zone (str, optional): The name of the zone for which element connectivity data is requested. Defaults to None, indicating the default zone.
            base (str, optional): The name of the base for which element connectivity data is requested. Defaults to None, indicating the default base.
            time (float, optional): The time at which element connectivity data is requested. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            dict[str, np.ndarray]: A dictionary where keys are nodal tags names and values are NumPy arrays containing the corresponding tag indices.
            The NumPy arrays have shape (num_nodal_tags) and index the rows of `get_nodes`.
        """
        # get_zone will look for default base, zone and time
        zone_node = self.get_zone(zone=zone, base=base, time=time)

        if zone_node is None:
            return {}

        nodal_tags = {}

        dim = _get_zone_sizes(zone_node)[:, 0].tolist()  # vertex sizes
        order = _get_index_order(zone_node)

        BCPaths = CGU.getPathsByTypeList(zone_node, ["Zone_t", "ZoneBC_t", "BC_t"])

        for BCPath in BCPaths:
            BCNode = _get_node(zone_node, BCPath)
            BCName = BCNode[0]
            indices = _read_index(BCNode, dim, order)
            if len(indices) == 0:  # pragma: no cover
                continue

            if _read_grid_location(BCNode) == "Vertex":
                nodal_tags[BCName] = indices - 1

        ZSRPaths = CGU.getPathsByTypeList(zone_node, ["Zone_t", "ZoneSubRegion_t"])
        for path in ZSRPaths:
            ZSRNode = _get_node(zone_node, path)
            indices = _read_index(ZSRNode, dim, order)
            if len(indices) == 0:
                continue
            if _read_grid_location(ZSRNode) == "Vertex":
                nodal_tags[ZSRNode[0]] = indices - 1

        return {key: np.sort(value) for key, value in nodal_tags.items()}

    def get_element_tags(
        self,
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Get the element tags for a specified base and zone at a given time.

        Args:
            zone (str, optional): The name of the zone for which element tags are
                requested. Defaults to None.
            base (str, optional): The name of the base for which element tags are
                requested. Defaults to None.
            time (float, optional): The time at which element tags are requested.
                Defaults to None.

        Returns:
            dict[str, np.ndarray]: A dictionary where keys are element tag names and
                values are NumPy arrays containing the corresponding element
                indices (0-based). The cells of a structured zone are numbered in the
                same order as its nodes.
        """
        zone_node = self.get_zone(zone=zone, base=base, time=time)

        if zone_node is None:
            return {}

        element_tags = {}
        dim = _get_zone_sizes(zone_node)[:, 1].tolist()  # cell sizes
        order = _get_index_order(zone_node)
        locations = ["CellCenter"]
        if len(dim) == 1:
            # In a structured zone, these indices number faces and edges, not elements.
            locations += ["FaceCenter", "EdgeCenter"]

        BCPaths = CGU.getPathsByTypeList(zone_node, ["Zone_t", "ZoneBC_t", "BC_t"])
        ZSRPaths = CGU.getPathsByTypeList(zone_node, ["Zone_t", "ZoneSubRegion_t"])
        for path in BCPaths + ZSRPaths:
            tag_node = _get_node(zone_node, path)
            if _read_grid_location(tag_node) not in locations:
                continue
            indices = _read_index(tag_node, dim, order)
            if len(indices) > 0:
                element_tags[tag_node[__NAME__]] = indices - 1

        # we treat FamilyName_t and AdditionalFamilyName_t as tag over the topological dimension elements
        fnpath = CGU.getPathsByTypeList(zone_node, ["Zone_t", "FamilyName_t"])
        afnpath = CGU.getPathsByTypeList(
            zone_node, ["Zone_t", "AdditionalFamilyName_t"]
        )
        topo_dim = self.get_topological_dim(base, time)

        if topo_dim == 3:
            bulk_elems = CGK.ElementType3D
        elif topo_dim == 2:  # pragma: no cover
            bulk_elems = CGK.ElementType2D
        elif topo_dim == 1:  # pragma: no cover
            bulk_elems = CGK.ElementType1D
        else:  # pragma: no cover
            bulk_elems = CGK.ElementType1D

        if len(fnpath + afnpath):
            bulk_ids = []
            elem_paths = CGU.getAllNodesByTypeSet(zone_node, ["Elements_t"])
            for elem in elem_paths:
                elem_node = _get_node(zone_node, elem)
                section_type = elem_node[__VALUE__][0]
                if section_type != CGK.MIXED and section_type not in bulk_elems:
                    continue
                erange = _get_node(elem_node, "ElementRange")[__VALUE__].ravel()
                if section_type != CGK.MIXED:
                    bulk_ids += list(range(erange[0] - 1, erange[1]))
                    continue
                for elem_type, (ids, _) in _split_mixed_section(elem_node).items():
                    if elem_type in bulk_elems:
                        bulk_ids += (ids + erange[0] - 1).tolist()
            if len(bulk_ids):
                for fpath in fnpath + afnpath:
                    fn = CGU.getNodeByPath(zone_node, fpath)
                    if fn:
                        familyName = CGU.getValueAsString(fn)
                        element_tags[familyName] = bulk_ids

        return {key: np.sort(value) for key, value in element_tags.items()}

    # -------------------------------------------------------------------------#
    def get_global(
        self,
        name: str,
        time: float | None = None,
    ) -> ScalarOrArrayOrStr | None:
        """Retrieve a global array by name at a specified time.

        Args:
            name (str): The name of the global array to retrieve.
            time (float, optional): The time step for which to retrieve the global array. If not provided, uses the default time.

        Returns:
            Optional[Array]: The global array if found, otherwise None. Returns a scalar if the array has size 1., return a vector if the array has size > 1, or return a string if the array is of type string.
        """
        time = self.resolve_time(time)

        if not self.has_globals(time):
            return None

        global_ = CGU.getValueByPath(self.data[time], "Global/" + name)
        if global_ is None:
            return None

        if isinstance(
            global_, np.generic
        ):  # return NumPy scalars before trying to index them
            return global_

        if getattr(global_, "size", None) == 1:
            return global_[0]

        return global_

    def add_global(
        self,
        name: str,
        global_array: ScalarOrArrayOrStr,
        time: float | None = None,
    ) -> None:
        """Add or update a global array at a specified time.

        Args:
            name (str): The name of the global array to add or update.
            global_array (Array): The array to store.
            time (float, optional): The time step for which to add the global array. If not provided, uses the default time.

        Note:
            If the "Global" base does not exist, it will be created.
            If an array with the same name exists, its value will be updated.
            A string is stored as an array of its UTF-8 bytes, with dtype ``S1``:
            `get_global(name).tobytes().decode()` gives it back.
            CGNS has no boolean type: a boolean scalar is stored as an integer. A
            boolean array is kept as is, but `save_to_dir` refuses it.

        Raises:
            ValueError: If ``name`` is not a valid CGNS name, or is "Time", which is the
                node that holds the time of the "Global" base.
        """
        _check_names(name)
        if name == "Time":
            raise ValueError(
                "a global cannot be named 'Time': this node holds the time of the "
                "'Global' base. Use another name, or the `time` argument to set the "
                "time step."
            )
        base_names = self.get_base_names(time=time)
        if "Global" in base_names:
            base_node = self.get_base("Global", time=time)
            assert base_node is not None  # its name has just been listed
        else:
            base_node = self.init_base(1, 1, "Global", time)

        if isinstance(global_array, str):
            global_array = np.frombuffer(global_array.encode("utf-8"), dtype="S1")
        elif np.ndim(global_array) == 0 and np.asarray(global_array).dtype == bool:
            global_array = int(global_array)
        elif isinstance(global_array, np.ndarray) and global_array.ndim == 0:
            global_array = global_array.reshape(1)  # as when read from a file

        global_node = CGU.hasChildName(base_node, name)
        if global_node is None:
            CGL.newDataArray(base_node, name, value=global_array)
        else:
            # Not CGU.setValue, which stores None for the dtypes it does not know.
            global_node[__VALUE__] = np.asfortranarray(global_array)

    def del_global(
        self,
        name: str,
        time: float | None = None,
    ) -> ScalarOrArrayOrStr:
        """Delete a global array by name at a specified time.

        Args:
            name (str): The name of the global array to delete.
            time (float, optional): The time step for which to delete the global array. If not provided, uses the default time.

        Raises:
            KeyError: If the global array does not exist at the specified time.

        Returns:
            ScalarOrArrayOrStr: The value of the deleted global array, as returned by `get_global`.
        """
        val = self.get_global(name, time)
        if val is None:
            raise KeyError(
                f"There is no global with name {name} at the specified time."
            )

        base_node = self.get_base("Global", time=time)
        assert base_node is not None  # it holds the global read above
        CGU.removeChildByName(base_node, name)

        return val

    def get_global_names(self, time: float | None = None) -> list[str]:
        """Return a list of all global array names at the specified time(s).

        Args:
            time (float, optional): The time step for which to retrieve global names. If not provided, returns names for all available times.

        Returns:
            list[str]: List of unique global array names (excluding the arrays of the "Time" node).
        """
        if time is None:
            all_times = self.get_all_time_values()
        else:
            all_times = [time]
        global_names = []
        for time in all_times:
            base_names = self.get_base_names(time=time)
            if "Global" in base_names:
                base_node = self.get_base("Global", time=time)
                if base_node is not None:
                    global_paths = CGU.getAllNodesByTypeSet(base_node, ["DataArray_t"])
                    global_names.extend(
                        _get_node(base_node, path)[0]
                        for path in global_paths
                        if not path.startswith("Global/Time/")
                    )
        return list(dict.fromkeys(global_names))

    # -------------------------------------------------------------------------#
    def get_nodes(
        self,
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
        name: str | None = None,
    ) -> np.ndarray | None:
        """Get grid node coordinates from a specified base, zone, and time.

        Args:
            zone (str, optional): The name of the zone to search for. Defaults to None.
            base (str, optional): The name of the base to search for. Defaults to None.
            time (float, optional):  The time value to consider when searching for the zone. If a specific time is not provided, the method will display the tree structure for the default time step.
            name (str, optional): The coordinate array name to retrieve. Supported values are ``CoordinateX``, ``CoordinateY``, and ``CoordinateZ``. If not provided, all coordinates are returned.

        Raises:
            TypeError: Raised if multiple <GridCoordinates> nodes are found. Only one is expected.

        Returns:
            Optional[np.ndarray]: A NumPy array containing the grid node coordinates.
            If no matching zone or grid coordinates are found, None is returned.
        """
        # get_zone will look for default base, zone and time
        search_node = self.get_zone(zone=zone, base=base, time=time)

        if search_node is None:
            return None

        grid_paths = CGU.getAllNodesByTypeSet(search_node, ["GridCoordinates_t"])
        if len(grid_paths) == 1:
            grid_node = _get_node(search_node, grid_paths[0])

            if name == "CoordinateX":
                return CGU.getValueByPath(grid_node, "GridCoordinates/CoordinateX")
            if name == "CoordinateY":
                return CGU.getValueByPath(grid_node, "GridCoordinates/CoordinateY")
            if name == "CoordinateZ":
                return CGU.getValueByPath(grid_node, "GridCoordinates/CoordinateZ")
            if name is not None:
                raise ValueError(f"Unknown coordinate name: {name}")

            coordinates = [
                CGU.getValueByPath(grid_node, f"GridCoordinates/{coordinate}")
                for coordinate in ("CoordinateX", "CoordinateY", "CoordinateZ")
            ]
            arrays = [c.reshape((-1, 1)) for c in coordinates if c is not None]
            return np.concatenate(arrays, axis=1) if arrays else None
        if len(grid_paths) > 1:  # pragma: no cover
            raise TypeError(
                f"Found {len(grid_paths)} <GridCoordinates> nodes, should find only one"
            )
        return None

    def set_nodes(
        self,
        nodes: IArray | FArray,
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> None:
        """Set the coordinates of nodes for a specified base and zone at a given time.

        Args:
            nodes (Array): A numpy array containing the new node coordinates.
            zone (str, optional): The name of the zone where the nodes should be updated. Defaults to None.
            base (str, optional): The name of the base where the nodes should be updated. Defaults to None.
            time (float, optional): The time at which the node coordinates should be updated. If a specific time is not provided, the method will display the tree structure for the default time step.

        Raises:
            KeyError: Raised if the specified base or zone do not exist. You should first
                create the base and zone using the `Sample.init_zone(zone,base)` method.
        """
        # get_zone will look for default base, zone and time
        zone_node = self.get_zone(zone=zone, base=base, time=time)

        if zone_node is None:
            raise KeyError(
                f"there is no base/zone <{base}/{zone}>, you should first create one with `Sample.init_zone({zone=},{base=})`"
            )

        # Check if GridCoordinates_t node exists
        gc_nodes = [
            child for child in zone_node[2] if child[0] in CGK.GridCoordinates_ts
        ]
        grid_coords_node = gc_nodes[0] if gc_nodes else None

        coord_type = [CGK.CoordinateX_s, CGK.CoordinateY_s, CGK.CoordinateZ_s]
        for i_dim in range(nodes.shape[-1]):
            name = coord_type[i_dim]

            # Remove existing coordinate if present
            if grid_coords_node is not None:
                grid_coords_node[2] = [
                    child for child in grid_coords_node[2] if child[0] != name
                ]

            # Create new coordinate
            CGL.newCoordinates(zone_node, name, np.asfortranarray(nodes[..., i_dim]))

    # -------------------------------------------------------------------------#
    def get_elements(
        self,
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Retrieve element connectivity data for a specified zone, base, and time.

        Args:
            zone (str, optional): The name of the zone for which element
                connectivity data is requested. Defaults to None, indicating the
                default zone.
            base (str, optional): The name of the base for which element
                connectivity data is requested. Defaults to None, indicating the
                default base.
            time (float, optional): The time at which element connectivity data is requested. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            dict[str, np.ndarray]: A dictionary where keys are element type names and values are NumPy arrays representing the element connectivity data.
            The NumPy arrays have shape (num_elements, num_nodes_per_element), and element indices are 0-based.
            Sections of the same type are concatenated, in the order of their ``ElementRange``.
            The elements of a ``MIXED`` section are distributed by type.

        Raises:
            ValueError: Raised if a section has no fixed number of nodes per element
                (``NGON_n``, ``NFACE_n``), or if a ``MIXED`` section is invalid.
        """
        # get_zone will look for default base, zone and time
        zone_node = self.get_zone(zone=zone, base=base, time=time)

        if zone_node is None:
            return {}

        def _first_element(elem_node: CGNSNode) -> int:
            erange = CGU.getValueByPath(elem_node, "ElementRange")
            return 0 if erange is None else int(erange.ravel()[0])

        elem_paths = CGU.getAllNodesByTypeSet(zone_node, ["Elements_t"])
        elem_nodes = [_get_node(zone_node, elem) for elem in elem_paths]

        sections = {}
        for elem_node in sorted(elem_nodes, key=_first_element):
            type_id = elem_node[__VALUE__][0]
            if type_id == CGK.MIXED:
                for mixed_id, (_, nodes) in _split_mixed_section(elem_node).items():
                    elem_type = CGK.ElementType_l[mixed_id]
                    sections.setdefault(elem_type, []).append(nodes - 1)
                continue
            elem_type = CGK.ElementType_l[type_id]
            elem_size = _ELEMENT_SIZES[type_id]
            if elem_size == 0:
                raise ValueError(
                    f"section {elem_node[__NAME__]!r} has element type {elem_type}, "
                    "which has no fixed number of nodes per element: read its "
                    "connectivity with `Sample.get_feature_by_path`."
                )
            connectivity = CGU.getValueByPath(elem_node, "ElementConnectivity")
            if connectivity is None:  # zero-length array loaded from a CGNS file
                connectivity = np.empty(0, dtype=int)
            # -1 is to get back indexes starting at 0
            sections.setdefault(elem_type, []).append(
                connectivity.reshape((-1, elem_size)) - 1
            )

        return {
            elem_type: np.concatenate(arrays) for elem_type, arrays in sections.items()
        }

    # -------------------------------------------------------------------------#
    def _get_field_names_one_time_base_zone_location(
        self, location: str, zone: str, base: str, time: float
    ) -> list[str]:
        """Return the field names stored at one (time, base, zone, location)."""
        # get_zone will look for default zone, base, time
        search_node = self.get_zone(zone=zone, base=base, time=time)
        if search_node is None:  # pragma: no cover
            return []

        names = []
        for f_node in _get_solution_nodes(search_node, location):
            for path in CGU.getPathByTypeFilter(f_node, CGK.DataArray_t):
                field_name = path.split("/")[-1]
                if field_name not in [
                    "GridLocation",
                    "ItgRules",
                    "gridlocation",
                    "ItgPointStartOffset",
                    "Ids",
                    "Path",
                ]:
                    names.append(field_name)

        return names

    def get_field_names(
        self,
        location: str | None = None,
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> list[str]:
        """Get a set of field names associated with a specified zone, base, location, and/or time.

        For each argument that is not specified, the method will search for fields in all available values for this argument.

        Args:
            location (str, optional): The desired grid location where to search for. Defaults to None.
                Possible values : :py:const:`plaid.constants.CGNS_FIELD_LOCATIONS`
            zone (str, optional): The name of the zone to search for.
                Defaults to None.
            base (str, optional): The name of the base to search for.
                Defaults to None.
            time (float, optional): The specific time at which to search for. Defaults to None.

        Returns:
            set[str]: A set containing the names of the fields that match the specified criteria.
        """
        field_names = []
        times = [time] if time is not None else self.get_all_time_values()
        for _time in times:
            bases = [base] if base is not None else self.get_base_names(time=_time)
            for _base in bases:
                zones = (
                    [zone]
                    if zone is not None
                    else self.get_zone_names(base=_base, time=_time)
                )
                for _zone in zones:
                    locations = (
                        [location] if location is not None else CGNS_FIELD_LOCATIONS
                    )
                    for _location in locations:
                        field_names += (
                            self._get_field_names_one_time_base_zone_location(
                                location=_location,
                                zone=_zone,
                                base=_base,
                                time=_time,
                            )
                        )

        return sorted(set(field_names))

    def get_field(
        self,
        name: str,
        location: str = "Vertex",
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> np.ndarray | None:
        """Retrieve a field with a specified name from a given zone, base, location, and time.

        Args:
            name (str): The name of the field to retrieve.
            location (str, optional): The location at which to retrieve the field. Defaults to 'Vertex'.
                Possible values : :py:const:`plaid.constants.CGNS_FIELD_LOCATIONS`
            zone (str, optional): The name of the zone to search for. Defaults to None.
            base (str, optional): The name of the base to search for. Defaults to None.
            time (float, optional): The time value to consider when searching for the field. If a specific time is not provided, the method will display the tree structure for the default time step.

        Returns:
            np.ndarray | None: The values of the field, or None if the sample has no such
                field: the samples of a dataset may have different fields.

        Raises:
            ValueError: If several solution nodes hold this field at this location.
        """
        # get_zone will look for default time
        search_node = self.get_zone(zone=zone, base=base, time=time)
        if search_node is None:
            return None

        full_field = []
        for solution_node in _get_solution_nodes(search_node, location):
            field_node: CGNSNode | None = CGU.hasChildName(solution_node, name)
            if field_node is None:
                continue
            field = field_node[__VALUE__]
            if field is not None and field.size > 0:
                full_field.append(field)

        if not full_field:
            return None
        if len(full_field) == 1:
            return full_field[0]
        raise ValueError(
            f"Multiple fields found with name {name} at location {location}."
        )  # pragma: no cover

    def add_field(
        self,
        name: str,
        field: np.ndarray,
        location: str = "Vertex",
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
        warning_overwrite: bool = True,
    ) -> None:
        """Add a field to a specified zone in the grid.

        A field with the same name at the same location is replaced. Otherwise, the field
        is added to the first solution node that covers the whole zone at this location,
        created if needed.

        Args:
            name (str): The name of the field to be added.
            field (Field): The field data to be added, in the order of the rows of
                `get_nodes` for a field at the vertices. Integer arrays with dtype
                ``np.int32`` or ``np.int64`` are automatically converted to
                ``np.float64`` (with a warning) for CGNS compatibility.
            location (str, optional): The grid location where the field will be stored. Defaults to 'Vertex'.
                Possible values : :py:const:`plaid.constants.CGNS_FIELD_LOCATIONS`
            zone (str, optional): The name of the zone where the field will be added. Defaults to None.
            base (str, optional): The name of the base where the zone is located. Defaults to None.
            time (float, optional): The time associated with the field. Defaults to 0.
            warning_overwrite (bool, optional): Show warning if a preexisting field is being overwritten. Defaults to True.

        Raises:
            TypeError: Raised if the field is not a numpy array.
            KeyError: Raised if the specified zone does not exist in the given base.
            ValueError: Raised if the field is not a 1D array of the right size, if its
                name is the one of a node that describes the solution, such as
                "GridLocation", or if its target is ambiguous or restricted to a part of
                the zone.
        """
        if not isinstance(field, np.ndarray):
            raise TypeError(f"field must be a numpy array, got {type(field).__name__}")
        if field.ndim != 1:
            raise ValueError(
                f"field has {field.ndim} dimensions, but must be a 1D array."
            )
        _check_names([name])
        if name in _SOLUTION_METADATA_NAMES:
            raise ValueError(
                f"a field cannot be named {name!r}: this node says where the fields of a "
                "solution are defined. Use another name."
            )
        # get_zone will look for default zone, base and time
        zone_node = self.get_zone(zone=zone, base=base, time=time)

        if zone_node is None:
            raise KeyError(
                f"there is no Zone with name {zone} in base {base}. Did you check topological and physical dimensions ?"
            )

        # Check field size consistency with its geometrical support
        # (one row per index of a structured zone)
        n_nodes, n_elems = np.prod(_get_zone_sizes(zone_node)[:, :2], axis=0)
        if location == "Vertex" and field.shape[0] != n_nodes:
            raise ValueError(
                f"field has {field.shape[0]} nodes but zone has {n_nodes} nodes (based on the zone node metadata)"
            )
        if location == "CellCenter" and field.shape[0] != n_elems:
            raise ValueError(
                f"field has {field.shape[0]} nodes but zone has {n_elems} elements (based on the zone node metadata)"
            )

        if field.dtype in (np.int32, np.int64):
            logger.warning(
                f"(add_field) provided field is of type {field.dtype} and has been converted to np.float64 for CGNS compatibility."
            )
            field = field.astype(np.float64)

        solution_nodes = _get_solution_nodes(zone_node, location)
        holders = [node for node in solution_nodes if CGU.hasChildName(node, name)]
        if len(holders) > 1 or any(map(_is_partial, holders)):
            raise ValueError(
                f"field {name} at location {location} is stored in several solution nodes "
                f"or on a part of the zone: {[node[__NAME__] for node in holders]}. "
                "Delete it first with `Sample.del_field`."
            )

        if holders:
            if warning_overwrite:
                logger.warning(
                    f"field node with name {name} already exists -> data will be replaced"
                )
            field_node = CGU.hasChildName(holders[0], name)
            assert field_node is not None  # as for every holder
            field_node[__VALUE__] = np.asfortranarray(field)
            return

        targets = [
            node
            for node in solution_nodes
            if node[3] == CGK.FlowSolution_ts and not _is_partial(node)
        ]
        if targets:
            solution_node = targets[0]
        else:
            solution_name = f"{location}Fields"
            if CGU.hasChildName(zone_node, solution_name):
                raise ValueError(
                    f"node {solution_name} already exists, but cannot store a field "
                    f"defined on the whole zone at location {location}."
                )
            solution_node = CGL.newFlowSolution(
                zone_node, solution_name, gridlocation=location
            )
        CGL.newDataArray(solution_node, name, np.asfortranarray(field))

    def del_field(
        self,
        name: str,
        location: str = "Vertex",
        zone: str | None = None,
        base: str | None = None,
        time: float | None = None,
    ) -> CGNSTree:
        """Delete a field with specified name in the mesh.

        Args:
            name (str): The name of the field to be deleted.
            location (str, optional): The grid location where the field is stored. Defaults to 'Vertex'.
                Possible values : :py:const:`plaid.constants.CGNS_FIELD_LOCATIONS`
            zone (str, optional): The name of the zone from which the field will be deleted. Defaults to None.
            base (str, optional): The name of the base where the zone is located. Defaults to None.
            time (float, optional): The time associated with the field. Defaults to None.

        Raises:
            KeyError: Raised if the specified zone or field does not exist in the given base.

        Returns:
            CGNSTree: The tree at the provided time (without the deleted node)
        """
        # get_zone will look for default zone, base, and time
        zone_node = self.get_zone(zone=zone, base=base, time=time)
        time = self.resolve_time(time)
        mesh_tree = self.data[time]

        if zone_node is None:
            raise KeyError(f"There is no Zone with name {zone} in base {base}.")

        updated_tree = None
        for solution_node in _get_solution_nodes(zone_node, location):
            field_node = CGU.hasChildName(solution_node, name)
            if field_node is not None:
                updated_tree = CGU.nodeDelete(mesh_tree, field_node)

        # If the function reaches here, the field was not found
        if updated_tree is None:
            raise KeyError(f"There is no field with name {name} in the specified zone.")

        return updated_tree

    def show_tree(self, time: float | None = None) -> None:
        """Display the structure of the CGNS tree for a specified time.

        Args:
            time (float, optional): The time step for which you want to display the CGNS tree structure. Defaults to None. If a specific time is not provided, the method will display the tree structure for the default time step.
        """
        time = self.resolve_time(time)

        if self.data is not None:
            CGH.show_cgns_tree(self.data.get(time))

    def update_feature_by_path(
        self, path: str, value: np.ndarray, time: float | None = None
    ) -> None:
        """Update a feature value in the CGNS tree by its path.

        Args:
            path (str): The path to the feature node in the CGNS tree.
            value (np.ndarray): The new value to be set at the specified path. It must have
                the shape of the current value, or be 0D or 1D with the same size.
            time (float, optional): The time associated with the feature. Defaults to None, which will use the default time.

        Raises:
            KeyError: Raised if the specified path does not exist in the CGNS tree.
            ValueError: Raised if the shape of ``value`` does not match.
        """
        tree = self.data.get(self.resolve_time(time))
        node: CGNSNode | None = None if tree is None else CGU.getNodeByPath(tree, path)

        if node is None:
            raise KeyError(
                f"There is no node at path '{path}' in the CGNS tree for time {time}."
            )

        value = np.asarray(value)
        shape = np.shape(node[__VALUE__])
        if value.shape != shape or node[__VALUE__] is None:
            if (
                node[__VALUE__] is None
                or value.ndim > 1
                or value.size != np.prod(shape)
            ):
                raise ValueError(
                    f"value of node {path} has shape : {shape} but incomming data has shape {value.shape}"
                )
            value = value.reshape(shape)

        node[__VALUE__] = np.asfortranarray(value)
