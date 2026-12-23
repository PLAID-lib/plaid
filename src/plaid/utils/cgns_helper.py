"""Utility functions for working with CGNS trees and nodes."""

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import CGNS.PAT.cgnsutils as CGU
import numpy as np

from plaid.containers.utils import get_feature_details_from_path
from plaid.types import CGNSTree


def get_base_names(
    tree: CGNSTree, full_path: bool = False, unique: bool = False
) -> list[str]:
    """Get a list of base names from a CGNSTree.

    Args:
        tree (CGNSTree): The CGNSTree containing the CGNSBase_t nodes.
        full_path (bool, optional): If True, return full base paths including '/' separators. Defaults to False.
        unique (bool, optional): If True, return unique base names. Defaults to False.

    Returns:
        list[str]: A list of base names.
    """
    base_paths = []
    if tree is not None:
        b_paths = CGU.getPathsByTypeSet(tree, ["CGNSBase_t"])
        for pth in b_paths:
            s_pth = pth.split("/")
            assert len(s_pth) == 2
            assert s_pth[0] == ""
            if full_path:
                base_paths.append(pth)
            else:
                base_paths.append(s_pth[1])

    if unique:
        return list(set(base_paths))
    else:
        return base_paths


def get_element_names(tree: CGNSTree, full_path: bool = False) -> list[str]:
    """Get a list of element names from a CGNSTree.

    Args:
        tree (CGNSTree): The CGNSTree containing the Elements_t nodes.
        full_path (bool, optional): If True, return full element paths including '/' separators. Defaults to False.

    Returns:
        list[str]: A list of element names.
    """
    element_paths = []
    if tree is not None:
        e_paths = CGU.getPathsByTypeSet(tree, ["Elements_t"])
        for pth in e_paths:
            if full_path:
                element_paths.append(pth)
            else:
                # Paths can have variable depth (e.g. /Base/Zone/Elements_HEXA_20).
                element_paths.append(pth.rsplit("/", maxsplit=1)[-1])

    return element_paths


def get_time_values(tree: CGNSTree) -> float:
    """Get consistent time values from CGNSBase_t nodes in a CGNSTree.

    Args:
        tree (CGNSTree): The CGNSTree containing CGNSBase_t nodes.

    Returns:
        np.ndarray: An array of consistent time values.

    Raises:
        ValueError: If the tree has no base, if a base has no time value, or if the
            time values across bases are not consistent.
    """
    # TODO full_path=True ??
    base_paths = get_base_names(tree, unique=True) if tree else []
    if not base_paths:
        raise ValueError("the CGNS tree has no base (CGNSBase_t), hence no time value")
    time_values = []
    for bp in base_paths:
        base_node = CGU.getNodeByPath(tree, bp)
        timedata = CGU.getValueByPath(base_node, "Time/TimeValues")
        if timedata is None or len(timedata) == 0:
            raise ValueError(
                f"base {[bp]} of the CGNS tree has no time value: its node Time/TimeValues is missing or empty"
            )
        if len(timedata) > 1:  # pragma: no cover
            raise RuntimeError("more than one time in this CGNSTree")
        time_values.append(timedata[0])
    if time_values.count(time_values[0]) != len(time_values):
        raise ValueError(
            f"times values are not consistent in tree bases: {time_values}"
        )
    return float(time_values[0])


def show_cgns_tree(pyTree: Any, pre: str = "") -> Any:
    """Pretty print for CGNS Tree.

    Args:
        pyTree (CGNSTree): CGNS tree to print
        pre (str, optional): indentation of print. Defaults to ''.
    """
    if not (isinstance(pyTree, list)):
        if pyTree is None:  # pragma: no cover
            return True
        else:
            raise TypeError(f"{type(pyTree)=}, but should be a list or None")

    np.set_printoptions(threshold=5, edgeitems=1)

    def printValue(node):
        if node[1].dtype == "|S1":
            return CGU.getValueAsString(node)
        else:
            return f"{node[1]}".replace("\n", "")

    for child in pyTree[2]:
        try:
            print(
                pre,
                child[0],
                ":",
                child[1].shape,
                printValue(child),
                child[1].dtype,
                child[3],
            )
        except AttributeError:
            print(pre, child[0], ":", child[1], child[3])

        if child[2]:
            show_cgns_tree(child, " " * len(pre) + "|_ ")
    np.set_printoptions(edgeitems=3, threshold=1000)


def fix_cgns_tree_types(tree: CGNSTree) -> CGNSTree:
    """Recursively fix the data types of a CGNS tree node and its children.

    This function ensures that data arrays match the expected CGNS types:
      - "IndexArray_t": converted to integer arrays and stacked
      - "Zone_t": stacked as numpy arrays
      - "Elements_t", "CGNSBase_t", "BaseIterativeData_t": converted to integer arrays

    Args:
        tree (CGNSTree): A CGNS tree of the form
            [name: str, data: Any, children: List[CGNSTree], cgns_type: str].

    Returns:
        CGNSTree: A new CGNS tree node with corrected data types and recursively
        fixed children.

    Example:
        >>> node = ["Zone1", [[1, 2], [3, 4]], [], "Zone_t"]
        >>> fixed_node = fix_cgns_tree_types(node)
        >>> fixed_node[1].shape
        (2, 2)
    """
    name, data, children, cgns_type = tree

    # Fix data types according to CGNS type
    if data is not None:
        if cgns_type == "IndexArray_t":
            data = CGU.setIntegerAsArray(*data)
            data = np.stack(data)
        elif cgns_type == "Zone_t":
            data = np.stack(data)
        elif cgns_type in ["Elements_t", "CGNSBase_t", "BaseIterativeData_t"]:
            data = CGU.setIntegerAsArray(*data)

    # Recursively fix children
    new_children = []
    if children:
        for child in children:
            new_children.append(fix_cgns_tree_types(child))

    return [name, data, new_children, cgns_type]


def compare_cgns_trees(
    tree1: CGNSTree,
    tree2: CGNSTree,
    path: str = "CGNSTree",
) -> bool:
    """Recursively compare two CGNS trees for exact equality, ignoring the order of children.

    This function checks:
      - Node names
      - Node data (numpy arrays or scalars) with exact dtype and values
      - Number and names of children nodes
      - CGNS type (stored as the extra field)

    It prints informative messages whenever a mismatch is found, including the
    path in the tree where the mismatch occurs.

    Args:
        tree1 (CGNSTree): The first CGNS tree node to compare.
        tree2 (CGNSTree): The second CGNS tree node to compare.
        path (str, optional): The current path in the tree for error messages.
            Defaults to "CGNSTree".

    Returns:
        bool: True if the trees are identical (including node names, data, types,
              and children), False otherwise.

    Example:
        >>> identical = compare_cgns_trees(tree1, tree2)
        >>> if identical:
        >>>     print("The trees are identical")
        >>> else:
        >>>     print("The trees differ")
    """
    # Compare node name
    if tree1[0] != tree2[0]:
        print(f"Name mismatch at {path}: {tree1[0]} != {tree2[0]}")
        return False

    # Compare data
    data1, data2 = tree1[1], tree2[1]

    if data1 is None and data2 is None:
        pass
    elif isinstance(data1, np.ndarray) and isinstance(data2, np.ndarray):
        if data1.dtype != data2.dtype:
            print(
                f"Dtype mismatch at {path}/{tree1[0]}: {data1.dtype} != {data2.dtype}"
            )
            return False
        if not np.array_equal(data1, data2):
            print(f"Data mismatch at {path}/{tree1[0]}")
            return False
    else:
        if isinstance(data1, np.ndarray) or isinstance(data2, np.ndarray):
            print(f"Data type mismatch at {path}/{tree1[0]}")
            return False
        if type(data1) is not type(data2) or data1 != data2:
            print(f"Data mismatch at {path}/{tree1[0]}")
            return False

    # Compare extra (CGNS type)
    extra1, extra2 = tree1[3], tree2[3]
    if extra1 != extra2:
        print(f"Type mismatch at {path}/{tree1[0]}: {extra1} != {extra2}")
        return False

    # Compare children ignoring order
    children1_dict = {c[0]: c for c in tree1[2] or []}
    children2_dict = {c[0]: c for c in tree2[2] or []}

    if set(children1_dict.keys()) != set(children2_dict.keys()):
        print(
            f"Children name mismatch at {path}/{tree1[0]}: {set(children1_dict.keys())} != {set(children2_dict.keys())}"
        )
        return False

    # Recursively compare children
    for name in children1_dict:
        if not compare_cgns_trees(
            children1_dict[name], children2_dict[name], path=f"{path}/{tree1[0]}"
        ):
            return False

    return True


def compare_leaves(d1: Any, d2: Any) -> bool:
    """Compare two leaf values in a CGNS tree or flattened structure, handling arrays and scalars.

    This function supports:
      - NumPy arrays, including byte arrays (converted to str)
      - Floating-point arrays or scalars (compared with tolerance)
      - Integer arrays or scalars (exact comparison)
      - Strings and None

    Args:
        d1 (Any): First value to compare (scalar or np.ndarray).
        d2 (Any): Second value to compare (scalar or np.ndarray).

    Returns:
        bool: True if the values are considered equal, False otherwise.

    Note:
        - Floating-point comparisons use `np.allclose` or `np.isclose` with `rtol=1e-7` and `atol=0`.
        - Byte arrays (`dtype.kind == "S"`) are converted to string before comparison.

    Examples:
        >>> compare_leaves(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
        True
        >>> compare_leaves(3.0, 3.00000001)
        True
        >>> compare_leaves(np.array([1, 2]), np.array([2, 1]))
        False
    """
    # Convert bytes arrays to str
    if isinstance(d1, np.ndarray) and d1.dtype.kind == "S":
        d1 = d1.astype(str)
    if isinstance(d2, np.ndarray) and d2.dtype.kind == "S":
        d2 = d2.astype(str)

    if d1 is None or d2 is None:
        return d1 is d2
    # NumPy comparisons would broadcast different shapes
    if np.shape(d1) != np.shape(d2):
        return False

    # Both arrays
    if isinstance(d1, np.ndarray) and isinstance(d2, np.ndarray):
        if np.issubdtype(d1.dtype, np.floating) or np.issubdtype(d2.dtype, np.floating):
            return bool(np.allclose(d1, d2, rtol=1e-7, atol=0))
        else:
            return bool(np.array_equal(d1, d2))

    # Scalars (int/float/str/None)
    if isinstance(d1, float) or isinstance(d2, float):
        return bool(np.isclose(d1, d2, rtol=1e-7, atol=0))
    return bool(d1 == d2)


def compare_cgns_trees_no_types(
    tree1: CGNSTree, tree2: CGNSTree, path: str = "CGNSTree"
) -> bool:
    """Recursively compare two CGNS trees ignoring the order of children and relaxing strict type checks.

    This function is useful for heterogeneous or nested CGNS samples,
    such as those encountered in Hugging Face Arrow datasets. It compares:
    - Node names
    - Node data using `compare_leaves` (supports arrays, scalars, strings)
    - CGNS type (extra field)
    - Children nodes by name, ignoring their order

    Args:
        tree1 (CGNSTree): The first CGNS tree node to compare.
        tree2 (CGNSTree): The second CGNS tree node to compare.
        path (str, optional): Path for error reporting. Defaults to "CGNSTree".

    Returns:
        bool: True if the trees are considered equivalent, False otherwise.

    Example:
        >>> identical = compare_cgns_trees_no_types(tree1, tree2)
        >>> if identical:
        >>>     print("The trees match ignoring types")
        >>> else:
        >>>     print("The trees differ")
    """
    if tree1[0] != tree2[0]:
        print(f"Name mismatch at {path}: {tree1[0]} != {tree2[0]}")
        return False

    # Compare data using recursive helper
    data1, data2 = tree1[1], tree2[1]
    if not compare_leaves(data1, data2):
        print(f"Data mismatch at {path}/{tree1[0]}")
        return False

    # Compare extra (CGNS type)
    if tree1[3] != tree2[3]:
        print(f"Type mismatch at {path}/{tree1[0]}: {tree1[3]} != {tree2[3]}")
        return False

    # Compare children ignoring order
    children1_dict = {c[0]: c for c in tree1[2] or []}
    children2_dict = {c[0]: c for c in tree2[2] or []}

    if set(children1_dict.keys()) != set(children2_dict.keys()):
        print(
            f"Children name mismatch at {path}/{tree1[0]}: {set(children1_dict.keys())} != {set(children2_dict.keys())}"
        )
        return False

    # Recursively compare children
    for name in children1_dict:
        if not compare_cgns_trees_no_types(
            children1_dict[name], children2_dict[name], path=f"{path}/{tree1[0]}"
        ):
            return False

    return True


def summarize_cgns_tree(pyTree: CGNSTree, verbose=True) -> None:
    """Provide a summary of a CGNS tree's contents.

    Args:
        pyTree (CGNSTree): The CGNS tree to summarize.
        verbose (bool, optional): If True, include detailed field information. Defaults to True.

    Example:
        >>> summarize_cgns_tree(pyTree)
        Number of Bases: 2
        Number of Zones: 5
        Number of Nodes: 20
        Number of Elements: 10
        Number of Fields: 8

        Fields:
          'Base1/Zone1/Solution1/Field1'
          'Base1/Zone1/Solution1/Field2'
          'Base2/Zone2/Solution2/Field1'
          ...
    """
    summary = []
    base_paths = CGU.getPathsByTypeSet(pyTree, ["CGNSBase_t"])
    nb_base = len(base_paths)
    nb_zones = 0
    nb_nodes = 0
    nb_elements = 0
    nb_fields = 0
    fields = []

    # Bases
    for base_path in base_paths:
        base_node = CGU.getNodeByPath(pyTree, base_path)
        base_name = base_node[0]

        zone_paths = CGU.getPathsByTypeSet(base_node, ["Zone_t"])
        nb_zones += len(zone_paths)

        # Zones
        for zone_path in zone_paths:
            zone_node = CGU.getNodeByPath(base_node, zone_path)
            zone_name = zone_node[0]
            # Read number of nodes and elements from the Zone node
            # (one row per index of a structured zone)
            zone_sizes = np.atleast_2d(zone_node[1])
            nb_nodes += np.prod(zone_sizes[:, 0])
            nb_elements += np.prod(zone_sizes[:, 1])

            # Flow Solutions (Fields)
            sol_paths = CGU.getPathsByTypeSet(zone_node, ["FlowSolution_t"])
            if sol_paths:
                for sol_path in sol_paths:
                    sol_node = CGU.getNodeByPath(zone_node, sol_path)
                    sol_name = sol_node[0]
                    field_names = [n[0] for n in sol_node[2]]
                    nb_fields += len(field_names)
                    fields.append((field_names, sol_name, zone_name, base_name))

    summary.append(f"Number of Bases: {nb_base}")
    summary.append(f"Number of Zones: {nb_zones}")
    summary.append(f"Number of Nodes: {nb_nodes}")
    summary.append(f"Number of Elements: {nb_elements}")
    summary.append(f"Number of Fields: {nb_fields}")
    summary.append("")

    if verbose:
        summary.append("Fields :")
        for field_names, sol_name, zone_name, base_name in fields:
            for field_name in field_names:
                summary.append(f"  {base_name}/{zone_name}/{sol_name}/{field_name}")

    print("\n".join(summary))
    return None


def flatten_cgns_tree(
    pyTree: CGNSTree,
) -> tuple[dict[str, object], dict[str, str]]:
    """Flatten a CGNS tree into dictionaries of primitives.

    Args:
        pyTree (CGNSTree): The CGNS tree to flatten.

    Returns:
        tuple[dict[str, object], dict[str, str]]:
            - flat: dict of paths to primitive values
            - cgns_types: dict of paths to CGNS type strings
    """
    flat = {}
    cgns_types = {}

    def visit(tree, path=""):
        for node in tree[2]:
            name, data, children, cgns_type = node
            new_path = f"{path}/{name}" if path else name

            if new_path in flat:  # pragma: no cover
                raise RuntimeError(
                    f"Error: Non unique path for every entity. The path '{new_path}' points to multiple data. Try changing the name of your fields"
                )
            flat[new_path] = data
            cgns_types[new_path] = cgns_type

            if children:
                visit(node, new_path)

    visit(pyTree)
    return flat, cgns_types


def nodes_to_tree(nodes: dict[str, CGNSTree]) -> CGNSTree | None:
    """Reconstruct a CGNS tree from a dictionary of nodes keyed by their paths.

    Each node is assumed to follow the CGNSTree format:
    [name: str, data: Any, children: List[CGNSTree], cgns_type: str]

    The dictionary keys are the full paths to each node, e.g. "Base1/Zone1/Field1".

    Args:
        nodes (Dict[str, CGNSTree]): A dictionary mapping node paths to CGNSTree nodes.

    Returns:
        Optional[CGNSTree]: The root CGNSTree node with all children linked,
        or None if the input dictionary is empty.

    Note:
        - Nodes with a path of length 1 are treated as root-level nodes.
        - The root node is named "CGNSTree" with type "CGNSTree_t".
        - Parent-child relationships are reconstructed using path prefixes.
    """
    root = None
    for path, node in nodes.items():
        parts = path.split("/")
        if len(parts) == 1:
            # root-level node
            if root is None:
                root = ["CGNSTree", None, [node], "CGNSTree_t"]
            else:
                root[2].append(node)
        else:
            parent_path = "/".join(parts[:-1])
            parent = nodes[parent_path]
            parent[2].append(node)
    return root


def unflatten_cgns_tree(
    flat: dict[str, object],
    cgns_types: dict[str, str],
) -> CGNSTree:
    """Reconstruct a CGNS tree from flattened dictionaries of data and types.

    This function takes a "flat" representation of a CGNS tree, where each node
    is stored in a dictionary keyed by its full path (e.g., "Base1/Zone1/Field1"),
    and another dictionary mapping each path to its CGNS type. It rebuilds the
    original tree structure by creating nodes and linking them according to their paths.

    Args:
        flat (dict[str, object]): Dictionary mapping node paths to their data values.
            The data can be a scalar, list, numpy array, or None.
        cgns_types (dict[str, str]): Dictionary mapping node paths to CGNS type strings
            (e.g., "Zone_t", "FlowSolution_t").

    Returns:
        CGNSTree: The reconstructed CGNS tree with nodes properly nested according
        to their paths. Each node is a list in the format:
        [name: str, data: Any, children: List[CGNSTree], cgns_type: str]

    Example:
        >>> flat = {
        >>>     "Base1": None,
        >>>     "Base1/Zone1": [10, 20],
        >>>     "Base1/Zone1/Field1": [1.0, 2.0]
        >>> }
        >>> cgns_types = {
        >>>     "Base1": "CGNSBase_t",
        >>>     "Base1/Zone1": "Zone_t",
        >>>     "Base1/Zone1/Field1": "FlowSolution_t"
        >>> }
        >>> tree = unflatten_cgns_tree(flat, cgns_types)
    """
    # Build all nodes from paths
    nodes = {}

    for path, value in flat.items():
        cgns_type = cgns_types.get(path)
        nodes[path] = [path.split("/")[-1], value, [], cgns_type]

    # Re-link nodes into tree structure
    return nodes_to_tree(nodes) or ["CGNSTree", None, [], "CGNSTree_t"]


def update_features_for_CGNS_compatibility(
    features: list[str],
    context_constant_features: Iterable[str],
    context_variable_features: Iterable[str],
) -> list[str]:
    """Expand a list of feature paths to include all CGNS hierarchy nodes and metadata required for compatibility.

    This function takes a list of requested features and expands it to include all necessary
    CGNS tree nodes, metadata, and temporal information (_times suffixes) needed to maintain
    a valid and complete CGNS structure. It handles different feature types (global, fields,
    coordinates, elements, boundary conditions) and ensures all parent nodes and related
    metadata are included.

    Args:
        features (list[str]): List of feature paths to expand. Paths follow the CGNS hierarchy
            format (e.g., "Base/Zone/Solution/Field", "Global/parameter").
        context_constant_features (list[str]): Set of constant feature paths available in the
            context (e.g., grid coordinates, element connectivity).
        context_variable_features (list[str]): Set of variable feature paths available in the
            context (e.g., flow solution fields, time-varying parameters).

    Returns:
        list[str]: Expanded list of feature paths, including original requested
            features, parent nodes in the CGNS hierarchy, associated metadata nodes,
            temporal information, and related structural elements.

    Raises:
        KeyError: If any requested feature is not found in the combined context features.

    Example:
        >>> context_const = {'Base/Zone', 'Base/Zone/GridCoordinates', ...}
        >>> context_var = {'Base/Zone/GridCoordinates/CoordinateX', ...}
        >>> features = ['Base/Zone/GridCoordinates/CoordinateX']
        >>> expanded = update_features_for_CGNS_compatibility(
        ...     features, context_const, context_var
        ... )
        >>> 'Base/Zone/GridCoordinates' in expanded
        True
        >>> 'Base/Zone/GridCoordinates/CoordinateX_times' in expanded
        True

    Note:
        - The function creates a copy of the input features list to avoid modifying the original.
        - Features with type 'field' automatically include their parent FlowSolution node
          and GridLocation metadata.
        - Global features trigger inclusion of 'Global' and 'Global_times' nodes.
        - Spatial features (coordinates, elements, boundary conditions) include full zone
          hierarchy (Base, Zone, ZoneType, FamilyName) and related structural information.
    """
    # Create a copy to avoid modifying the input list
    features = features.copy()

    context_features = set(context_constant_features) | set(context_variable_features)
    missing = set(features) - context_features

    if missing:
        raise KeyError(f"Missing features in dataset/converter: {sorted(missing)}")

    bases = set()
    spatial_features_b_z = set()

    feat_to_append_from_fields = []
    for feat in features:
        details = get_feature_details_from_path(feat)
        if "base" in details:
            bases.add(details["base"])
        if details["type"] == "global":
            bases.add("Global")
        if details["type"] in ["elements", "coordinate", "boundary_condition", "field"]:
            spatial_features_b_z.add((details["base"], details["zone"]))
        if details["type"] == "field":
            parts = feat.split("/")
            root = "/".join(parts[:-1])
            if root not in features:
                feat_to_append_from_fields.append(root)

    for feat in feat_to_append_from_fields:
        features.append(feat)
        features.append(feat + "/GridLocation")

    if "Global" in bases:
        features.append("Global")
        features.append("Global_times")

    zone_or_familly = {}
    for feat in context_features:
        details = get_feature_details_from_path(feat)
        parts = feat.split("/")

        if len(parts) == 2 and not feat.endswith("_times") and parts[0] != "Global":
            if parts[0] not in zone_or_familly:
                zone_or_familly[parts[0]] = {parts[1]}
            else:
                zone_or_familly[parts[0]].add(parts[1])

        if (
            details["type"] in ["elements", "coordinate", "boundary_condition"]
            and (details["base"], details["zone"]) in spatial_features_b_z
        ):
            features.append(feat)

            root = "/".join(parts[:-1])
            if root not in features:
                features.append(root)
            if len(parts) == 5:
                root = "/".join(parts[:-2])
                if root not in features:
                    features.append(root)

    # Map each base to the set of zones actually selected via a field/spatial
    # feature. Used to distinguish family nodes from zone nodes by path only.
    selected_zones_per_base = defaultdict(set)
    for b, z in spatial_features_b_z:
        selected_zones_per_base[b].add(z)

    for b, z in spatial_features_b_z:
        features.append(f"{b}")
        features.append(f"{b}_times")
        features.append(f"{b}/{z}")
        features.append(f"{b}/{z}_times")
        features.append(f"{b}/{z}/ZoneType")
        features.append(f"{b}/{z}/ZoneType_times")

        # Include the zone's own family reference only if it exists.
        if f"{b}/{z}/FamilyName" in context_features:
            features.append(f"{b}/{z}/FamilyName")
            features.append(f"{b}/{z}/FamilyName_times")

        # Include the base-level family nodes. Families cannot be distinguished
        # from zones by type via paths alone, so we use a path-only heuristic:
        # any 2-level child of the base that is not a selected zone and is not a
        # ``Time`` node is treated as a family. Over-including tiny metadata
        # family nodes keeps the tree self-consistent and is harmless, and no
        # sibling geometry is pulled in since coordinates/elements/BCs are
        # gated on ``spatial_features_b_z`` above.
        for child in zone_or_familly.get(b, set()):
            if child in selected_zones_per_base[b] or child == "Time":
                continue
            features.append(f"{b}/{child}")
            features.append(f"{b}/{child}_times")

    feat_times_to_append = []
    for feat in features:
        if not feat.endswith("_times"):
            feat_times_to_append.append(feat)

    for feat in feat_times_to_append:
        features.append(feat + "_times")

    features = list(set(features))

    return features
