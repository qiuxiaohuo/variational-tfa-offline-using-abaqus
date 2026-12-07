# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Shared continuum mechanics, Gmsh mesh/PBC geometry, material, and I/O utilities."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import gmsh
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# Voigt notation conventions
# ---------------------------------------------------------------------------

# Offline/online engineering-strain Voigt ordering: (11, 22, 33, 23, 13, 12).
VOIGT_COMPONENTS = ("11", "22", "33", "23", "13", "12")

# Native Abaqus ordering for *Elastic and *Expansion, type=ANISO.
ABAQUS_COMPONENTS = ("11", "22", "33", "12", "13", "23")

# Tensor index pairs (i, j) for the three engineering shear components in VOIGT_COMPONENTS.
SHEAR_PAIRS = ((1, 2), (0, 2), (0, 1))

# Index permutations between VOIGT_COMPONENTS and ABAQUS_COMPONENTS.
VOIGT_TO_ABAQUS = [VOIGT_COMPONENTS.index(c) for c in ABAQUS_COMPONENTS]
ABAQUS_TO_VOIGT = [ABAQUS_COMPONENTS.index(c) for c in VOIGT_COMPONENTS]

# Column headers for the 36 components of the 6x6 elastic concentration tensor
# stored in column-major (Fortran) order in e_gpt.csv.
CONCENTRATION_COLUMNS = [
    f"e_{row}_{col}" for col in VOIGT_COMPONENTS for row in VOIGT_COMPONENTS
]

# Local face node patterns for Tet4 (4 triangular faces) and Hex8 (6 quad faces).
_ELEMENT_FACES = {
    4: [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
    8: [
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ],
}

# Reference corners of a Hex8 element in isoparametric coordinates [-1, 1]^3,
# ordered to match Abaqus C3D8 integration-point numbering.
_HEX8_CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=float,
)


# ---------------------------------------------------------------------------
# Voigt strain tensor algebra
# ---------------------------------------------------------------------------

def strain_vector_to_tensor(vector: np.ndarray) -> np.ndarray:
    """Convert a 6-component engineering strain vector (VOIGT_COMPONENTS) to a 3x3 symmetric tensor."""
    tensor = np.diag(vector[:3]).astype(float)
    for gamma, (i, j) in zip(vector[3:], SHEAR_PAIRS):
        tensor[i, j] = tensor[j, i] = 0.5 * gamma
    return tensor


def strain_tensor_to_vector(tensor: np.ndarray) -> np.ndarray:
    """Convert a 3x3 symmetric strain tensor to a 6-component engineering strain vector."""
    normal = [tensor[i, i] for i in range(3)]
    shear = [2.0 * tensor[i, j] for i, j in SHEAR_PAIRS]
    return np.array(normal + shear, dtype=float)


def strain_rotation_matrix(rotation: np.ndarray) -> np.ndarray:
    """Return the 6x6 transformation matrix T mapping strain vectors under E' = R E R^T."""
    return np.column_stack(
        [
            strain_tensor_to_vector(rotation @ strain_vector_to_tensor(basis_vec) @ rotation.T)
            for basis_vec in np.eye(6)
        ]
    )


# ---------------------------------------------------------------------------
# Gmsh mesh reading and periodic boundary geometry
# ---------------------------------------------------------------------------

@dataclass
class Mesh:
    """Conforming 3D periodic unit-cell volume mesh (Tet4 or Hex8)."""

    nodes: np.ndarray         # Original Gmsh node labels, sorted ascending, shape (N_n,)
    points: np.ndarray        # Node coordinates in physical units, shape (N_n, 3)
    elements: np.ndarray      # Original Gmsh volume element labels, sorted ascending, shape (N_e,)
    connectivity: np.ndarray  # Zero-based indices into `nodes`, shape (N_e, 4) or (N_e, 8)
    phases: np.ndarray        # Gmsh 3D physical group tag per element, shape (N_e,)
    volume: np.ndarray        # Positive element volumes, shape (N_e,)

    def element_type(self, requested: str | None = None) -> str:
        """Resolve and validate the Abaqus element type for this mesh."""
        supported = {4: ("C3D4",), 8: ("C3D8", "C3D8R")}[self.connectivity.shape[1]]
        if requested is not None and requested not in supported:
            raise ValueError(
                f"Element type {requested!r} is incompatible with this mesh; expected one of {supported}."
            )
        return requested or supported[0]

    def default_pbc_tolerance(self, factor: float = 1e-4) -> float:
        """Return a geometric PBC matching tolerance scaled by the minimum element characteristic size."""
        h_min = float(np.min(np.cbrt(self.volume)))
        return factor * h_min


def read_mesh(path: Path) -> Mesh:
    """Read and validate a 3D Tet4 or Hex8 periodic unit-cell mesh from Gmsh (.msh)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing Gmsh mesh file: {path}")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(path))

        # Read all mesh nodes and sort by tag for deterministic indexing.
        node_tags, xyz, _ = gmsh.model.mesh.getNodes()
        node_order = np.argsort(node_tags)
        nodes = node_tags[node_order]
        points = xyz.reshape(-1, 3)[node_order]

        # Read 3D volume elements: must be exclusively Tet4 (type 4) or Hex8 (type 5).
        elem_types, elem_blocks, node_blocks = gmsh.model.mesh.getElements(3)
        if len(elem_types) != 1 or elem_types[0] not in (4, 5):
            raise ValueError("Use a volume mesh containing exclusively Tet4 or exclusively Hex8 elements.")

        nodes_per_elem = {4: 4, 5: 8}[elem_types[0]]
        elem_order = np.argsort(elem_blocks[0])
        elements = elem_blocks[0][elem_order]
        elem_node_labels = node_blocks[0].reshape(-1, nodes_per_elem)[elem_order]

        # Retain only nodes referenced by 3D volume elements.
        used_nodes = np.unique(elem_node_labels)
        used_idx = np.searchsorted(nodes, used_nodes)
        if np.any(used_idx == nodes.size) or not np.array_equal(nodes[used_idx], used_nodes):
            raise ValueError("Element connectivity references an undefined mesh node.")
        points = points[used_idx]
        nodes = used_nodes
        connectivity = np.searchsorted(nodes, elem_node_labels)

        if len(np.unique(elements)) != len(elements) or not np.isfinite(points).all():
            raise ValueError("Mesh contains duplicate element labels or nonfinite node coordinates.")
        if int(max(nodes[-1], elements[-1])) > 999_999_999:
            raise ValueError("Abaqus node and element labels must have at most 9 digits.")

        # Map each 3D element to its unique Gmsh physical group tag (constituent phase).
        phases = np.zeros(len(elements), dtype=int)
        for _, phase_tag in gmsh.model.getPhysicalGroups(3):
            for entity in gmsh.model.getEntitiesForPhysicalGroup(3, phase_tag):
                _, entity_blocks, _ = gmsh.model.mesh.getElements(3, entity)
                for block in entity_blocks:
                    idx = np.searchsorted(elements, block)
                    if np.any(phases[idx]):
                        raise ValueError("A volume element belongs to more than one 3D physical group.")
                    phases[idx] = phase_tag
        if not np.all(phases):
            raise ValueError("Every volume element must belong to a 3D physical group.")

        # Verify positive Jacobian determinant and element volume.
        min_det_jac = gmsh.model.mesh.getElementQualities(elements, "minDetJac")
        volume = gmsh.model.mesh.getElementQualities(elements, "volume")
        if not np.isfinite(min_det_jac).all() or not np.all(min_det_jac > 0):
            raise ValueError("One or more volume elements have a nonpositive Jacobian.")
        if not np.isfinite(volume).all() or not np.all(volume > 0):
            raise ValueError("One or more volume elements have a nonpositive volume.")

        return Mesh(nodes, points, elements, connectivity, phases, volume)
    finally:
        gmsh.finalize()


def find_periodic_nodes(mesh: Mesh, tolerance: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Verify cuboidal periodicity and return (master_index_per_node, corner_indices).

    Args:
        mesh: Validated 3D unit-cell mesh.
        tolerance: Absolute geometric matching tolerance in physical mesh length units.
            If None, defaults to ``mesh.default_pbc_tolerance()`` (1e-4 * min element size).

    Returns:
        master: Array of shape (N_n,) mapping each node index to its canonical periodic
            representative on the low-coordinate boundary (interior nodes map to themselves).
        corners: Array of 8 node indices located at the cuboid vertices.
    """
    origin = mesh.points.min(axis=0)
    lengths = np.ptp(mesh.points, axis=0)
    if np.any(lengths <= 0) or not np.isclose(mesh.volume.sum(), lengths.prod(), rtol=1e-6, atol=0.0):
        raise ValueError("Total mesh volume does not match the volume of its axis-aligned bounding cuboid.")

    tol = mesh.default_pbc_tolerance() if tolerance is None else float(tolerance)
    min_side = float(np.min(lengths))
    if not (0.0 < tol < 0.01 * min_side):
        raise ValueError(
            f"Periodic tolerance ({tol:g}) must lie in (0, 0.01 * min_side_length = {0.01 * min_side:g})."
        )

    coords = mesh.points - origin
    low = coords <= tol
    high = coords >= (lengths - tol)
    on_boundary = low | high

    # Exactly 8 distinct corner nodes must sit at the cuboid vertices.
    corners = np.flatnonzero(on_boundary.all(axis=1))
    if len(corners) != 8 or len(np.unique(high[corners], axis=0)) != 8:
        raise ValueError("Expected exactly one mesh node at each of the 8 cuboid corners.")

    # Check mesh conformity: every interior face is shared by 2 elements,
    # and every boundary face lies strictly on one of the 6 cuboid faces.
    patterns = _ELEMENT_FACES[mesh.connectivity.shape[1]]
    faces = mesh.connectivity[:, patterns].reshape(-1, len(patterns[0]))
    faces, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    on_box_face = low[faces].all(axis=1) | high[faces].all(axis=1)
    if np.any(counts > 2) or not np.array_equal(counts == 1, on_box_face.any(axis=1)):
        raise ValueError("Mesh contains an unmatched interior face or an invalid exterior face.")

    # Match opposite faces one-to-one along x, y, z and compose master mappings.
    master = np.arange(len(coords))
    for axis in range(3):
        low_nodes = np.flatnonzero(low[:, axis])
        high_nodes = np.flatnonzero(high[:, axis])

        shifted = coords[high_nodes].copy()
        shifted[:, axis] -= lengths[axis]
        matches = cKDTree(coords[low_nodes]).query_ball_point(shifted, tol, p=np.inf)
        if len(low_nodes) != len(high_nodes) or any(len(m) != 1 for m in matches):
            raise ValueError(f"Periodic boundary nodes do not match one-to-one along axis {axis + 1}.")

        paired = low_nodes[np.array([m[0] for m in matches], dtype=int)]
        if len(np.unique(paired)) != len(low_nodes):
            raise ValueError(f"Ambiguous periodic node pairing along axis {axis + 1}.")

        axis_map = np.arange(len(coords))
        axis_map[high_nodes] = paired

        # Note: Only one-to-one nodal periodicity is required for nodal *Equation PBCs.
        # Extruded periodic Tet4 meshes (e.g., fiber-reinforced unit cells) commonly split
        # opposite lateral rectangular faces along opposite diagonals while keeping nodes identical.
        other_axes = np.arange(3) != axis
        if not np.array_equal(on_boundary[high_nodes][:, other_axes], on_boundary[paired][:, other_axes]):
            raise ValueError(f"Inconsistent periodic edge or corner classification along axis {axis + 1}.")

        master = axis_map[master]

    # Final consistency check: wrapping all high-boundary coordinates must land on master nodes.
    wrapped = coords.copy()
    wrapped[high] -= np.broadcast_to(lengths, coords.shape)[high]
    if np.any(high[master]) or np.any(np.abs(wrapped - coords[master]) > tol):
        raise ValueError("Periodic edge mappings do not agree with the corner translations.")

    return master, corners


def compute_integration_volumes(mesh: Mesh, element_type: str) -> np.ndarray:
    """Compute reference integration-point volumes in Abaqus integration-point order.

    For single-point elements (C3D4, C3D8R), each element has one integration point
    carrying the full element volume. For full-integration C3D8, the 8 Gauss-point
    volumes are evaluated from the isoparametric Jacobian determinant.
    """
    if element_type != "C3D8":
        return mesh.volume[:, None]

    gauss_points = _HEX8_CORNERS / np.sqrt(3.0)
    elem_coords = mesh.points[mesh.connectivity]  # shape (N_e, 8, 3)
    gp_volumes = []
    for xi in gauss_points:
        factors = 1.0 + _HEX8_CORNERS * xi
        dN_dxi = np.column_stack(
            [
                _HEX8_CORNERS[:, i] * np.prod(factors[:, np.arange(3) != i], axis=1) / 8.0
                for i in range(3)
            ]
        )
        det_j = np.linalg.det(np.einsum("eni,nj->eij", elem_coords, dN_dxi))
        gp_volumes.append(det_j)

    volumes = np.column_stack(gp_volumes)
    if np.any(volumes <= 0.0):
        raise ValueError("Encountered a nonpositive C3D8 Gauss-point integration volume.")
    return volumes


# ---------------------------------------------------------------------------
# Material and orientation parser (MATL.inp)
# ---------------------------------------------------------------------------

@dataclass
class Material:
    """Linear elastic phase definition with local orientation and global 6x6 stiffness."""

    kind: str               # Abaqus *Elastic TYPE (e.g. ISOTROPIC, ORTHOTROPIC, ...)
    data_lines: list[str]   # Raw Abaqus data lines under *Elastic
    axes: np.ndarray        # 3x3 orthogonal matrix whose columns are local axes (e1', e2', e3')
    stiffness: np.ndarray   # 6x6 elastic stiffness matrix in global VOIGT_COMPONENTS order


def _iter_abaqus_cards(path: Path) -> Iterable[tuple[str, dict[str, str], list[str]]]:
    """Yield (KEYWORD, options_dict, data_lines) tuples from an Abaqus keyword file."""
    current: tuple[str, dict[str, str], list[str]] | None = None
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            if current is not None:
                yield current
            fields = [f.strip() for f in line[1:].split(",")]
            options: dict[str, str] = {}
            for field in filter(None, fields[1:]):
                key, _, value = field.partition("=")
                options[key.strip().upper()] = value.strip().strip('"').upper()
            current = (fields[0].upper(), options, [])
        elif current is None:
            raise ValueError(f"Unexpected data line before the first Abaqus keyword in {path}.")
        else:
            current[2].append(line)
    if current is not None:
        yield current


def _parse_floats(lines: list[str]) -> list[float]:
    """Parse comma-separated floats (supporting Fortran 'D'/'d' exponents)."""
    return [
        float(token.lower().replace("d", "e"))
        for line in lines
        for token in line.split(",")
        if token.strip()
    ]


def _build_local_stiffness(kind: str, data_lines: list[str]) -> np.ndarray:
    """Construct the local 6x6 positive-definite elastic stiffness in VOIGT_COMPONENTS order."""
    values = _parse_floats(data_lines)
    expected_counts = {
        "ISOTROPIC": 2,
        "ENGINEERING CONSTANTS": 9,
        "ORTHOTROPIC": 9,
        "ANISOTROPIC": 21,
    }
    if kind not in expected_counts or len(values) != expected_counts[kind] or not np.isfinite(values).all():
        raise ValueError(f"Unsupported or malformed constant *ELASTIC, TYPE={kind}.")

    if kind == "ISOTROPIC":
        young, poisson = values
        if young <= 0.0 or not (-1.0 < poisson < 0.5):
            raise ValueError("Isotropic elasticity requires E > 0 and -1 < nu < 0.5.")
        mu = young / (2.0 * (1.0 + poisson))
        lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        stiffness = np.diag([2.0 * mu] * 3 + [mu] * 3)
        stiffness[:3, :3] += lam
    elif kind == "ENGINEERING CONSTANTS":
        e1, e2, e3, nu12, nu13, nu23, g12, g13, g23 = values
        if min(e1, e2, e3, g12, g13, g23) <= 0.0:
            raise ValueError("Young's moduli and shear moduli must all be positive.")
        compliance = np.diag(1.0 / np.array([e1, e2, e3, g12, g13, g23], dtype=float))
        for i, j, val in ((0, 1, -nu12 / e1), (0, 2, -nu13 / e1), (1, 2, -nu23 / e2)):
            compliance[i, j] = compliance[j, i] = val
        stiffness = np.linalg.inv(compliance)
    else:
        # Abaqus *Elastic, TYPE=ORTHOTROPIC (9 constants) and TYPE=ANISOTROPIC (21 constants)
        # store upper-triangular entries column-by-column in ABAQUS_COMPONENTS order.
        upper_size = 3 if kind == "ORTHOTROPIC" else 6
        shear_diag = values[6:] if upper_size == 3 else [0.0, 0.0, 0.0]
        stiffness = np.diag([0.0, 0.0, 0.0] + list(shear_diag))
        cursor = 0
        for col in range(upper_size):
            for row in range(col + 1):
                stiffness[col, row] = stiffness[row, col] = values[cursor]
                cursor += 1

    # Verify thermodynamic stability (positive definiteness).
    np.linalg.cholesky(stiffness)

    # Permute from native Abaqus order (11,22,33,12,13,23) to VOIGT_COMPONENTS (11,22,33,23,13,12).
    return stiffness[np.ix_(ABAQUS_TO_VOIGT, ABAQUS_TO_VOIGT)]


def _parse_orientation(options: dict[str, str], data_lines: list[str]) -> np.ndarray:
    """Parse a rectangular coordinate *Orientation card into a 3x3 column-basis matrix."""
    if (
        options.get("SYSTEM", "RECTANGULAR") != "RECTANGULAR"
        or options.get("DEFINITION", "COORDINATES") != "COORDINATES"
    ):
        raise ValueError("Only fixed rectangular *ORIENTATION cards defined by coordinates are supported.")

    coords = _parse_floats(data_lines[:1])
    if len(coords) not in (6, 9) or len(data_lines) not in (1, 2) or not np.isfinite(coords).all():
        raise ValueError("Expected two or three 3D points on the first *ORIENTATION data line.")

    pts = np.array(coords, dtype=float).reshape(-1, 3)
    if len(pts) == 3:
        pts = pts[:2] - pts[2]
    vec_a, vec_b = pts
    normal = np.cross(vec_a, vec_b)
    if np.linalg.norm(normal) <= 1e-12 * np.linalg.norm(vec_a) * np.linalg.norm(vec_b):
        raise ValueError("Material orientation is ill-defined for collinear coordinate points.")

    e1 = vec_a / np.linalg.norm(vec_a)
    e3 = normal / np.linalg.norm(normal)
    axes = np.column_stack((e1, np.cross(e3, e1), e3))

    if len(data_lines) == 1:
        return axes

    rot_spec = _parse_floats(data_lines[1:])
    if len(rot_spec) != 2 or rot_spec[0] not in (1, 2, 3) or not np.isfinite(rot_spec).all():
        raise ValueError("Additional *ORIENTATION rotation line must specify local axis (1-3) and angle (deg).")
    axis_idx, angle_deg = int(rot_spec[0]) - 1, rot_spec[1]
    rot_mat = Rotation.from_rotvec(np.eye(3)[axis_idx] * np.deg2rad(angle_deg)).as_matrix()
    return axes @ rot_mat


def read_materials(path: Path, expected_phases: Iterable[int] | None = None) -> dict[int, Material]:
    """Read constituent elastic properties and orientations from MATL.inp.

    Returns a dictionary keyed by sorted Gmsh physical group tag.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing material definition file: {path}")

    allowed_options = {
        "MATERIAL": {"NAME"},
        "ELASTIC": {"TYPE"},
        "ORIENTATION": {"NAME", "DEFINITION", "SYSTEM"},
        "SOLID SECTION": {"ELSET", "MATERIAL", "ORIENTATION"},
    }

    orientations: dict[str, np.ndarray] = {}
    sections: dict[int, tuple[str | None, str | None]] = {}
    elastic_defs: dict[str, tuple[str, list[str], np.ndarray]] = {}
    material_names: set[str] = set()
    current_mat: str | None = None

    for keyword, options, data_lines in _iter_abaqus_cards(path):
        if keyword not in allowed_options or (options.keys() - allowed_options[keyword]):
            raise ValueError(f"Unsupported material keyword or parameter: *{keyword}, {options}.")

        if keyword == "MATERIAL":
            current_mat = options.get("NAME")
            if not current_mat or current_mat in material_names or data_lines:
                raise ValueError("Each *MATERIAL must have a unique NAME and no data lines.")
            material_names.add(current_mat)
        elif keyword == "ELASTIC":
            if current_mat is None or current_mat in elastic_defs:
                raise ValueError("Each *MATERIAL must define exactly one *ELASTIC block.")
            kind = options.get("TYPE", "ISOTROPIC")
            elastic_defs[current_mat] = (kind, data_lines, _build_local_stiffness(kind, data_lines))
        elif keyword == "ORIENTATION":
            name = options.get("NAME")
            if not name or name in orientations:
                raise ValueError("Each *ORIENTATION must have a unique NAME.")
            orientations[name] = _parse_orientation(options, data_lines)
        else:  # SOLID SECTION
            match = re.fullmatch(r"PHASE_([1-9][0-9]*)", options.get("ELSET", ""))
            if not match or int(match[1]) in sections or _parse_floats(data_lines):
                raise ValueError("Define one *SOLID SECTION with ELSET=PHASE_<physical tag> per phase.")
            sections[int(match[1])] = (options.get("MATERIAL"), options.get("ORIENTATION"))

    if not sections or (expected_phases is not None and set(sections) != set(expected_phases)):
        raise ValueError("MATL.inp solid sections must match the mesh 3D physical groups one-to-one.")

    materials: dict[int, Material] = {}
    for phase_tag, (mat_name, ori_name) in sorted(sections.items()):
        if mat_name not in elastic_defs or (ori_name is not None and ori_name not in orientations):
            raise ValueError(f"Unknown material or orientation referenced by phase {phase_tag}.")
        kind, data_lines, local_stiffness = elastic_defs[mat_name]
        if ori_name is None and kind != "ISOTROPIC":
            raise ValueError(f"Anisotropic/orthotropic phase {phase_tag} requires an *ORIENTATION.")
        axes = orientations[ori_name] if ori_name is not None else np.eye(3)
        # Rotate local stiffness into global coordinates: L_glob = T^T L_loc T,
        # where T maps global engineering strain vectors to local coordinates.
        transform = strain_rotation_matrix(axes.T)
        global_stiffness = transform.T @ local_stiffness @ transform
        materials[phase_tag] = Material(kind, data_lines, axes, global_stiffness)

    return materials


# ---------------------------------------------------------------------------
# Partition/projection settings (PTN.json) and CSV/DAT file I/O
# ---------------------------------------------------------------------------

@dataclass
class PartitionSettings:
    """User configuration from PTN.json for clustering and spectral projection."""

    partitions: dict[int, int]  # Mapping: Gmsh physical tag -> number of partitions
    epsilon_tol: float          # Near-zero eigenvalue filter tolerance in (0, 1)
    eta_cut: float              # Cumulative compatible-energy cutoff in [0, 1]
    random_seed: int = 10086    # Seed for deterministic K-means++ initialization


def read_partition_settings(path: Path) -> PartitionSettings:
    """Read and validate partition and spectral-projection settings from PTN.json."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing partition settings file: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        counts = {int(k): v for k, v in raw["partitions"].items()}
        epsilon_tol = raw["epsilon_tol"]
        eta_cut = raw["eta_cut"]
        random_seed = raw.get("random_seed", 10086)
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError("PTN.json must define 'partitions', 'epsilon_tol', and 'eta_cut'.") from exc

    if (
        not counts
        or len(counts) != len(raw["partitions"])
        or any(tag < 1 or type(cnt) is not int or cnt < 1 for tag, cnt in counts.items())
    ):
        raise ValueError("'partitions' in PTN.json must map positive physical tags to positive integer counts.")
    if (
        type(epsilon_tol) not in (int, float)
        or not (0.0 < epsilon_tol < 1.0)
        or type(eta_cut) not in (int, float)
        or not (0.0 <= eta_cut <= 1.0)
    ):
        raise ValueError("Require 0 < epsilon_tol < 1 and 0 <= eta_cut <= 1 in PTN.json.")
    if type(random_seed) is not int or random_seed < 0:
        raise ValueError("'random_seed' in PTN.json must be a nonnegative integer.")

    return PartitionSettings(counts, float(epsilon_tol), float(eta_cut), random_seed)


def write_concentration_csv(
    path: Path,
    mesh: Mesh,
    weights: np.ndarray,
    concentration: np.ndarray,
) -> None:
    """Write integration-point elastic strain concentration tensors to e_gpt.csv."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    num_elements, num_ip = weights.shape
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["element_label", "integration_point", "phase_tag", "ivol", *CONCENTRATION_COLUMNS])
        for elem_idx in range(num_elements):
            for ip_idx in range(num_ip):
                writer.writerow(
                    [
                        mesh.elements[elem_idx],
                        ip_idx + 1,
                        mesh.phases[elem_idx],
                        weights[elem_idx, ip_idx],
                        *concentration[elem_idx, ip_idx].ravel(order="F"),
                    ]
                )


def read_element_concentration_csv(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read e_gpt.csv and volume-average integration-point concentration tensors per element.

    Returns:
        (element_labels, phase_tags, element_volumes, element_features)
        where element_features has shape (N_e, 36) in column-major Voigt order.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing concentration CSV file: {path}")

    dtype = [
        (name, "i8" if idx < 3 else "f8")
        for idx, name in enumerate(
            ["element_label", "integration_point", "phase_tag", "ivol", *CONCENTRATION_COLUMNS]
        )
    ]
    data = np.loadtxt(path, dtype=dtype, delimiter=",", skiprows=1, ndmin=1)
    if not len(data):
        raise ValueError(f"No integration-point records found in {path}.")

    elem_ids, first_idx, inverse = np.unique(
        data["element_label"], return_index=True, return_inverse=True
    )
    inverse = inverse.ravel()
    phases = data["phase_tag"][first_idx]
    weights = data["ivol"]
    features = np.column_stack([data[col] for col in CONCENTRATION_COLUMNS])

    if (
        not np.all(weights > 0.0)
        or not np.isfinite(weights).all()
        or not np.isfinite(features).all()
        or not np.array_equal(phases[inverse], data["phase_tag"])
    ):
        raise ValueError(f"Invalid or inconsistent concentration records in {path}.")

    elem_volumes = np.bincount(inverse, weights=weights)
    weighted_sums = np.zeros((len(elem_ids), len(CONCENTRATION_COLUMNS)), dtype=float)
    np.add.at(weighted_sums, inverse, weights[:, None] * features)
    return elem_ids, phases, elem_volumes, weighted_sums / elem_volumes[:, None]


def write_partition_csv(
    path: Path,
    elements: np.ndarray,
    phases: np.ndarray,
    partitions: np.ndarray,
    volumes: np.ndarray,
) -> None:
    """Write element-to-partition assignments to ptn_idx.csv."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["element_label", "phase_tag", "partition", "element_volume"])
        writer.writerows(zip(elements, phases, partitions, volumes))


def read_partition_csv(path: Path, mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Read and validate ptn_idx.csv against `mesh`.

    Returns:
        partitions: 1-based partition index per element (aligned with `mesh.elements`).
        partition_phases: Gmsh physical phase tag for each partition (1..N_ptn).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing partition CSV file: {path}")

    dtype = [("element", "i8"), ("phase", "i8"), ("partition", "i8"), ("volume", "f8")]
    data = np.loadtxt(path, dtype=dtype, delimiter=",", skiprows=1, ndmin=1)
    data.sort(order="element")
    partitions = data["partition"]

    if (
        not np.array_equal(data["element"], mesh.elements)
        or not np.array_equal(data["phase"], mesh.phases)
        or not np.all(partitions > 0)
    ):
        raise ValueError(f"Partition element labels or phase tags do not match the mesh: {path}.")

    unique_ptns, first_idx = np.unique(partitions, return_index=True)
    if not np.array_equal(unique_ptns, np.arange(1, len(unique_ptns) + 1)):
        raise ValueError("Partition indices must be consecutive integers starting from 1.")

    partition_phases = mesh.phases[first_idx]
    if not np.array_equal(partition_phases[partitions - 1], mesh.phases):
        raise ValueError("Invalid partition assignment: a partition spans multiple phases.")

    return partitions, partition_phases


@dataclass
class InfluenceData:
    """Offline homogenized stiffness, elastic concentration, and influence tensors."""

    phase: np.ndarray          # 1-based sequential phase index per partition, shape (N_ptn,)
    fraction: np.ndarray       # Volume fraction per partition, shape (N_ptn,)
    stiffness: np.ndarray      # Homogenized macroscopic stiffness L_bar, shape (6, 6)
    concentration: np.ndarray  # Partition-averaged concentration E_r, shape (N_ptn, 6, 6)
    influence: np.ndarray      # Partition influence tensors P_{rs}, shape (N_ptn, N_ptn, 6, 6)


def _write_matrix6(stream, matrix: np.ndarray) -> None:
    """Write a 6x6 matrix in Fortran-style fixed-width scientific notation (%16.8E)."""
    for row in matrix:
        stream.write("".join(f"{val:16.8E}" for val in row) + "\n")


def _write_block_tensor_section(stream, symbol: str, matrices: np.ndarray) -> None:
    """Write an (N_ptn, N_ptn, 6, 6) block matrix in fixed-width online-solver format."""
    stream.write(f"*{symbol}_nn\n")
    n_ptn = len(matrices)
    for source in range(n_ptn):
        for response in range(n_ptn):
            stream.write(f"Part,Part:{response + 1:4d},{source + 1:4d}\n")
            _write_matrix6(stream, matrices[response, source])


def write_influence_dat(path: Path, data: InfluenceData, num_phases: int) -> None:
    """Write offline homogenization and influence tensors to infl.dat."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"*NSD\n{3:8d}\n")
        stream.write(f"*NFV\n{3:8d}\n")
        stream.write(f"*PHASE\n{num_phases:8d}\n")
        stream.write(f"*NPART\n{len(data.phase):8d}\n")
        stream.write("*PTN2PHASE\n")
        for phase_idx in data.phase:
            stream.write(f"{int(phase_idx):8d}\n")
        stream.write("*Volf\n")
        for vol_frac in data.fraction:
            stream.write(f"{float(vol_frac):16.8E}\n")
        stream.write("*HomoL\n")
        _write_matrix6(stream, data.stiffness)
        stream.write("*E_n\n")
        for block_idx, mat in enumerate(data.concentration, 1):
            stream.write(f"Part:{block_idx:4d}\n")
            _write_matrix6(stream, mat)
        _write_block_tensor_section(stream, "P", data.influence)


def read_influence_dat(path: Path) -> tuple[InfluenceData, int]:
    """Read offline influence tensor data from infl.dat."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing influence tensor file: {path}")

    lines = iter(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())

    def expect(expected_label: str) -> None:
        actual = next(lines, "").replace(" ", "")
        if actual.upper() != expected_label.upper():
            raise ValueError(f"Expected {expected_label!r} in {path}, got {actual!r}.")

    def next_line() -> str:
        return next(lines, "")

    def read_matrix6() -> np.ndarray:
        mat = np.array([[float(tok) for tok in next_line().split()] for _ in range(6)], dtype=float)
        if mat.shape != (6, 6) or not np.isfinite(mat).all():
            raise ValueError(f"Malformed 6x6 tensor block in {path}.")
        return mat

    first_header = next_line().replace(" ", "").upper()
    if first_header == "*NSD":
        if int(next_line()) != 3:
            raise ValueError(f"Only 3D unit cells (*NSD = 3) are supported in {path}.")
        expect("*NFV")
        if int(next_line()) != 3:
            raise ValueError(f"Expected 3 field variables (*NFV = 3) in {path}.")
        expect("*PHASE")
    elif first_header != "*PHASE":
        raise ValueError(f"Expected '*NSD' or '*PHASE' in {path}, got {first_header!r}.")

    num_phases = int(next_line())
    expect("*NPART")
    n_ptn = int(next_line())
    expect("*PTN2PHASE")
    phase = np.array([int(next_line()) for _ in range(n_ptn)], dtype=int)
    expect("*Volf")
    fraction = np.array([float(next_line()) for _ in range(n_ptn)], dtype=float)

    if (
        not (1 <= num_phases <= n_ptn)
        or np.any((phase < 1) | (phase > num_phases))
        or not np.all(fraction > 0.0)
        or not np.isclose(fraction.sum(), 1.0, rtol=0.0, atol=1e-6)
    ):
        raise ValueError(f"Invalid phase indices or volume fractions in {path}.")

    expect("*HomoL")
    stiffness = read_matrix6()

    expect("*E_n")
    concentration = []
    for block_idx in range(n_ptn):
        expect(f"Part:{block_idx + 1}")
        concentration.append(read_matrix6())

    expect("*P_nn")
    influence = np.empty((n_ptn, n_ptn, 6, 6), dtype=float)
    for source in range(n_ptn):
        for response in range(n_ptn):
            expect(f"Part,Part:{response + 1},{source + 1}")
            influence[response, source] = read_matrix6()

    if next(lines, None) is not None:
        raise ValueError(f"Unexpected trailing data in {path}.")

    return InfluenceData(phase, fraction, stiffness, np.array(concentration), influence), num_phases


def write_projection_dat(path: Path, projection: np.ndarray) -> None:
    """Write the spectral projection matrix Q to proj.dat."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"*NPART\n{len(projection):8d}\n")
        _write_block_tensor_section(stream, "Q", projection)
