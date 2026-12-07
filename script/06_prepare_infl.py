# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Stage 6: Split partition-interface nodes and generate six influence-tensor Abaqus decks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from abq_common import (
    source_load_case_names,
    write_job_decks,
    write_mesh_inp,
    write_pbc_inp,
    write_set_inp,
)
from mes_common import (
    Mesh,
    find_periodic_nodes,
    read_materials,
    read_mesh,
    read_partition_csv,
)


def split_partition_nodes(
    mesh: Mesh,
    partitions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Duplicate nodes shared across distinct partitions while keeping element labels intact.

    Because Abaqus prescribes *Temperature on nodes rather than elements, duplicating
    interface nodes allows a unit temperature dT = +1 on PTN_NODES_s to induce a strictly
    piecewise-constant thermal eigenstrain inside partition s only. Displacement continuity
    across the split nodes is restored together with periodic constraints in pbc.inp.

    Returns:
        (node_labels, original_node_indices, partition_groups, new_connectivity_labels)
    """
    node_ptn_pairs = np.column_stack(
        (mesh.connectivity.ravel(), np.repeat(partitions, mesh.connectivity.shape[1]))
    )
    unique_pairs, inverse = np.unique(node_ptn_pairs, axis=0, return_inverse=True)
    original_indices, groups = unique_pairs.T

    # Preserve original Gmsh node labels for the first occurrence of each node;
    # assign consecutive new labels beyond max(mesh.nodes) to duplicated copies.
    _, first_occ = np.unique(original_indices, return_index=True)
    node_labels = np.empty(len(original_indices), dtype=np.int64)
    node_labels[first_occ] = mesh.nodes
    is_copy = np.ones(len(node_labels), dtype=bool)
    is_copy[first_occ] = False
    node_labels[is_copy] = np.arange(1, 1 + int(is_copy.sum()), dtype=np.int64) + int(mesh.nodes[-1])

    if node_labels.max() > 999_999_999:
        raise ValueError("Duplicated Abaqus node labels exceed the 9-digit limit.")

    new_connectivity = node_labels[inverse].reshape(mesh.connectivity.shape)
    return node_labels, original_indices, groups, new_connectivity


def run(
    mesh_path: Path,
    matl_path: Path,
    ptn_idx_path: Path,
    out_dir: Path,
    element_type: str | None = None,
    pbc_tol: float | None = None,
) -> None:
    """Write split-node mesh, merged PBCs, partition sets, and 6 multi-load-case decks."""
    mesh = read_mesh(mesh_path)
    materials = read_materials(matl_path, expected_phases=np.unique(mesh.phases))
    resolved_type = mesh.element_type(element_type)
    tol = mesh.default_pbc_tolerance() if pbc_tol is None else pbc_tol
    master, corners = find_periodic_nodes(mesh, tolerance=tol)
    partitions, partition_phases = read_partition_csv(ptn_idx_path, mesh)

    node_labels, original_idx, groups, new_conn = split_partition_nodes(mesh, partitions)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_mesh_inp(
        out_dir / "mesh.inp",
        node_labels,
        mesh.points[original_idx],
        mesh.elements,
        new_conn,
        resolved_type,
    )
    write_pbc_inp(out_dir / "pbc.inp", node_labels, original_idx, master, corners)
    write_set_inp(out_dir / "phase_set.inp", "Elset", "PHASE", mesh.elements, mesh.phases)
    write_set_inp(out_dir / "ptn_set.inp", "Elset", "PTN", mesh.elements, partitions)
    write_set_inp(out_dir / "ptn_set.inp", "Nset", "PTN_NODES", node_labels, groups, append=True)

    num_partitions = len(partition_phases)
    write_job_decks(
        out_dir,
        prefix="infl",
        materials=materials,
        load_cases=source_load_case_names(num_partitions),
        shared_includes=("mesh.inp", "phase_set.inp", "ptn_set.inp"),
    )
    print(
        f"Prepared 6 influence decks ({resolved_type}, {num_partitions} load cases each, "
        f"{len(node_labels)} split nodes) in {out_dir}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="Input Gmsh periodic mesh (UC.msh)")
    parser.add_argument("--matl", type=Path, required=True, help="Input Abaqus material file (MATL.inp)")
    parser.add_argument("--ptn-idx", type=Path, required=True, help="Input partition CSV (ptn_idx.csv)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for influence decks")
    parser.add_argument(
        "--element-type",
        choices=("C3D4", "C3D8", "C3D8R"),
        default=None,
        help="Abaqus element type (default: C3D4 for Tet4, C3D8 for Hex8)",
    )
    parser.add_argument(
        "--pbc-tol",
        type=float,
        default=None,
        help="Absolute geometric PBC tolerance in mesh length units (default: 1e-4 * min element size)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        run(
            args.mesh,
            args.matl,
            args.ptn_idx,
            args.out_dir,
            element_type=args.element_type,
            pbc_tol=args.pbc_tol,
        )
    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
        raise SystemExit(f"06_prepare_infl: {exc}") from exc


if __name__ == "__main__":
    main()
