# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Stage 1: Verify cuboidal mesh periodicity and write Abaqus PBC equations (pbc.inp)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from abq_common import write_pbc_inp
from mes_common import find_periodic_nodes, read_mesh


def run(
    mesh_path: Path,
    output_path: Path,
    element_type: str | None = None,
    pbc_tol: float | None = None,
) -> None:
    """Validate the periodic Gmsh mesh and write periodic displacement constraints."""
    mesh = read_mesh(mesh_path)
    resolved_type = mesh.element_type(element_type)
    tol = mesh.default_pbc_tolerance() if pbc_tol is None else pbc_tol
    master, corners = find_periodic_nodes(mesh, tolerance=tol)
    write_pbc_inp(output_path, mesh.nodes, np.arange(len(mesh.nodes)), master, corners)
    print(
        f"Verified {len(mesh.nodes)} nodes and {len(mesh.elements)} {resolved_type} elements "
        f"(pbc_tol={tol:.3e}). Wrote {output_path}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="Input Gmsh periodic mesh (UC.msh)")
    parser.add_argument("--output", type=Path, required=True, help="Output Abaqus PBC file (pbc.inp)")
    parser.add_argument(
        "--element-type",
        choices=("C3D4", "C3D8", "C3D8R"),
        default=None,
        help="Optional Abaqus element type check (default: C3D4 for Tet4, C3D8 for Hex8)",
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
        run(args.mesh, args.output, element_type=args.element_type, pbc_tol=args.pbc_tol)
    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
        raise SystemExit(f"01_check_pbc: {exc}") from exc


if __name__ == "__main__":
    main()
