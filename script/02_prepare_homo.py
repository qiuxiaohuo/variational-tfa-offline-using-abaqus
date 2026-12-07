# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Stage 2: Generate the six Abaqus linear-homogenization input decks."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from abq_common import write_job_decks, write_mesh_inp, write_set_inp
from mes_common import read_materials, read_mesh


def run(
    mesh_path: Path,
    matl_path: Path,
    pbc_path: Path,
    out_dir: Path,
    element_type: str | None = None,
) -> None:
    """Write mesh.inp, phase_set.inp, matl_*.inp, homo_step.inp, and homo_main_*.inp."""
    mesh = read_mesh(mesh_path)
    materials = read_materials(matl_path, expected_phases=np.unique(mesh.phases))
    resolved_type = mesh.element_type(element_type)

    if not pbc_path.is_file():
        raise FileNotFoundError(f"Missing periodic constraint file: {pbc_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    target_pbc = out_dir / "pbc.inp"
    if pbc_path.resolve() != target_pbc.resolve():
        shutil.copyfile(pbc_path, target_pbc)

    write_mesh_inp(
        out_dir / "mesh.inp",
        mesh.nodes,
        mesh.points,
        mesh.elements,
        mesh.nodes[mesh.connectivity],
        resolved_type,
    )
    write_set_inp(out_dir / "phase_set.inp", "Elset", "PHASE", mesh.elements, mesh.phases)
    write_job_decks(
        out_dir,
        prefix="homo",
        materials=materials,
        load_cases=["UNIFORM"],
        shared_includes=("mesh.inp", "phase_set.inp"),
    )
    print(f"Prepared 6 homogenization decks ({resolved_type}) in {out_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="Input Gmsh periodic mesh (UC.msh)")
    parser.add_argument("--matl", type=Path, required=True, help="Input Abaqus material file (MATL.inp)")
    parser.add_argument("--pbc", type=Path, required=True, help="Input periodic constraint file (pbc.inp)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for homogenization decks")
    parser.add_argument(
        "--element-type",
        choices=("C3D4", "C3D8", "C3D8R"),
        default=None,
        help="Abaqus element type (default: C3D4 for Tet4, C3D8 for Hex8)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        run(args.mesh, args.matl, args.pbc, args.out_dir, element_type=args.element_type)
    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
        raise SystemExit(f"02_prepare_homo: {exc}") from exc


if __name__ == "__main__":
    main()
