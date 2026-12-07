# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Stage 4: Extract integration-point elastic strain concentration tensors (e_gpt.csv)."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from abq_common import map_odb_response_to_global, read_odb_cases
from mes_common import (
    VOIGT_COMPONENTS,
    compute_integration_volumes,
    read_materials,
    read_mesh,
    write_concentration_csv,
)


def run(
    mesh_path: Path,
    matl_path: Path,
    homo_dir: Path,
    output_path: Path,
    element_type: str | None = None,
    abaqus_cmd: str | None = None,
) -> None:
    """Extract elastic strain concentration E(y) = I + eps_fluc(y) at all integration points."""
    mesh = read_mesh(mesh_path)
    materials = read_materials(matl_path, expected_phases=np.unique(mesh.phases))
    resolved_type = mesh.element_type(element_type)
    fallback_volumes = compute_integration_volumes(mesh, resolved_type)

    # Under uniform thermal eigenstrain -e_k with zero macroscopic strain, the solved
    # periodic strain field equals the fluctuation part of the homogenization problem:
    # E(:, k) = e_k + eps_fluc^(k). Adding np.eye(6) recovers the full concentration tensor.
    concentration = np.empty((*fallback_volumes.shape, 6, 6), dtype=float)
    weights = fallback_volumes
    for comp_idx, comp in enumerate(VOIGT_COMPONENTS):
        print(f"[{comp_idx + 1}/6] Extracting homogenization ODB for component {comp}", flush=True)
        for records in read_odb_cases(homo_dir, f"homo_main_{comp}", ["UNIFORM"], abaqus_cmd=abaqus_cmd):
            strain_global, weights = map_odb_response_to_global(
                records, mesh, materials, fallback_volumes
            )
            concentration[..., comp_idx] = strain_global

    concentration += np.eye(6)
    write_concentration_csv(output_path, mesh, weights, concentration)
    print(f"Wrote integration-point concentration tensors to {output_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="Input Gmsh periodic mesh (UC.msh)")
    parser.add_argument("--matl", type=Path, required=True, help="Input Abaqus material file (MATL.inp)")
    parser.add_argument("--homo-dir", type=Path, required=True, help="Directory containing homo_main_*.odb")
    parser.add_argument("--output", type=Path, required=True, help="Output concentration CSV (e_gpt.csv)")
    parser.add_argument(
        "--element-type",
        choices=("C3D4", "C3D8", "C3D8R"),
        default=None,
        help="Abaqus element type (default: C3D4 for Tet4, C3D8 for Hex8)",
    )
    parser.add_argument(
        "--abaqus",
        default=None,
        help="Abaqus executable, .bat file, or Commands directory (overrides ABAQUS_CMD and PATH)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        run(
            args.mesh,
            args.matl,
            args.homo_dir,
            args.output,
            element_type=args.element_type,
            abaqus_cmd=args.abaqus,
        )
    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"04_extract_homo: {exc}") from exc


if __name__ == "__main__":
    main()
