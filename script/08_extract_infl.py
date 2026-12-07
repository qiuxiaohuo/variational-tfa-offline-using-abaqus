# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Stage 8: Average partition influence tensors from ODBs and write infl.dat."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from abq_common import map_odb_response_to_global, read_odb_cases, source_load_case_names
from mes_common import (
    CONCENTRATION_COLUMNS,
    InfluenceData,
    VOIGT_COMPONENTS,
    compute_integration_volumes,
    read_element_concentration_csv,
    read_materials,
    read_mesh,
    read_partition_csv,
    write_influence_dat,
)


def run(
    mesh_path: Path,
    matl_path: Path,
    ptn_idx_path: Path,
    e_gpt_path: Path,
    infl_dir: Path,
    output_path: Path,
    element_type: str | None = None,
    abaqus_cmd: str | None = None,
) -> None:
    """Assemble partition-averaged E_r, homogenized L_bar, and influence tensors P_{rs}."""
    mesh = read_mesh(mesh_path)
    materials = read_materials(matl_path, expected_phases=np.unique(mesh.phases))
    resolved_type = mesh.element_type(element_type)
    fallback_volumes = compute_integration_volumes(mesh, resolved_type)

    partitions, ptn_phase_tags = read_partition_csv(ptn_idx_path, mesh)
    block_idx = partitions - 1
    n_ptn = len(ptn_phase_tags)
    case_names = source_load_case_names(n_ptn)

    # Volume-average element elastic concentration tensors onto each partition.
    elem_ids, elem_phases, elem_vol, elem_features = read_element_concentration_csv(e_gpt_path)
    if not np.array_equal(elem_ids, mesh.elements) or not np.array_equal(elem_phases, mesh.phases):
        raise ValueError(f"Element labels or phases in {e_gpt_path} do not match {mesh_path}.")

    ptn_vol = np.bincount(block_idx, weights=elem_vol)
    ptn_features = np.zeros((n_ptn, len(CONCENTRATION_COLUMNS)), dtype=float)
    np.add.at(ptn_features, block_idx, elem_vol[:, None] * elem_features)
    # Reshape column-major 36-vectors back to (n_ptn, 6, 6).
    concentration = (ptn_features / ptn_vol[:, None]).reshape(n_ptn, 6, 6).transpose(0, 2, 1)

    fractions = ptn_vol / ptn_vol.sum()
    homogenized_stiffness = sum(
        c_r * (materials[tag].stiffness @ e_r)
        for c_r, tag, e_r in zip(fractions, ptn_phase_tags, concentration)
    )

    # Extract and volume-average partition strain responses P_{rs} for each unit eigenstrain component.
    influence = np.empty((n_ptn, n_ptn, 6, 6), dtype=float)
    for comp_idx, comp in enumerate(VOIGT_COMPONENTS):
        print(f"[{comp_idx + 1}/6] Extracting {n_ptn} influence load cases for component {comp}", flush=True)
        for source_idx, records in enumerate(
            read_odb_cases(infl_dir, f"infl_main_{comp}", case_names, abaqus_cmd=abaqus_cmd)
        ):
            strain_global, weights = map_odb_response_to_global(
                records, mesh, materials, fallback_volumes
            )
            response_sum = np.zeros((n_ptn, 6), dtype=float)
            np.add.at(response_sum, block_idx, np.einsum("ei,eij->ej", weights, strain_global))
            ptn_weight = np.bincount(block_idx, weights=weights.sum(axis=1))
            influence[:, source_idx, :, comp_idx] = response_sum / ptn_weight[:, None]

    # Map sorted Gmsh physical phase tags to 1-based sequential phase indices for infl.dat.
    sorted_phase_tags = list(materials)
    sequential_phase = np.searchsorted(sorted_phase_tags, ptn_phase_tags) + 1

    data = InfluenceData(
        phase=sequential_phase,
        fraction=fractions,
        stiffness=homogenized_stiffness,
        concentration=concentration,
        influence=influence,
    )
    write_influence_dat(output_path, data, num_phases=len(materials))
    print(f"Wrote {n_ptn}-partition influence tensors to {output_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="Input Gmsh periodic mesh (UC.msh)")
    parser.add_argument("--matl", type=Path, required=True, help="Input Abaqus material file (MATL.inp)")
    parser.add_argument("--ptn-idx", type=Path, required=True, help="Input partition CSV (ptn_idx.csv)")
    parser.add_argument("--e-gpt", type=Path, required=True, help="Input concentration CSV (e_gpt.csv)")
    parser.add_argument("--infl-dir", type=Path, required=True, help="Directory containing infl_main_*.odb")
    parser.add_argument("--output", type=Path, required=True, help="Output influence tensor file (infl.dat)")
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
            args.ptn_idx,
            args.e_gpt,
            args.infl_dir,
            args.output,
            element_type=args.element_type,
            abaqus_cmd=args.abaqus,
        )
    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"08_extract_infl: {exc}") from exc


if __name__ == "__main__":
    main()
