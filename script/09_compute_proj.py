# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Stage 9: Compute the spectral energy-projection matrix Q (proj.dat)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, eigh, null_space

from mes_common import (
    InfluenceData,
    read_influence_dat,
    read_materials,
    read_partition_settings,
    write_projection_dat,
)


def compute_spectral_projection(
    data: InfluenceData,
    phase_stiffnesses: list[np.ndarray],
    epsilon_tol: float,
    eta_cut: float,
) -> tuple[np.ndarray, int]:
    """Construct the K-orthogonal energy projection matrix Q via Algorithm 1 of the manuscript.

    1. Assemble K = C L (I - P) and the orthogonality constraint matrix S_0 = C [L E, 1].
    2. Find a basis Z_0 for ker(S_0^T) and solve the generalized eigenproblem
       (Z_0^T K Z_0) y_i = lambda_i (Z_0^T C L Z_0) y_i with v_i = Z_0 y_i.
    3. Discard near-zero modes (lambda_i <= epsilon_tol) and retain the smallest rank r
       whose cumulative compatible-energy fraction eta(r) >= eta_cut (expanding to keep
       numerically degenerate eigenvalues together).
    4. Assemble Q = sum_{i=1}^r (1 / lambda_i) v_i (v_i^T K).

    Returns:
        (Q_blocks, rank) where Q_blocks has shape (N_ptn, N_ptn, 6, 6).
    """
    n_ptn = len(data.phase)
    size = 6 * n_ptn

    # Flatten P_{rs} to (6*N_ptn, 6*N_ptn) and assemble block-diagonal C*L.
    p_mat = data.influence.transpose(0, 2, 1, 3).reshape(size, size)
    cl_mat = block_diag(
        *(c_r * phase_stiffnesses[phase_idx - 1] for c_r, phase_idx in zip(data.fraction, data.phase))
    )

    # Residual elastic energy operator K = C L (I - P), symmetrized to remove ODB rounding noise.
    k_mat = cl_mat @ (np.eye(size) - p_mat)
    k_mat = 0.5 * (k_mat + k_mat.T)

    q_mat = np.zeros_like(k_mat)
    rank = 0

    if eta_cut > 0.0:
        # Orthogonality constraints S_0^T v = 0 enforce both elastic orthogonality
        # (E^T L C v = 0) and zero macroscopic average (1^T C v = 0).
        vol_weights = np.kron(data.fraction[:, None], np.eye(6))
        s0_t = np.hstack((cl_mat @ data.concentration.reshape(size, 6), vol_weights)).T
        s0_t /= np.linalg.norm(s0_t, axis=1, keepdims=True)
        z0 = null_space(s0_t, rcond=1e-10)

        if z0.shape[1] > 0:
            eigvals, eigvecs = eigh(z0.T @ k_mat @ z0, z0.T @ cl_mat @ z0)
            if eigvals[0] < -1e-6 or eigvals[-1] > 1.0 + 1e-6:
                raise ValueError(
                    f"Generalized eigenvalues [{eigvals[0]:.3e}, {eigvals[-1]:.3e}] lie outside [0, 1]."
                )

            # Filter out impotent / near-kernel modes (lambda <= epsilon_tol).
            positive = eigvals > epsilon_tol
            eigvals = np.minimum(eigvals[positive], 1.0)
            eigvecs = eigvecs[:, positive]

            # Compatible energy fraction rho_i = 1 - lambda_i for each retained mode.
            rho = np.maximum(0.0, 1.0 - eigvals)
            if eta_cut == 1.0:
                rank = len(eigvals)
            elif rho.sum() > 1e-10:
                cumulative = np.cumsum(rho) / rho.sum()
                rank = int(np.searchsorted(cumulative, eta_cut)) + 1
                # Include any numerically degenerate modes sharing the cutoff eigenvalue (< 1).
                last_eig = eigvals[rank - 1]
                if last_eig < 1.0 - 1e-6:
                    rank = int(np.searchsorted(eigvals, min(last_eig + 1e-6, 1.0 - 1e-6), side="right"))

            if rank > 0:
                modes = z0 @ eigvecs[:, :rank]
                q_mat = (modes / eigvals[:rank]) @ (modes.T @ k_mat)

    q_blocks = q_mat.reshape(n_ptn, 6, n_ptn, 6).transpose(0, 2, 1, 3)
    return q_blocks, rank


def run(matl_path: Path, ptn_path: Path, infl_path: Path, output_path: Path) -> None:
    """Compute the projection matrix Q from infl.dat, MATL.inp, and PTN.json."""
    data, num_phases = read_influence_dat(infl_path)
    materials = read_materials(matl_path)
    settings = read_partition_settings(ptn_path)

    expected_counts = [settings.partitions[tag] for tag in materials]
    actual_counts = np.bincount(data.phase, minlength=num_phases + 1)[1:].tolist()
    if (
        len(materials) != num_phases
        or set(settings.partitions) != set(materials)
        or actual_counts != expected_counts
    ):
        raise ValueError("PTN.json, MATL.inp, and infl.dat describe inconsistent phase partitions.")

    stiffnesses = [mat.stiffness for mat in materials.values()]
    projection, rank = compute_spectral_projection(
        data, stiffnesses, settings.epsilon_tol, settings.eta_cut
    )
    write_projection_dat(output_path, projection)
    print(f"Retained {rank} spectral projection mode(s) -> {output_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matl", type=Path, required=True, help="Input Abaqus material file (MATL.inp)")
    parser.add_argument("--ptn", type=Path, required=True, help="Input partition/projection settings (PTN.json)")
    parser.add_argument("--infl", type=Path, required=True, help="Input influence tensor file (infl.dat)")
    parser.add_argument("--output", type=Path, required=True, help="Output projection matrix file (proj.dat)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        run(args.matl, args.ptn, args.infl, args.output)
    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
        raise SystemExit(f"09_compute_proj: {exc}") from exc


if __name__ == "__main__":
    main()
