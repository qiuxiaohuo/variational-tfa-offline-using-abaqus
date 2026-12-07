# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Offline unit and integration tests for the nine-stage workflow (no Abaqus required)."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.linalg import block_diag

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = REPO_ROOT / "script"
EXAMPLE_DIR = REPO_ROOT / "examples" / "laminate_hex8"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import abq_common  # noqa: E402
import mes_common  # noqa: E402


def _load_stage(filename: str):
    """Dynamically import a numbered stage script from script/."""
    spec = importlib.util.spec_from_file_location(filename[:-3], SCRIPT_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage01 = _load_stage("01_check_pbc.py")
stage02 = _load_stage("02_prepare_homo.py")
stage04 = _load_stage("04_extract_homo.py")
stage05 = _load_stage("05_partition.py")
stage06 = _load_stage("06_prepare_infl.py")
stage08 = _load_stage("08_extract_infl.py")
stage09 = _load_stage("09_compute_proj.py")
run_offline = _load_stage("run_offline.py")


def _make_odb_records(
    mesh: mes_common.Mesh,
    materials: dict[int, mes_common.Material],
    volumes: np.ndarray,
    global_strain: np.ndarray,
) -> np.ndarray:
    """Create synthetic ODB records with strains rotated into local material coordinates."""
    n_elem, n_ip = volumes.shape
    local_strain = global_strain.copy()
    for phase_tag, mat in materials.items():
        mask = mesh.phases == phase_tag
        # Rotate global engineering strain into local material frame (inverse of map_odb_response_to_global).
        local_strain[mask] = local_strain[mask] @ mes_common.strain_rotation_matrix(mat.axes.T).T

    records = np.empty(n_elem * n_ip, dtype=abq_common.ODB_RECORD_DTYPE)
    records["element"] = np.repeat(mesh.elements, n_ip)
    records["point"] = np.tile(np.arange(1, n_ip + 1), n_elem)
    records["weight"] = volumes.ravel()
    records["strain"] = local_strain.reshape(-1, 6)
    return records


class TestOfflineWorkflow(unittest.TestCase):
    """End-to-end offline tests using examples/laminate_hex8 and mocked ODB responses."""

    def test_stage01_and_stage02_laminate(self) -> None:
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            pbc_path = work / "pbc.inp"
            homo_dir = work / "homo"

            stage01.run(EXAMPLE_DIR / "UC.msh", pbc_path)
            self.assertTrue(pbc_path.is_file())
            pbc_text = pbc_path.read_text()
            self.assertIn("*Equation", pbc_text)
            self.assertIn("*Boundary", pbc_text)
            # Exactly 8 corner nodes pinned.
            boundary_lines = [
                line.strip()
                for line in pbc_text.split("*Boundary", 1)[1].splitlines()
                if line.strip()
            ]
            self.assertEqual(len(boundary_lines), 8)

            stage02.run(EXAMPLE_DIR / "UC.msh", EXAMPLE_DIR / "MATL.inp", pbc_path, homo_dir)
            for comp in mes_common.VOIGT_COMPONENTS:
                self.assertTrue((homo_dir / f"homo_main_{comp}.inp").is_file())
                self.assertTrue((homo_dir / f"matl_{comp}.inp").is_file())
            self.assertTrue((homo_dir / "mesh.inp").is_file())
            self.assertTrue((homo_dir / "phase_set.inp").is_file())
            self.assertTrue((homo_dir / "homo_step.inp").is_file())

    def test_mocked_stages_04_05_06_08_09(self) -> None:
        mesh = mes_common.read_mesh(EXAMPLE_DIR / "UC.msh")
        materials = mes_common.read_materials(EXAMPLE_DIR / "MATL.inp", expected_phases=np.unique(mesh.phases))
        volumes = mes_common.compute_integration_volumes(mesh, "C3D8")
        n_elem, n_ip = volumes.shape

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            e_gpt_path = work / "e_gpt.csv"
            ptn_idx_path = work / "ptn_idx.csv"
            infl_dir = work / "infl"
            infl_path = work / "infl.dat"
            proj_path = work / "proj.dat"

            # Mock Stage 4: zero fluctuation => E(y) = I_6 everywhere.
            def fake_homo_odb(job_dir, job_name, case_names, abaqus_cmd="abaqus"):
                zeros = np.zeros((n_elem, n_ip, 6), dtype=float)
                yield _make_odb_records(mesh, materials, volumes, zeros)

            with patch.object(stage04, "read_odb_cases", side_effect=fake_homo_odb):
                stage04.run(
                    EXAMPLE_DIR / "UC.msh",
                    EXAMPLE_DIR / "MATL.inp",
                    work / "homo",
                    e_gpt_path,
                )

            elem_ids, elem_phases, elem_vol, features = mes_common.read_element_concentration_csv(e_gpt_path)
            self.assertEqual(len(elem_ids), n_elem)
            self.assertTrue(np.allclose(elem_vol, 0.125))
            expected_eye = np.eye(6).ravel(order="F")
            self.assertTrue(np.allclose(features, expected_eye[None, :]))

            # Stage 5: 1 partition per phase (2 partitions total).
            stage05.run(e_gpt_path, EXAMPLE_DIR / "PTN.json", ptn_idx_path)
            partitions, ptn_phases = mes_common.read_partition_csv(ptn_idx_path, mesh)
            self.assertEqual(len(ptn_phases), 2)
            self.assertTrue(np.array_equal(np.unique(partitions), [1, 2]))

            # Stage 6: split partition nodes and generate 6 influence decks.
            stage06.run(EXAMPLE_DIR / "UC.msh", EXAMPLE_DIR / "MATL.inp", ptn_idx_path, infl_dir)
            ptn_set_path = infl_dir / "ptn_set.inp"
            self.assertTrue(ptn_set_path.is_file())
            self.assertFalse((infl_dir / "ptn_nodes.inp").exists())
            ptn_set_text = ptn_set_path.read_text()
            self.assertIn("*Elset, Elset=PTN_1", ptn_set_text)
            self.assertIn("*Nset, Nset=PTN_NODES_1", ptn_set_text)
            self.assertTrue((infl_dir / "infl_step.inp").is_file())
            step_text = (infl_dir / "infl_step.inp").read_text()
            self.assertIn("*Load Case, name=SOURCE_1", step_text)
            self.assertIn("*Load Case, name=SOURCE_2", step_text)

            # Mock Stage 8: zero eigenstrain response => P_{rs} = 0.
            def fake_infl_odb(job_dir, job_name, case_names, abaqus_cmd="abaqus"):
                zeros = np.zeros((n_elem, n_ip, 6), dtype=float)
                for _ in case_names:
                    yield _make_odb_records(mesh, materials, volumes, zeros)

            with patch.object(stage08, "read_odb_cases", side_effect=fake_infl_odb):
                stage08.run(
                    EXAMPLE_DIR / "UC.msh",
                    EXAMPLE_DIR / "MATL.inp",
                    ptn_idx_path,
                    e_gpt_path,
                    infl_dir,
                    infl_path,
                )

            data, num_phases = mes_common.read_influence_dat(infl_path)
            self.assertEqual(num_phases, 2)
            self.assertEqual(data.influence.shape, (2, 2, 6, 6))
            self.assertTrue(np.allclose(data.fraction, [0.5, 0.5]))

            # Stage 9: for 2 partitions (12 DOFs = 2*6 constraints), ker(S_0^T) is trivial => Q = 0.
            stage09.run(EXAMPLE_DIR / "MATL.inp", EXAMPLE_DIR / "PTN.json", infl_path, proj_path)
            self.assertTrue(proj_path.is_file())
            self.assertIn("*Q_nn", proj_path.read_text())

    def test_spectral_projection_identities_nontrivial(self) -> None:
        """Verify Q^2 = Q, K Q = Q^T K, and S_0^T Q = 0 on a 4-partition synthetic system."""
        # Two isotropic phases, 2 partitions per phase (4 partitions => 24 DOFs, 12 constraints).
        l1 = mes_common._build_local_stiffness("ISOTROPIC", ["1000., 0.25"])
        l2 = mes_common._build_local_stiffness("ISOTROPIC", ["3000., 0.25"])
        phase_stiffnesses = [l1, l2]

        phase = np.array([1, 1, 2, 2], dtype=int)
        fraction = np.array([0.25, 0.25, 0.25, 0.25], dtype=float)
        # Uniform elastic concentration E_r = I_6 (exact for Voigt bound, valid for testing).
        concentration = np.repeat(np.eye(6)[None, :, :], 4, axis=0)
        stiffness_bar = 0.5 * (l1 + l2)

        # Build a physically valid symmetric positive-semidefinite K = C L (I - P)
        # with eigenvalues in (0, 1) on ker(S_0^T) by setting P = 0.4 * I_24 - rank-12 projection.
        size = 24
        cl = block_diag(*(c * phase_stiffnesses[p - 1] for c, p in zip(fraction, phase)))
        cl_inv = np.linalg.inv(cl)

        # Construct a self-adjoint P with C L P symmetric and 0 <= C L P <= C L.
        rng = np.random.default_rng(42)
        a_mat = rng.normal(size=(size, 6))
        a_mat = a_mat / np.linalg.norm(a_mat, axis=0, keepdims=True)
        # Eigenvalues of cl^{-1/2} (C L P) cl^{-1/2} in [0, 0.6].
        clp = 0.3 * cl @ a_mat @ a_mat.T @ cl / (np.linalg.norm(cl) + 1.0)
        p_mat = cl_inv @ clp
        p_blocks = p_mat.reshape(4, 6, 4, 6).transpose(0, 2, 1, 3)

        data = mes_common.InfluenceData(phase, fraction, stiffness_bar, concentration, p_blocks)
        q_blocks, rank = stage09.compute_spectral_projection(
            data, phase_stiffnesses, epsilon_tol=1e-10, eta_cut=0.95
        )
        self.assertGreater(rank, 0)

        q_mat = q_blocks.transpose(0, 2, 1, 3).reshape(size, size)
        k_mat = cl @ (np.eye(size) - p_mat)
        k_mat = 0.5 * (k_mat + k_mat.T)
        vol_weights = np.kron(fraction[:, None], np.eye(6))
        s0_t = np.hstack((cl @ concentration.reshape(size, 6), vol_weights)).T

        # Verify fundamental variational projection identities:
        # 1. Idempotency: Q^2 = Q
        self.assertTrue(np.allclose(q_mat @ q_mat, q_mat, atol=1e-10))
        # 2. K-symmetry: K Q = Q^T K
        self.assertTrue(np.allclose(k_mat @ q_mat, q_mat.T @ k_mat, atol=1e-10))
        # 3. Orthogonality to elastic & uniform modes: S_0^T Q = 0
        self.assertTrue(np.allclose(s0_t @ q_mat, 0.0, atol=1e-10))

    def test_run_offline_command_wiring(self) -> None:
        case_dir = Path("/case")
        work_dir = Path("/work")
        cmds = run_offline.build_stage_commands(
            script_dir=SCRIPT_DIR,
            case_dir=case_dir,
            work_dir=work_dir,
            element_type="C3D8R",
            pbc_tol=1e-5,
            abaqus_cmd="/custom/abaqus",
        )
        self.assertEqual(len(cmds), 9)
        self.assertEqual(cmds[0][0], "01_check_pbc.py")
        self.assertIn(str(work_dir / "pbc.inp"), cmds[0][1])
        self.assertIn("C3D8R", cmds[1][1])
        self.assertIn("/custom/abaqus", cmds[2][1])
        self.assertEqual(cmds[-1][0], "09_compute_proj.py")
        self.assertIn(str(work_dir / "proj.dat"), cmds[-1][1])

    def test_find_abaqus_executable_resolution(self) -> None:
        """Verify CLI > ABAQUS_CMD > PATH priority and file/directory/Windows .bat resolution."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            posix_dir = root / "posix_cmd"
            posix_dir.mkdir()
            posix_bin = posix_dir / "abaqus"
            posix_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            win_dir = root / "win_cmd"
            win_dir.mkdir()
            win_bat = win_dir / "abaqus.bat"
            win_bat.write_text("@echo off\n", encoding="utf-8")
            win_ver = win_dir / "abq2022.bat"
            win_ver.write_text("@echo off\n", encoding="utf-8")

            # 1. Explicit file path works directly.
            self.assertEqual(abq_common.find_abaqus_executable(win_ver), str(win_ver.resolve()))

            # 2. POSIX directory resolves to <dir>/abaqus.
            with patch.object(abq_common, "_is_windows", return_value=False):
                self.assertEqual(abq_common.find_abaqus_executable(posix_dir), str(posix_bin.resolve()))

            # 3. Windows directory resolves to <dir>/abaqus.bat, and extensionless path resolves to .bat.
            with patch.object(abq_common, "_is_windows", return_value=True):
                self.assertEqual(abq_common.find_abaqus_executable(win_dir), str(win_bat.resolve()))
                self.assertEqual(
                    abq_common.find_abaqus_executable(win_dir / "abaqus"),
                    str(win_bat.resolve()),
                )

                # Directory with only versioned launcher (no abaqus.bat) raises clear error.
                ver_only_dir = root / "ver_only"
                ver_only_dir.mkdir()
                (ver_only_dir / "abq2022.bat").write_text("@echo off\n", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "abq2022.bat"):
                    abq_common.find_abaqus_executable(ver_only_dir)

            # 4. Environment variable ABAQUS_CMD is used when CLI arg is None, and CLI overrides env var.
            with patch.dict(os.environ, {abq_common.ABAQUS_ENV_VAR: str(posix_bin)}, clear=False):
                self.assertEqual(abq_common.find_abaqus_executable(None), str(posix_bin.resolve()))
                self.assertEqual(abq_common.find_abaqus_executable(win_ver), str(win_ver.resolve()))

            # 5. Missing executable raises an actionable error mentioning ABAQUS_CMD and --abaqus.
            with patch.dict(os.environ, {abq_common.ABAQUS_ENV_VAR: ""}, clear=False):
                with patch.object(abq_common.shutil, "which", return_value=None):
                    with self.assertRaisesRegex(RuntimeError, "ABAQUS_CMD"):
                        abq_common.find_abaqus_executable(None)


if __name__ == "__main__":
    unittest.main()
