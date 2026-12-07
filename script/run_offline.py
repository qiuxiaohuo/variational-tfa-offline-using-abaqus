# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Run the complete nine-stage offline workflow using convention-over-configuration."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def check_environment(abaqus_cmd: str | None = None) -> str:
    """Verify Python dependencies (numpy, scipy, gmsh) and Abaqus ODB Python access."""
    print("Checking Python dependencies (numpy, scipy, gmsh) and Abaqus ODB Python...", flush=True)
    for pkg in ("numpy", "scipy", "gmsh"):
        try:
            importlib.import_module(pkg)
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Required Python package {pkg!r} could not be imported.") from exc

    from abq_common import find_abaqus_executable

    exe = find_abaqus_executable(abaqus_cmd)
    print(f"Using Abaqus executable: {exe}", flush=True)

    with TemporaryDirectory(prefix="offline-preflight-") as tmp_dir:
        subprocess.run([exe, "python", "-c", "import odbAccess"], cwd=tmp_dir, check=True)
    return exe


def build_stage_commands(
    script_dir: Path,
    case_dir: Path,
    work_dir: Path,
    element_type: str | None = None,
    pbc_tol: float | None = None,
    abaqus_cmd: str | None = None,
) -> list[tuple[str, list[str]]]:
    """Assemble explicit CLI invocations for all nine stages from conventional paths."""
    # User-defined inputs (uppercase filenames) inside case_dir.
    mesh = case_dir / "UC.msh"
    matl = case_dir / "MATL.inp"
    ptn = case_dir / "PTN.json"

    # Program-generated outputs (lowercase filenames) inside work_dir.
    pbc = work_dir / "pbc.inp"
    homo_dir = work_dir / "homo"
    e_gpt = work_dir / "e_gpt.csv"
    ptn_idx = work_dir / "ptn_idx.csv"
    infl_dir = work_dir / "infl"
    infl = work_dir / "infl.dat"
    proj = work_dir / "proj.dat"

    elem_opt = ["--element-type", element_type] if element_type is not None else []
    tol_opt = ["--pbc-tol", str(pbc_tol)] if pbc_tol is not None else []
    abq_opt = ["--abaqus", str(abaqus_cmd)] if abaqus_cmd is not None else []

    def cmd(script_name: str, *flags: str) -> tuple[str, list[str]]:
        return script_name, [sys.executable, str(script_dir / script_name), *flags]

    return [
        cmd("01_check_pbc.py", "--mesh", str(mesh), "--output", str(pbc), *elem_opt, *tol_opt),
        cmd(
            "02_prepare_homo.py",
            "--mesh", str(mesh),
            "--matl", str(matl),
            "--pbc", str(pbc),
            "--out-dir", str(homo_dir),
            *elem_opt,
        ),
        cmd("03_run_homo.py", "--homo-dir", str(homo_dir), *abq_opt),
        cmd(
            "04_extract_homo.py",
            "--mesh", str(mesh),
            "--matl", str(matl),
            "--homo-dir", str(homo_dir),
            "--output", str(e_gpt),
            *elem_opt,
            *abq_opt,
        ),
        cmd("05_partition.py", "--e-gpt", str(e_gpt), "--ptn", str(ptn), "--output", str(ptn_idx)),
        cmd(
            "06_prepare_infl.py",
            "--mesh", str(mesh),
            "--matl", str(matl),
            "--ptn-idx", str(ptn_idx),
            "--out-dir", str(infl_dir),
            *elem_opt,
            *tol_opt,
        ),
        cmd("07_run_infl.py", "--infl-dir", str(infl_dir), *abq_opt),
        cmd(
            "08_extract_infl.py",
            "--mesh", str(mesh),
            "--matl", str(matl),
            "--ptn-idx", str(ptn_idx),
            "--e-gpt", str(e_gpt),
            "--infl-dir", str(infl_dir),
            "--output", str(infl),
            *elem_opt,
            *abq_opt,
        ),
        cmd(
            "09_compute_proj.py",
            "--matl", str(matl),
            "--ptn", str(ptn),
            "--infl", str(infl),
            "--output", str(proj),
        ),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case_dir",
        nargs="?",
        type=Path,
        default=Path.cwd(),
        help="Directory containing UC.msh, MATL.inp, and PTN.json (default: current directory)",
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=None,
        help="Output work directory (default: same as case_dir)",
    )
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
    parser.add_argument(
        "--abaqus",
        default=None,
        help="Abaqus executable, .bat file, or Commands directory (overrides ABAQUS_CMD and PATH)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    case_dir = args.case_dir.resolve()
    work_dir = args.work.resolve() if args.work is not None else case_dir
    script_dir = Path(__file__).resolve().parent

    try:
        resolved_abaqus = check_environment(abaqus_cmd=args.abaqus)
        work_dir.mkdir(parents=True, exist_ok=True)
        stages = build_stage_commands(
            script_dir=script_dir,
            case_dir=case_dir,
            work_dir=work_dir,
            element_type=args.element_type,
            pbc_tol=args.pbc_tol,
            abaqus_cmd=resolved_abaqus,
        )
        for index, (name, command) in enumerate(stages, 1):
            print(f"\n=== Stage {index}/{len(stages)}: {name} ===", flush=True)
            result = subprocess.run(command)
            if result.returncode != 0:
                raise RuntimeError(f"Stage {index} ({name}) exited with status {result.returncode}.")
        print(f"\nOffline workflow completed successfully. Results written to {work_dir}", flush=True)
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"run_offline: {exc}") from exc


if __name__ == "__main__":
    main()
