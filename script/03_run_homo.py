# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Stage 3: Run the six linear-homogenization jobs in Abaqus/Standard."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from abq_common import run_abaqus_jobs


def run(homo_dir: Path, abaqus_cmd: str | None = None) -> None:
    """Execute homo_main_{11,22,33,23,13,12}.inp in Abaqus/Standard."""
    run_abaqus_jobs(homo_dir, prefix="homo", abaqus_cmd=abaqus_cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--homo-dir", type=Path, required=True, help="Directory containing homo_main_*.inp")
    parser.add_argument(
        "--abaqus",
        default=None,
        help="Abaqus executable, .bat file, or Commands directory (overrides ABAQUS_CMD and PATH)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        run(args.homo_dir, abaqus_cmd=args.abaqus)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"03_run_homo: {exc}") from exc


if __name__ == "__main__":
    main()
