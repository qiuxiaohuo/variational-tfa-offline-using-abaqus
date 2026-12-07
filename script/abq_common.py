# Copyright (c) 2026, Junsong Qiu, Ph.D. Candidate
#     Department of Scientific Computations and Engineering Intelligence (SCEI),
#     School of Mechanics and Engineering Science (SMES),
#     Peking University
# All rights reserved.
# Author: Junsong Qiu
# Date: 2026-12-06
# SPDX-License-Identifier: MIT

"""Abaqus input-deck writers, job runner, and ODB field extraction utilities."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, Iterator

import numpy as np

from mes_common import (
    Material,
    Mesh,
    VOIGT_COMPONENTS,
    VOIGT_TO_ABAQUS,
    strain_rotation_matrix,
    strain_tensor_to_vector,
    strain_vector_to_tensor,
)


# Environment variable consulted when --abaqus is not explicitly passed on the CLI.
ABAQUS_ENV_VAR = "ABAQUS_CMD"


# Binary record layout written by the Abaqus-Python ODB reader:
# (element_label: int32, integration_point: int32, ivol: float64, E[6]: float64).
ODB_RECORD_DTYPE = np.dtype(
    [("element", "<i4"), ("point", "<i4"), ("weight", "<f8"), ("strain", "<f8", (6,))]
)

# Standalone ODB reader executed under Abaqus's bundled Python interpreter
# (`abaqus python`). Kept strictly compatible with both Python 2.7 and 3.x.
_ODB_READER_SCRIPT = r'''
import json
import struct
import sys

from abaqusConstants import DOUBLE_PRECISION, INTEGRATION_POINT
from odbAccess import openOdb


def _field_values(value):
    return value.dataDouble if value.precision == DOUBLE_PRECISION else value.data


def export_odb_fields(odb_path, out_path, expected_cases):
    record = struct.Struct("<iid6d")
    odb = openOdb(odb_path, readOnly=True)
    try:
        step = odb.steps["OFFLINE"]
        frames = {}
        for frame in step.frames:
            if frame.incrementNumber == 0 or "E" not in frame.fieldOutputs:
                continue
            case_name = frame.loadCase.name if frame.loadCase is not None else "UNIFORM"
            if case_name in frames:
                raise ValueError("Duplicate result frame for load case: " + case_name)
            frames[case_name] = frame

        if set(frames) != set(expected_cases):
            raise ValueError(
                "Expected load cases {0}, found {1}".format(expected_cases, sorted(frames))
            )

        with open(out_path, "wb") as stream:
            for case_name in expected_cases:
                outputs = frames[case_name].fieldOutputs
                strain_field = outputs["E"].getSubset(position=INTEGRATION_POINT)
                labels = list(strain_field.componentLabels)
                # Reorder from Abaqus component order to VOIGT_COMPONENTS (11,22,33,23,13,12).
                voigt_order = [labels.index("E" + c) for c in ("11", "22", "33", "23", "13", "12")]

                ivol_map = {}
                if "IVOL" in outputs:
                    for item in outputs["IVOL"].getSubset(position=INTEGRATION_POINT).values:
                        ivol_map[(item.elementLabel, item.integrationPoint)] = _field_values(item)

                values = strain_field.values
                header = json.dumps([case_name, len(values)]) + "\n"
                stream.write(header.encode("ascii"))
                for item in values:
                    key = (item.elementLabel, item.integrationPoint)
                    eps = _field_values(item)
                    stream.write(
                        record.pack(
                            key[0],
                            key[1],
                            ivol_map.get(key, 0.0),
                            *[eps[idx] for idx in voigt_order]
                        )
                    )
    finally:
        odb.close()


if __name__ == "__main__":
    export_odb_fields(sys.argv[1], sys.argv[2], sys.argv[3:])
'''


# ---------------------------------------------------------------------------
# Abaqus input-deck writers (.inp)
# ---------------------------------------------------------------------------

def write_pbc_inp(
    path: Path,
    node_labels: np.ndarray,
    original_indices: np.ndarray,
    master: np.ndarray,
    corners: np.ndarray,
) -> None:
    """Write periodic and coincident displacement constraints to an Abaqus .inp file.

    All nodes mapping to the same periodic master (including duplicated nodes on
    partition interfaces) are tied directly to a single representative node via
    non-chained *Equation cards. All 8 cuboid corner nodes are pinned via *Boundary
    to eliminate rigid-body translation and enforce zero macroscopic fluctuation.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_corner = np.isin(original_indices, corners)
    _, first_idx, inverse = np.unique(
        master[original_indices], return_index=True, return_inverse=True
    )
    representatives = node_labels[first_idx[inverse]]

    with path.open("w", encoding="utf-8") as stream:
        for label, rep, pinned in zip(node_labels, representatives, is_corner):
            if not pinned and label != rep:
                for dof in (1, 2, 3):
                    stream.write(f"*Equation\n2\n{label}, {dof}, 1., {rep}, {dof}, -1.\n")
        stream.write("*Boundary\n")
        for label in node_labels[is_corner]:
            stream.write(f"{label}, 1, 3\n")


def write_mesh_inp(
    path: Path,
    node_labels: np.ndarray,
    points: np.ndarray,
    elements: np.ndarray,
    connectivity_labels: np.ndarray,
    element_type: str,
) -> None:
    """Write *Node and *Element definitions to mesh.inp."""
    path = Path(path)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("*Node, nset=UC_NODES\n")
        for label, xyz in zip(node_labels, points):
            coords_str = ", ".join(f"{val:.17g}" for val in xyz)
            stream.write(f"{label}, {coords_str}\n")
        stream.write(f"*Element, type={element_type}, elset=UC_ELEMENTS\n")
        for label, elem_nodes in zip(elements, connectivity_labels):
            nodes_str = ", ".join(str(int(n)) for n in elem_nodes)
            stream.write(f"{label}, {nodes_str}\n")


def write_set_inp(
    path: Path,
    keyword: str,
    prefix: str,
    labels: np.ndarray,
    groups: np.ndarray,
    append: bool = False,
) -> None:
    """Write grouped *Elset or *Nset definitions (12 labels per line)."""
    path = Path(path)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as stream:
        for group_id in np.unique(groups):
            stream.write(f"*{keyword}, {keyword}={prefix}_{group_id}\n")
            members = labels[groups == group_id]
            for start in range(0, len(members), 12):
                line = ", ".join(str(int(x)) for x in members[start : start + 12])
                stream.write(f"{line}\n")


def write_materials_inp(
    path: Path,
    materials: dict[int, Material],
    component_idx: int,
) -> None:
    """Write phase materials with anisotropic thermal expansion for unit eigenstrain component.

    Each unit global eigenstrain component e_k (k in 0..5) is rotated into each phase's
    local material coordinate system and prescribed via *Expansion, type=ANISO so that a
    unit temperature change induces the exact global eigenstrain e_k in Abaqus.
    """
    path = Path(path)
    unit_global_strain = strain_vector_to_tensor(np.eye(6)[component_idx])

    with path.open("w", encoding="utf-8") as stream:
        for phase_tag, mat in materials.items():
            local_strain = mat.axes.T @ unit_global_strain @ mat.axes
            alpha_abaqus = strain_tensor_to_vector(local_strain)[VOIGT_TO_ABAQUS]
            axis_a, axis_b = mat.axes[:, :2].T

            stream.write(f"*Orientation, name=UC_ORI_{phase_tag}, system=RECTANGULAR\n")
            stream.write(", ".join(f"{v:.17g}" for v in (*axis_a, *axis_b)) + "\n")
            stream.write("1, 0.\n")
            stream.write(f"*Material, name=UC_MATL_{phase_tag}\n")
            stream.write(f"*Elastic, type={mat.kind}\n")
            stream.write("\n".join(mat.data_lines) + "\n")
            stream.write("*Expansion, type=ANISO\n")
            stream.write(", ".join(f"{v:.17g}" for v in alpha_abaqus) + "\n")
            stream.write(
                f"*Solid Section, elset=PHASE_{phase_tag}, "
                f"material=UC_MATL_{phase_tag}, orientation=UC_ORI_{phase_tag}\n,\n"
            )


def write_step_inp(path: Path, load_cases: list[str]) -> None:
    """Write the linear-perturbation *Step card for homogenization or influence jobs.

    - Homogenization (`load_cases == ["UNIFORM"]`): applies uniform dT = -1 on UC_NODES,
      inducing thermal eigenstrain -e_k under zero macroscopic strain; adding the identity
      tensor afterwards yields the elastic strain concentration tensor E(y).
    - Influence tensors (`load_cases == ["SOURCE_1", ...]`): applies dT = +1 on each
      partition's split node set PTN_NODES_s inside a separate *Load Case so that a single
      stiffness factorization solves all N_ptn source partitions.
    """
    path = Path(path)
    with path.open("w", encoding="utf-8") as stream:
        stream.write("*Step, name=OFFLINE, perturbation\n")
        stream.write("*Static\n")
        stream.write("*Output, field\n")
        stream.write("*Node Output\nU\n")
        stream.write("*Element Output\nE, THE, IVOL\n")
        if load_cases == ["UNIFORM"]:
            stream.write("*Temperature\nUC_NODES, -1.\n")
        else:
            for block_idx, case_name in enumerate(load_cases, 1):
                stream.write(f"*Load Case, name={case_name}\n")
                stream.write("*Temperature\n")
                stream.write(f"PTN_NODES_{block_idx}, 1.\n")
                stream.write("*End Load Case\n")
        stream.write("*End Step\n")


def write_job_decks(
    job_dir: Path,
    prefix: str,
    materials: dict[int, Material],
    load_cases: list[str],
    shared_includes: Iterable[str],
) -> None:
    """Write the 6 component main decks (`{prefix}_main_{comp}.inp`), material decks, and step deck."""
    job_dir = Path(job_dir)
    step_file = f"{prefix}_step.inp"
    write_step_inp(job_dir / step_file, load_cases)
    includes_tuple = tuple(shared_includes)

    for comp_idx, comp in enumerate(VOIGT_COMPONENTS):
        matl_file = f"matl_{comp}.inp"
        write_materials_inp(job_dir / matl_file, materials, comp_idx)

        main_path = job_dir / f"{prefix}_main_{comp}.inp"
        with main_path.open("w", encoding="utf-8") as stream:
            stream.write(f"*Heading\nPeriodic unit cell, {prefix}, component {comp}\n")
            for inc in (*includes_tuple, matl_file, "pbc.inp"):
                stream.write(f"*Include, input={inc}\n")
            stream.write("*Initial Conditions, type=TEMPERATURE\nUC_NODES, 0.\n")
            stream.write(f"*Include, input={step_file}\n")


def source_load_case_names(num_partitions: int) -> list[str]:
    """Return the Abaqus *Load Case names for source partitions 1..num_partitions."""
    return [f"SOURCE_{block}" for block in range(1, num_partitions + 1)]


# ---------------------------------------------------------------------------
# Abaqus solver execution and ODB extraction
# ---------------------------------------------------------------------------

def _is_windows() -> bool:
    """Return True when running on Windows."""
    return os.name == "nt"


def find_abaqus_executable(abaqus_cmd: str | Path | None = None) -> str:
    """Resolve the Abaqus CLI executable across Linux, macOS, and Windows.

    Resolution priority:
        1. Explicit ``abaqus_cmd`` argument (from CLI ``--abaqus``).
        2. Environment variable ``ABAQUS_CMD`` (if set and non-empty).
        3. Default ``abaqus`` command on ``PATH``.

    An explicit path may point to a command name, an executable/batch file
    (e.g. ``C:\\SIMULIA\\Commands\\abaqus.bat`` or ``abq2022.bat``), an
    extensionless path on Windows (e.g. ``C:\\SIMULIA\\Commands\\abaqus``), or
    a directory containing ``abaqus.bat``/``abaqus.cmd``/``abaqus.exe`` (Windows)
    or ``abaqus`` (POSIX).
    """
    raw = str(abaqus_cmd).strip() if abaqus_cmd is not None else ""
    if not raw:
        raw = os.environ.get(ABAQUS_ENV_VAR, "").strip()
    if not raw:
        raw = "abaqus"

    cleaned = os.path.expandvars(raw.strip('"').strip("'"))
    path = Path(cleaned).expanduser()
    is_windows = _is_windows()

    if path.is_dir():
        candidates = ("abaqus.bat", "abaqus.cmd", "abaqus.exe") if is_windows else ("abaqus",)
        for name in candidates:
            target = path / name
            if target.is_file():
                return str(target.resolve())
        raise RuntimeError(
            f"No default Abaqus launcher ({', '.join(candidates)}) found in directory {path}. "
            "If your installation uses a versioned launcher (e.g. abq2022.bat), "
            "pass its full file path via --abaqus or ABAQUS_CMD."
        )

    if path.is_file():
        return str(path.resolve())

    if is_windows and not path.suffix:
        for ext in (".bat", ".cmd", ".exe"):
            target = path.with_suffix(ext)
            if target.is_file():
                return str(target.resolve())

    resolved = shutil.which(cleaned)
    if resolved is not None:
        return resolved

    raise RuntimeError(
        f"Abaqus executable {raw!r} was not found. "
        "Add Abaqus to PATH, set the ABAQUS_CMD environment variable, or pass --abaqus "
        '(e.g. --abaqus "C:\\SIMULIA\\Commands\\abaqus.bat" on Windows or '
        "--abaqus /path/to/abaqus on Linux)."
    )


def run_abaqus_jobs(job_dir: Path, prefix: str, abaqus_cmd: str | Path | None = None) -> None:
    """Run the 6 Abaqus/Standard component jobs using Abaqus CLI default settings."""
    job_dir = Path(job_dir)
    exe = find_abaqus_executable(abaqus_cmd)

    for idx, comp in enumerate(VOIGT_COMPONENTS, 1):
        job_name = f"{prefix}_main_{comp}"
        inp_path = job_dir / f"{job_name}.inp"
        if not inp_path.is_file():
            raise FileNotFoundError(f"Missing Abaqus input deck: {inp_path}")

        print(f"[{idx}/6] Running Abaqus job: {job_name}", flush=True)
        proc = subprocess.run(
            [exe, f"job={job_name}", "interactive", "ask=off"],
            cwd=job_dir,
            check=False,
        )
        sta_path = job_dir / f"{job_name}.sta"
        completed = (
            sta_path.is_file()
            and "THE ANALYSIS HAS COMPLETED SUCCESSFULLY"
            in sta_path.read_text(encoding="utf-8", errors="replace")
        )
        if proc.returncode != 0 or not completed or not (job_dir / f"{job_name}.odb").is_file():
            raise RuntimeError(f"Abaqus job {job_name!r} failed. Inspect logs in {job_dir}.")


def read_odb_cases(
    job_dir: Path,
    job_name: str,
    case_names: list[str],
    abaqus_cmd: str | Path | None = None,
) -> Iterator[np.ndarray]:
    """Extract integration-point strains and IVOL for each requested load case from an ODB.

    Runs `_ODB_READER_SCRIPT` inside `abaqus python` and streams binary records back
    into NumPy structured arrays of dtype `ODB_RECORD_DTYPE`.
    """
    odb_path = (Path(job_dir) / f"{job_name}.odb").resolve()
    if not odb_path.is_file():
        raise FileNotFoundError(f"Missing Abaqus ODB file: {odb_path}")

    exe = find_abaqus_executable(abaqus_cmd)
    with TemporaryDirectory(prefix="abq-odb-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        reader_path = tmp_path / "odb_reader.py"
        reader_path.write_text(_ODB_READER_SCRIPT, encoding="ascii")
        bin_path = tmp_path / "fields.bin"

        subprocess.run(
            [exe, "python", str(reader_path), str(odb_path), str(bin_path), *case_names],
            cwd=tmp_path,
            check=True,
        )

        with bin_path.open("rb") as stream:
            for expected in case_names:
                name, count = json.loads(stream.readline().decode("ascii"))
                if name != expected:
                    raise ValueError(f"Unexpected load case {name!r} in {odb_path}; expected {expected!r}.")
                records = np.fromfile(stream, dtype=ODB_RECORD_DTYPE, count=count)
                if len(records) != count:
                    raise ValueError(f"Truncated integration-point stream in {odb_path}.")
                yield records


def map_odb_response_to_global(
    records: np.ndarray,
    mesh: Mesh,
    materials: dict[int, Material],
    fallback_volumes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort ODB integration-point records and rotate strains from local to global coordinates.

    Returns:
        strain_global: shape (N_e, N_ip, 6) in global VOIGT_COMPONENTS order.
        weights: shape (N_e, N_ip) integration-point volumes (from ODB IVOL or fallback).
    """
    order = np.lexsort((records["point"], records["element"]))
    records = records[order]
    num_elements, num_ip = fallback_volumes.shape

    if (
        len(records) != num_elements * num_ip
        or not np.array_equal(records["element"], np.repeat(mesh.elements, num_ip))
        or not np.array_equal(records["point"], np.tile(np.arange(1, num_ip + 1), num_elements))
    ):
        raise ValueError("ODB integration-point labels do not match the mesh and element type.")

    strain = records["strain"].reshape(num_elements, num_ip, 6).copy()
    for phase_tag, mat in materials.items():
        mask = mesh.phases == phase_tag
        # Abaqus reports E in the local material axes; rotate back to global coordinates.
        strain[mask] = strain[mask] @ strain_rotation_matrix(mat.axes).T

    weights = records["weight"].reshape(num_elements, num_ip)
    if not np.isfinite(strain).all() or not np.isfinite(weights).all():
        raise ValueError("Nonfinite strain or integration-point volume encountered in ODB.")
    if np.all(weights == 0.0):
        weights = fallback_volumes
    if np.any(weights <= 0.0):
        raise ValueError("Nonpositive integration-point volume encountered in ODB.")

    return strain, weights
