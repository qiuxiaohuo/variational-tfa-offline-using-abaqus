# Offline Influence-Tensor Workflow for Variational TFA (Abaqus)

This repository implements the nine-stage offline workflow used to compute periodic boundary constraints, elastic strain concentration tensors, material-wise K-means partitions, eigenstrain influence tensors, and the spectral energy-projection matrix in **Abaqus/Standard** for the variational Transformation Field Analysis (TFA) method.

Uppercase filenames denote **user-provided inputs** (`UC.msh`, `MATL.inp`, `PTN.json`); lowercase filenames denote **program-generated outputs** (`pbc.inp`, `e_gpt.csv`, `ptn_idx.csv`, `infl.dat`, `proj.dat`).

![Nine-stage offline workflow in Gmsh and Abaqus/Standard](docs/offline_workflow.png)

*Figure 1: Nine-stage offline workflow in Gmsh and Abaqus/Standard. Left: user-provided input files (thick boxes). Center: processing stages with script names and runtime environments (Python, Abaqus/Standard, or Abaqus Python). Right: generated intermediate files (dashed boxes) and final online-solver input files (double-bordered boxes).*

---

## Requirements

- **Python** $\ge$ 3.9 (3.10+ recommended)
- Python packages: `gmsh >= 4.8`, `numpy >= 1.24`, `scipy >= 1.9`
- **Abaqus/Standard** (Linux, macOS, or Windows), available on `PATH`, via the `ABAQUS_CMD` environment variable, or via `--abaqus` (including `abaqus python` with `odbAccess`)

Install the Python dependencies:

```sh
python -m pip install -r requirements.txt
```

---

## Quick Start

The orchestrator `script/run_offline.py` uses **convention over configuration**: pass a case directory containing `UC.msh`, `MATL.inp`, and `PTN.json`, and all nine stages run automatically with default settings.

```sh
# Run the 8-element two-phase laminate example into a separate work directory
python script/run_offline.py examples/laminate_hex8 --work work/laminate_c3d8
```

If `--work` is omitted, results are written directly inside `case_dir`:

```sh
python script/run_offline.py examples/laminate_hex8
```

Optional overrides on `run_offline.py`:

| Option | Default | Description |
| --- | --- | --- |
| `case_dir` | `.` | Directory containing `UC.msh`, `MATL.inp`, and `PTN.json` |
| `--work` | `case_dir` | Directory where all generated files and Abaqus job folders are written |
| `--element-type` | `C3D4` (Tet4) / `C3D8` (Hex8) | Override Hex8 element type with `C3D8R` |
| `--pbc-tol` | $10^{-4} \cdot \min_e V_e^{1/3}$ | Absolute geometric periodic matching tolerance in mesh length units |
| `--abaqus` | `ABAQUS_CMD` or `abaqus` | Path to Abaqus launcher (`.bat`/`.exe`/binary), `Commands` directory, or command name |

Abaqus jobs are executed with Abaqus's default CLI configuration (`abaqus job=<name> interactive ask=off`), inheriting thread and memory settings from your local `abaqus_v6.env`.

### Custom Abaqus Path & Windows Usage

The Abaqus launcher is resolved with priority **`--abaqus` > `ABAQUS_CMD` environment variable > `PATH` (`abaqus`)**. You may pass a full launcher path (including versioned launchers such as `abq2022.bat`), an extensionless path on Windows, or the `Commands` directory containing `abaqus.bat` / `abaqus`:

```powershell
# Windows (PowerShell) — pass --abaqus directly
python script/run_offline.py examples/laminate_hex8 --work work/laminate_c3d8 `
  --abaqus "C:\SIMULIA\Commands\abaqus.bat"

# Windows (PowerShell) — or configure ABAQUS_CMD once per session
$env:ABAQUS_CMD = "C:\SIMULIA\Commands\abq2022.bat"
python script/run_offline.py examples/laminate_hex8 --work work/laminate_c3d8
```

```bat
:: Windows (Command Prompt)
set ABAQUS_CMD=C:\SIMULIA\Commands\abaqus.bat
python script\run_offline.py examples\laminate_hex8 --work work\laminate_c3d8
```

```sh
# Linux / macOS
ABAQUS_CMD=/opt/abaqus/Commands/abaqus python3 script/run_offline.py examples/laminate_hex8
```

---

## Repository Structure

```text
.
├── LICENSE
├── CITATION.cff
├── README.md
├── requirements.txt
├── docs/
│   ├── offline_workflow.png    # Nine-stage offline workflow diagram
│   ├── fuc_matrix_modes.png    # FUC matrix-partition unit eigenstrain modes (SOURCE_1)
│   └── fuc_fiber_modes.png     # FUC fiber-partition unit eigenstrain modes (SOURCE_5)
├── examples/                   # Inputs (UC.msh, MATL.inp, PTN.json) & reference infl.dat, proj.dat
│   ├── laminate_hex8/          # Two-phase periodic laminate (Hex8, 1+1 partitions)
│   ├── fibroush_tet4/          # Fiber-reinforced unit cell (Tet4, 4+1 partitions)
│   ├── random_tet4/            # Random particle-reinforced RVE (Tet4, 4+1 partitions)
│   └── gyroid_tet4/            # Sheet-based gyroid unit cell (Tet4, 4+1 partitions)
├── script/
│   ├── mes_common.py           # Mechanics, Gmsh/PBC geometry, materials, and CSV/DAT I/O
│   ├── abq_common.py           # Abaqus .inp writers, job runner, and ODB extraction bridge
│   ├── run_offline.py          # End-to-end orchestrator (convention over configuration)
│   ├── 01_check_pbc.py         # Stage 1: Check periodicity & write pbc.inp
│   ├── 02_prepare_homo.py      # Stage 2: Generate 6 homogenization input decks
│   ├── 03_run_homo.py          # Stage 3: Run 6 homogenization jobs in Abaqus
│   ├── 04_extract_homo.py      # Stage 4: Extract integration-point concentration e_gpt.csv
│   ├── 05_partition.py         # Stage 5: Volume-weighted K-means clustering -> ptn_idx.csv
│   ├── 06_prepare_infl.py      # Stage 6: Split partition nodes & generate 6 influence decks
│   ├── 07_run_infl.py          # Stage 7: Run 6 multi-load-case influence jobs in Abaqus
│   ├── 08_extract_infl.py      # Stage 8: Average influence tensors -> infl.dat
│   └── 09_compute_proj.py      # Stage 9: Compute spectral projection matrix -> proj.dat
└── tests/
    └── test_offline_workflow.py
```

### Work Directory Layout

When `run_offline.py` completes, `work_dir` contains:

```text
work_dir/
├── pbc.inp          # Periodic boundary constraints for the unsplit unit-cell mesh
├── e_gpt.csv        # Integration-point elastic strain concentration tensors
├── ptn_idx.csv      # Element-to-partition assignments and element volumes
├── infl.dat         # Homogenized stiffness, partition concentrations, and influence tensors
├── proj.dat         # Spectral energy-projection matrix Q
├── homo/            # Six Abaqus homogenization jobs (mesh.inp, matl_*.inp, homo_main_*.odb, ...)
└── infl/            # Six Abaqus influence jobs with split nodes (ptn_set.inp, infl_main_*.odb, ...)
```

---

## Running Individual Stages

Unlike `run_offline.py`, the nine numbered scripts use **configuration over convention** (explicit input/output CLI flags) so each stage is transparent and composable without hidden directory assumptions. Run any script with `--help` for its exact options.

| Stage | Script | Key Explicit Arguments |
| --- | --- | --- |
| 1 | `01_check_pbc.py` | `--mesh UC.msh --output pbc.inp [--element-type ...] [--pbc-tol ...]` |
| 2 | `02_prepare_homo.py` | `--mesh UC.msh --matl MATL.inp --pbc pbc.inp --out-dir homo [--element-type ...]` |
| 3 | `03_run_homo.py` | `--homo-dir homo [--abaqus abaqus]` |
| 4 | `04_extract_homo.py` | `--mesh UC.msh --matl MATL.inp --homo-dir homo --output e_gpt.csv [--element-type ...]` |
| 5 | `05_partition.py` | `--e-gpt e_gpt.csv --ptn PTN.json --output ptn_idx.csv` |
| 6 | `06_prepare_infl.py` | `--mesh UC.msh --matl MATL.inp --ptn-idx ptn_idx.csv --out-dir infl [--element-type ...] [--pbc-tol ...]` |
| 7 | `07_run_infl.py` | `--infl-dir infl [--abaqus abaqus]` |
| 8 | `08_extract_infl.py` | `--mesh UC.msh --matl MATL.inp --ptn-idx ptn_idx.csv --e-gpt e_gpt.csv --infl-dir infl --output infl.dat [--element-type ...]` |
| 9 | `09_compute_proj.py` | `--matl MATL.inp --ptn PTN.json --infl infl.dat --output proj.dat` |

For example, to recompute `proj.dat` with a different spectral cutoff `eta_cut` without rerunning Abaqus:

```sh
python script/09_compute_proj.py \
  --matl examples/laminate_hex8/MATL.inp \
  --ptn path/to/PTN_new.json \
  --infl work/laminate_c3d8/infl.dat \
  --output work/laminate_c3d8/proj_new.dat
```

---

## User Input Specifications

### 1. `UC.msh` (Gmsh Mesh)
- Gmsh MSH 2.2 or 4.1 format representing an axis-aligned cuboidal periodic unit cell.
- Conforming volume mesh containing **exclusively Tet4** (`C3D4`) or **exclusively Hex8** (`C3D8` / `C3D8R`) elements with matching nodes one-to-one on opposite boundary faces.
- Every 3D volume element must belong to **exactly one 3D physical group**, whose integer physical tag identifies its constituent material phase.

### 2. `MATL.inp` (Native Abaqus Material Definitions)
- Defines constant linear elastic properties via `*Material` and `*Elastic` (`ISOTROPIC`, `ENGINEERING CONSTANTS`, `ORTHOTROPIC`, or `ANISOTROPIC`), optional fixed rectangular `*Orientation` cards, and one `*Solid Section` per phase with `ELSET=PHASE_<physical_tag>`.
- Non-isotropic materials must specify an `ORIENTATION=<name>` on their `*Solid Section`.

```abaqus
*Material, name=PHASE_A
*Elastic
1000., 0.25
*Material, name=PHASE_B
*Elastic
3000., 0.25
*Orientation, name=ROTATED, system=RECTANGULAR
1., 2., 3., -2., 1., 0.
1, 0.
*Solid Section, elset=PHASE_101, material=PHASE_A
,
*Solid Section, elset=PHASE_102, material=PHASE_B, orientation=ROTATED
,
```

### 3. `PTN.json` (Partitioning & Spectral Projection Settings)
- `partitions`: object mapping each Gmsh 3D physical group tag (as a string key) to a positive integer partition count.
- `epsilon_tol`: near-zero eigenvalue filter tolerance in $(0, 1)$.
- `eta_cut`: cumulative compatible-energy threshold in $[0, 1]$ (`0` yields $\mathbf{Q} = \mathbf{0}$; `1` retains all modes with $\lambda_i > \epsilon_{\mathrm{tol}}$).
- `random_seed` (optional): nonnegative integer for deterministic K-means++ initialization (default: `10086`).

```json
{
  "partitions": {"101": 1, "102": 1},
  "epsilon_tol": 1e-10,
  "eta_cut": 0.95,
  "random_seed": 10086
}
```

---

## Output File Formats

All exported tensors and CSV files are expressed in **global coordinates** using the engineering-strain Voigt ordering:

$$(\varepsilon_{11},\; \varepsilon_{22},\; \varepsilon_{33},\; 2\varepsilon_{23},\; 2\varepsilon_{13},\; 2\varepsilon_{12})$$

- **`e_gpt.csv`**: columns `element_label, integration_point, phase_tag, ivol, e_11_11, ..., e_12_12` (the 36 components of the $6 \times 6$ elastic strain concentration tensor $\mathbf{E}(\mathbf{y})$ in column-major order).
- **`ptn_idx.csv`**: columns `element_label, phase_tag, partition, element_volume`.
- **`infl.dat`**: Fortran-style fixed-width ASCII file (`%8d` integers, `%16.8E` floats) with sections `*NSD` (`3`), `*NFV` (`3`), `*PHASE`, `*NPART`, `*PTN2PHASE`, `*Volf`, `*HomoL` ($\bar{\mathbf{L}}$), `*E_n` ($\mathbf{E}_r$, $r = 1,\dots,N_{\mathrm{ptn}}$), and `*P_nn` ($\mathbf{P}_{rs}$ with header `Part,Part:   r,   s`).
- **`proj.dat`**: fixed-width ASCII file with sections `*NPART` and `*Q_nn` ($\mathbf{Q}_{rs}$ with header `Part,Part:   r,   s`).

---

## Methodology Notes

1. **Voigt Ordering & Local Orientations**: Abaqus `*Elastic` and `*Expansion, type=ANISO` expect `(11, 22, 33, 12, 13, 23)` in the local material frame. All deck writers rotate global unit eigenstrains into each phase's local axes and permute to Abaqus order; ODB extraction rotates `E` back to global coordinates and reorders to `(11, 22, 33, 23, 13, 12)`.
2. **Thermal-Eigenstrain Formulation**: The thermal-strain approach for imposing unit strains in Abaqus without user subroutines is inspired by [Yuan & Fish (2008)](https://doi.org/10.1002/nme.2074), which addressed linear homogenization. Here we adopt that mechanism for homogenization and extend it—via interface node splitting and multi-load-case linear perturbation steps—to compute partition-wise eigenstrain influence tensors:
   - **Linear Homogenization (Stages 2–4)**: Prescribing anisotropic thermal expansion $\boldsymbol{\alpha}^{(k)}$ corresponding to unit global strain $\mathbf{e}_k$ and a uniform temperature change $\Delta T = -1$ on `UC_NODES` under homogeneous periodic boundary conditions (all 8 cuboid corners pinned) solves the fluctuation problem for macroscopic strain $\mathbf{e}_k$. Adding $\mathbf{I}_6$ to the solved periodic strain yields $\mathbf{E}(\mathbf{y})$.
   - **Eigenstrain Influence Tensors (Stages 6–8)**: Because Abaqus applies `*Temperature` nodally, nodes shared across partition boundaries are duplicated so each partition owns an isolated node set `PTN_NODES_s`. Displacement continuity across duplicated nodes and periodic boundary faces is enforced simultaneously via non-chained `*Equation` cards in `pbc.inp`. Each component deck solves all $N_{\mathrm{ptn}}$ source partitions in one `*Step, perturbation` using `*Load Case, name=SOURCE_s` with $\Delta T = +1$ on `PTN_NODES_s`.
3. **Volume-Weighted K-Means (Stage 5)**: Following the offline clustering strategy introduced by [Liu, Bessa, & Liu (2016)](https://doi.org/10.1016/j.cma.2016.04.004), each phase is clustered independently using volume-weighted K-means++ initialization and weighted Lloyd iterations on element-averaged elastic strain concentration tensors.
4. **Spectral Energy Projection (Stage 9)**: Assembles $\mathbf{K} = \mathbf{C}\mathbf{L}(\mathbf{I} - \mathbf{P})$ and $\mathbf{S}_0 = \mathbf{C}[\mathbf{L}\mathbf{E},\; \mathbf{1}]$, computes a basis $\mathbf{Z}_0$ for $\ker(\mathbf{S}_0^\top)$, solves $(\mathbf{Z}_0^\top \mathbf{K} \mathbf{Z}_0)\mathbf{y}_i = \lambda_i (\mathbf{Z}_0^\top \mathbf{C}\mathbf{L} \mathbf{Z}_0)\mathbf{y}_i$, filters $\lambda_i \le \epsilon_{\mathrm{tol}}$, truncates by cumulative compatible energy $\eta(r) = \sum_{i=1}^r (1 - \lambda_i) / \sum_{i=1}^{m_+} (1 - \lambda_i) \ge \eta_{\mathrm{cut}}$, and outputs $\mathbf{Q} = \sum_{i=1}^r \lambda_i^{-1} \mathbf{v}_i (\mathbf{v}_i^\top \mathbf{K})$.

---

## Included Examples & Visual Verification

Four periodic unit-cell examples are included in `examples/`, each containing user inputs (`UC.msh`, `MATL.inp`, `PTN.json`) together with precomputed reference outputs (`infl.dat`, `proj.dat`):

| Case Directory | Unit Cell | Element Type | Partitions (Phase 101 / 102) | $\eta_{\mathrm{cut}}$ |
| --- | --- | --- | --- | --- |
| `examples/laminate_hex8` | Two-phase periodic laminate | Hex8 (`C3D8` / `C3D8R`) | 1 / 1 | `0.95` |
| `examples/fibroush_tet4` | Fiber-reinforced unit cell (FUC) | Tet4 (`C3D4`) | 4 / 1 | `1.0` |
| `examples/random_tet4` | Random particle-reinforced RVE | Tet4 (`C3D4`) | 4 / 1 | `1.0` |
| `examples/gyroid_tet4` | Sheet-based gyroid unit cell | Tet4 (`C3D4`) | 4 / 1 | `1.0` |

As an illustration, the figures below show the six unit global eigenstrain modes computed for `examples/fibroush_tet4` (4 matrix partitions and 1 fiber partition). Each panel displays the deformed unit cell overlaid on the undeformed wireframe, colored by the corresponding thermal-strain component (`THE`). The sharp binary contours confirm that interface node splitting confines the prescribed eigenstrain strictly to the active source partition—even when that partition is spatially disconnected—while the non-chained `*Equation` constraints maintain displacement continuity across internal partition interfaces and periodic boundaries with all eight corners fixed.

![FUC matrix partition 1 unit eigenstrain modes](docs/fuc_matrix_modes.png)

*Figure 2: Deformed configurations (with undeformed wireframe) and thermal-strain (`THE`) contours of `examples/fibroush_tet4` under the six unit global eigenstrain modes prescribed on matrix partition 1 (`SOURCE_1`): (a) 11, (b) 22, (c) 33, (d) 23, (e) 13, and (f) 12.*

![FUC fiber partition unit eigenstrain modes](docs/fuc_fiber_modes.png)

*Figure 3: Deformed configurations (with undeformed wireframe) and thermal-strain (`THE`) contours of `examples/fibroush_tet4` under the six unit global eigenstrain modes prescribed on the fiber partition (`SOURCE_5`): (a) 11, (b) 22, (c) 33, (d) 23, (e) 13, and (f) 12.*

---

## Testing

An offline unit-test suite (no Abaqus installation required) validates mesh/PBC checking, deck generation, node splitting, K-means partitioning, mocked ODB extraction, and spectral projection identities:

```sh
python -m unittest discover -s tests -v
```

---

## Citation

If you use this workflow or code in your research, please cite our accompanying manuscript (citation details and DOI will be updated upon publication):

```bibtex
@unpublished{qiu2026variational_tfa,
  author = {Qiu, Junsong and Yuan, Zifeng},
  title  = {A Mixed Variational Principle for Influence-Tensor Correction in Reduced-Order Homogenization},
  year   = {2026},
  note   = {Manuscript submitted for publication}
}
```

The thermal-strain technique for imposing unit strains in Abaqus and the phase-wise $k$-means clustering of elastic strain concentration tensors build upon the following methodological works:

```bibtex
@article{yuan2008toward,
  author  = {Yuan, Zheng and Fish, Jacob},
  title   = {Toward realization of computational homogenization in practice},
  journal = {International Journal for Numerical Methods in Engineering},
  volume  = {73},
  number  = {3},
  pages   = {361--380},
  year    = {2008},
  doi     = {10.1002/nme.2074}
}

@article{liu2016sca,
  author  = {Liu, Zeliang and Bessa, M. A. and Liu, Wing Kam},
  title   = {Self-consistent clustering analysis: An efficient multi-scale scheme for inelastic heterogeneous materials},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  volume  = {306},
  pages   = {319--341},
  year    = {2016},
  doi     = {10.1016/j.cma.2016.04.004}
}
```

---

## Acknowledgments

We thank **Xin Mei** and **Yaoyi Wang** for testing this workflow in their local environments and providing valuable feedback.

---

## License

This project is distributed under the [MIT License](LICENSE).
