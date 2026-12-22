# Collider non-Gaussianity in Zeldovich-PNG: build and run

This branch adds collider-shape primordial non-Gaussianity (quasi-single-field, index $\nu$) to the
Zeldovich-PNG initial-condition chain:

- **`Collider_MPI`** (`src/collider/`): the quadratic term $Q$ of the collider kernel, in `Kernel_MPI`'s place.
  It reads the Gaussian potential slices of a dump and a kernel table, and writes `kernel_<name>_y.*` for
  `PNG_Combine`, for several models (values of $\nu$) in one pass.
- **`PNG_Combine`** (local changes): takes any kernel name in `--set`; without `--set` it reads the models and
  $f_{NL}$ values from the run file; it also makes one load folder per model and $f_{NL}$.
- **`collider/python-dep/`**: the J integrals, the kernel tables, and the check scripts.
- **`collider/data/qsf-J/`**: J tables for 27 values of $\nu$: real 0.2, 0.4, 0.6, 0.8, 1.00001, 1.2, 1.4 and
  imaginary 0.2i, 0.4i, ..., 4.0i.

- **`src/zeldovich_mpi_driver.cpp`** (rank-grid fix): the dump and load passes write every particle on any multiple of
  `NumZRanks` ranks, and pick the particle layout from `NumZRanks`. Before it they were only right on
  `NumZRanks`² ranks.

Everything else is Charlie's chain, unchanged.

## The pipeline at a glance

| Step | Program | Run from | Writes |
|---|---|---|---|
| 0. J integrals (once per new $\nu$) | `generate-qsf-kernel.py` | anywhere | `collider/data/qsf-J/J_nu_*.npz` |
| 1. Gaussian dump | `Zeldovich_MPI` (main build) | `<run>/dump/` | `png_slices/Phi_gaussian_y.*`, `dump/ic/` |
| 2. Kernel tables | `make-collider-table.py` | `<run>/` | `table_nu<ν>_Nb<Nb>.npz` and `.bin` |
| 3. Quadratic term | `Collider_MPI` (main build) | `<run>/` | `png_slices/kernel_collider_nu<ν>_y.*` |
| 4. White noise and load folders | `PNG_Combine` (main build) | `<run>/` | `png_slices/phi_<name>_fNL<f>_divided_y.*`, `load-<name>-fNL<f>/` |
| 5. Load passes | `Zeldovich_MPI` (load build) | `<run>/load-<name>-fNL<f>/` | `load-<name>-fNL<f>/ic/` |

One `run.par` in the run folder drives every step. Python is needed only for steps 0 and 2 and for the checks.

---

## 1. Environment

Make one conda environment, `collider`, for the Python tools and the build tools. MPI, FFTW and the
compilers come either from conda too (option A: simplest, works on a laptop or a single node) or from the
cluster's modules (option B: use this for multi-node runs, so MPI uses the cluster's interconnect).

### Option A: everything from conda-forge

```bash
conda create -n collider -c conda-forge python=3.13 numpy scipy mpmath matplotlib \
    meson ninja pkg-config flex bison compilers openmpi fftw
conda activate collider
```

On macOS add `llvm-openmp` to that list, and make the MPI wrappers use the environment's clang:

```bash
conda env config vars set -n collider OMPI_CC=clang OMPI_CXX=clang++
conda deactivate && conda activate collider
```

### Option B: MPI, FFTW and compilers from the cluster

```bash
module load <compiler> <mpi> <fftw>       # names differ per cluster: `module avail fftw`
conda create -n collider -c conda-forge python=3.13 numpy scipy mpmath matplotlib \
    meson ninja pkg-config flex bison
conda activate collider
```

Do not install `compilers`, `openmpi` or `fftw` from conda in this option: two MPIs in one build do not mix.

### What the build needs, and how to check it

| Needed | Check |
|---|---|
| MPI compiler wrappers | `mpicc --version` and `mpicxx --version` |
| FFTW 3, single precision, with OpenMP | `pkg-config --modversion fftw3f` and `ls $(pkg-config --variable=libdir fftw3f) \| grep fftw3f_omp` |
| FFTW 3, double precision, with OpenMP (only for a double build) | `pkg-config --modversion fftw3` and `fftw3_omp` in the same folder |
| flex, and bison ≥ 3.0 (for ParseHeader) | `flex --version`, `bison --version` |
| meson, ninja | `meson --version`, `ninja --version` |

If `pkg-config` does not find a module's FFTW, add its `lib/pkgconfig` folder to `PKG_CONFIG_PATH`.

The `fmt` library is not needed in the environment: on the first `meson setup`, meson downloads fmt 11.2.0
from GitHub (`subprojects/fmt.wrap`). If the machine you build on has no internet, run
`meson subprojects download` in the repo on a machine that has, before `meson setup`.

---

## 2. Build

```bash
git clone <repository URL> Zeldovich-PNG
cd Zeldovich-PNG
git switch collider-png
```

Two builds are needed. Charlie's dump and load passes are separate compile-time modes of `Zeldovich_MPI`, so
the load pass has a build of its own. `Collider_MPI` and `PNG_Combine` come from the main build.

**Main build** (dump, `Collider_MPI`, `PNG_Combine`):

```bash
CC=mpicc CXX=mpicxx meson setup build -Dparticle_output_mode=3 -Ddebug_prints=false -Ddebug_rng_skip=false
meson compile -C build
```

**Load build** (load passes):

```bash
CC=mpicc CXX=mpicxx meson setup build-load -Dparticle_output_mode=3 -Ddebug_prints=false -Ddebug_rng_skip=false \
    -Dextra_cpp_args=-DDUMP_GAUSSIAN_D=0,-DLOAD_WHITE_NOISE_FROM_FILE=1
meson compile -C build-load Zeldovich_MPI
```

The programs are then:

```
build/src/Zeldovich_MPI                dump
build/src/collider/Collider_MPI        quadratic term
build/src/PNG_Combine                  white noise and load folders
build-load/src/Zeldovich_MPI           load pass
```

Notes on the options:

- `CC=mpicc CXX=mpicxx` makes meson compile with the MPI wrappers. On macOS this is required: otherwise meson
  picks Apple's clang and a different OpenMP, and the programs deadlock.
- With clang 21 or newer (the conda compilers on macOS), fmt 11.2.0 does not compile (`use of undeclared
  identifier 'malloc'` in `fmt/format.h`). Put `CXXFLAGS="-include cstdlib"` in front of both `meson setup`
  commands, next to `CC` and `CXX`. GCC on Linux should not need it; add it there too if that error appears.
- `-Dparticle_output_mode=3`: with 3 or 4 the particle layout follows `NumZRanks` at run time. `NumZRanks = 1`
  gives one flat set of files (`ic/ic_0000`, ...), `NumZRanks > 1` one folder per z-rank
  (`ic/ic/z000/ic_0000_z000`, ...).
- Precision follows the build, single by default. `-Ddouble_precision=true` gives a double build of every
  program; it is only needed for exact tests.
- The other options keep their defaults. `debug_rng_consistency` (on by default) writes one RNG log per rank
  (`zd_mpi_rng_debug_rank*.log`) in the folder a particle pass runs in; `-Ddebug_rng_consistency=false`
  turns it off, as in Charlie's production build script (`meson_build_zmpi.sh`).
- After changing the code, `meson compile -C build` (and `-C build-load`) rebuilds only what changed.

---

## 3. J integrals for a new $\nu$ (step 0, only if needed)

The kernel tables need a J table for every $\nu$ in the run file. The 27 values listed at the top are already
in `collider/data/qsf-J/`. For another value, real in $(0, 3/2)$ for a light field or imaginary $i\mu$ for a
heavy one:

```bash
cd Zeldovich-PNG/collider/python-dep
python generate-qsf-kernel.py build   --nu 1.3 --Nb 60      # slow: mpmath, about 5 min per nu on one core
python generate-qsf-kernel.py compute --nu 1.3 --Nb 60      # fast: writes collider/data/qsf-J/J_nu_1.300000+0.000000j.npz
```

Give a mass instead with `--m` (in units of $H$), and several values at once (`--nu 1.3 2.5j`).
`build` keeps an intermediate cache in `collider/data/qsf-Ihat/` (not in git). For many values in parallel:
`NUS="1.3 2.5j 3.1j" N_JOBS=8 PYTHON=python bash build-qsf-cache.sh`, which prints the `compute` command to
run afterwards. To keep the J tables somewhere else, set `COLLIDER_QSF_J` (and `COLLIDER_QSF_IHAT` for the
cache) to a folder.

---

## 4. A run folder

Each run (one box, grid and seed; any number of models and $f_{NL}$ values) lives in its own folder:

```bash
export ZPNG=/path/to/Zeldovich-PNG                 # the repository
export B=$ZPNG/build BL=$ZPNG/build-load P=$ZPNG/collider/python-dep

mkdir -p /path/to/runs/col-N128 && cd /path/to/runs/col-N128
mkdir -p png_slices dump
ln -s ../png_slices dump/png_slices                # the dump runs in dump/ but writes its slices here
```

Then write `run.par` in the folder. This one is an N = 128, 1000 Mpc/h box with two models, as tested on the
laptop. Replace `/path/to/Zeldovich-PNG` with the repository's absolute path (the programs run from different
folders, so these paths must be absolute).

```
# ---- Box and grid ----
BoxSize = 1000.                # Mpc/h
NP = 2097152                   # N^3 particles: N = 128
NumZRanks = 1                  # as the Abacus run; every program runs on any multiple of it, up to N/2 + 1 ranks
ZD_PNG_DIR = "png_slices"      # relative: each program resolves it from the folder it runs in
ZD_PNG_FileFloat64 = 0         # slice files float32 (1: float64)
ZD_Seed = 1
ZD_n_s = 0.9652
ZD_k_cutoff = 1.

# ---- Zeldovich_MPI ----
CPD = 125
InitialConditionsDirectory = "ic"
InitialRedshift = 49.
ICFormat = "RVZel"
ZD_Version = 2
ZD_Pk_filename = "/path/to/Zeldovich-PNG/1rank-run-cosm500/data/class_pk_z1.dat"
ZD_Pk_file_redshift = 1.0
ZD_Pk_primordial_filename = "/path/to/Zeldovich-PNG/1rank-run-cosm500/data/class_pk_primordial_dimensional.dat"
ZD_Pk_scale = 1.0
ZD_Pk_norm = 8.0
ZD_Pk_smooth = 0.0
ZD_Pk_sigma_ratio = 0.04184690925780686
ZD_qPk_fix_to_mean = 0
ZD_f_cluster = 1.0
ZD_qPLT = 1
ZD_PLT_filename = "/path/to/Zeldovich-PNG/1rank-run-cosm500/data/eigmodes128"
ZD_qPLT_rescale = 1
ZD_PLT_target_z = 5
ZD_qdensity = 1
Omega_M = 0.3141531891588591

# ---- Load passes: the white noise is named directly, so every shape is 0 ----
ZD_f_NL = 0
ZD_f_NL_local = 0
ZD_f_NL_equil = 0
ZD_f_NL_orthoCMB = 0
ZD_f_NL_orthoLSS = 0
ZD_white_noise_name = "white_noise"

# ---- Collider models ----
Collider_nu = "1.2 2.2j"       # one model per value; each needs a J table
Collider_fNL = "500"           # one white noise and one load pass per model and value, e.g. "500 -500"
Collider_Nb = 20               # log bins of the kernel table
Collider_margin = 1e-3
Collider_slopes = "exact"
Collider_ends = "clamp"
Collider_verbose = 1
```

To change the run:

- **Models and $f_{NL}$**: edit `Collider_nu` and `Collider_fNL`. Keep the quotes on both (an unquoted single
  value is a parse error in the C programs).
- **Grid**: `NP` = $N^3$. `CPD` is the Abacus cell grid of the particle files; use what the Abacus run will
  use (Charlie's N = 256 notes use `CPD = 256`). `eigmodes128` serves every N.
- **Seed**: `ZD_Seed`.
- **Names** (optional): tables default to `table_nu<ν>_Nb<Nb>.npz` in the run folder and kernels to
  `collider_nu<ν>`; `Collider_table` and `Collider_name` override them, with `{nu}` as a placeholder.

---

## 5. Running the pipeline

All commands run from the run folder, with `collider` active and `ZPNG`, `B`, `BL`, `P` set as above.

**Ranks and threads.** Every program runs on any multiple of `NumZRanks` up to N/2 + 1 ranks, with the same
result; with `NumZRanks = 1` that is any number up to N/2 + 1. `NumZRanks` also sets the layout of the particle
files, so use the value the Abacus run will use. Keep ranks × `OMP_NUM_THREADS` at or below
the cores you have; oversubscribing makes `Collider_MPI` much slower.

```bash
export OMP_NUM_THREADS=2
```

(`mpirun -x OMP_NUM_THREADS` passes it to the ranks in Open MPI; with Slurm, `srun` passes the environment.)

**1. Gaussian dump**

```bash
cd dump && mpirun -n 4 -x OMP_NUM_THREADS $B/src/Zeldovich_MPI ../run.par > dump.out 2> dump.err && cd ..
```

Writes `png_slices/Phi_gaussian_y.0 ... y.<N/2>` and the Gaussian particles in `dump/ic/`.

**2. Kernel tables**

```bash
python $P/make-collider-table.py run.par
```

Writes `table_nu1.2_Nb20.npz` and `.bin`, and the same for 2.2j, in under a second each. It prints the
table's accuracy against the exact kernel on random triangles.

**3. Quadratic term**

```bash
mpirun -n 4 -x OMP_NUM_THREADS $B/src/collider/Collider_MPI run.par
```

Writes `png_slices/kernel_collider_nu1.2_y.*` and `kernel_collider_nu2.2j_y.*`, plus a record
`kernel_<name>.json` per model (timings, memory, settings).

**4. White noise and load folders**

```bash
mpirun -n 4 -x OMP_NUM_THREADS $B/src/PNG_Combine run.par
```

For every model and every `Collider_fNL` value it writes `png_slices/phi_<name>_fNL<f>_divided_y.*`, and makes
`load-<name>-fNL<f>/`, whose `png_slices/white_noise_y.*` link to that set. It ends by printing the load
loop of step 5. Options:

- `--set collider_nu1.2:0` makes only the sets named, e.g. the $f_{NL} = 0$ (Gaussian) reference for checks;
  sets with $f_{NL} = 0$ get no load folder.
- `--overwrite` replaces existing white-noise files (otherwise PNG_Combine refuses and writes nothing).
- `--no-load-dirs` skips the load folders.

**5. Load passes**

```bash
for d in load-*/; do (cd $d && mpirun -n 4 -x OMP_NUM_THREADS $BL/src/Zeldovich_MPI ../run.par > load.out 2> load.err) || break; done
```

Each pass writes its particles to `load-<name>-fNL<f>/ic/`.

---

## 6. Checks

| What | Command | Expect |
|---|---|---|
| Gaussian slices: mode mask, power vs CLASS | `python $P/check-gaussian-slices.py .` | power ratio 1 within about 1/√modes per bin |
| No particles lost (dump or load) | `python $P/compare-ic.py dump/ic dump/ic 128` | $N^3$ particles, 0 empty files |
| Two runs agree (other ranks, builds, machines) | `python $P/compare-kernels.py --ref <other run folder> --name collider_nu1.2` | PASS; ~1e-7 between single-precision runs |
| The same for white noise | `python $P/compare-kernels.py --ref <other run folder> --stem phi_collider_nu1.2_fNL500_divided` | PASS |
| Particles of two runs | `python $P/compare-ic.py load-collider_nu1.2-fNL500/ic <other run>/load-collider_nu1.2-fNL500/ic 128` | all particles in both; ~1e-7 |
| What $f_{NL}$ does to the particles (plot) | `python $P/plot-positions.py --b load-collider_nu1.2-fNL500/ic` | a figure; `--out file.png` to save it |

`compare-kernels.py` needs both folders to have the same dump (identical `Phi_gaussian`) and the same tables; it
checks that first. For white noise it also compares the non-Gaussian parts on their own (they are only a few
percent of the field) when an $f_{NL} = 0$ set is in the folder: make it with
`mpirun -n 4 $B/src/PNG_Combine run.par --set collider_nu1.2:0`. Single-precision runs are not bit-for-bit reproducible (FFTW picks its algorithms at run
time), so expect ~1e-7 between runs even on identical inputs.

---

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Particles missing, or a dump or load pass crashes in Stage 3 | A build from before the rank-grid fix in `zeldovich_mpi_driver.cpp`, which only worked on `NumZRanks`² ranks: rebuild both builds. |
| `Collider_MPI` very slow, cores overloaded | Ranks × threads exceed the cores: lower `OMP_NUM_THREADS`. |
| `attempt to set variable of type STRING to value of type INTEGER` | An unquoted `Collider_nu` or `Collider_fNL`: quote it. |
| PNG_Combine: `output files already exist; nothing was written` | Remove those files, or add `--overwrite`. |
| PNG_Combine: `load-folder links point elsewhere or are not links` | A `load-*` folder from another run is in the way: remove it, or add `--no-load-dirs`. |
| `no J table for nu = ...` | Make it (section 3), or pick one of the 27 shipped values. |
| macOS: programs hang at 0% CPU | Built without `CC=mpicc CXX=mpicxx`: delete the build folder and set it up again with them. |
| `meson setup` fails to download fmt | No internet on that machine: `meson subprojects download` elsewhere first. |
| Build stops in fmt: `use of undeclared identifier 'malloc'` | clang 21 or newer: delete the build folder and set it up again with `CXXFLAGS="-include cstdlib"`. |
