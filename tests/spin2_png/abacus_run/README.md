# spin2_PNG late-time test box

A small box matched to the simulations of Yap, Coulton & Iršič (arXiv:2609.35713), to compare the
late-time responses (their Figs. 1–3) with ours before spending a 12000³ box.

| | paper | this test |
|---|---|---|
| box, particles | 1 Gpc/h, 1280³ | 1 Gpc/h, 1280³ (4.2e10 Msun/h per particle) |
| cosmology | Quijote fiducial | Quijote fiducial (`quijote_fiducial/`, CLASS, sigma8 = 0.834) |
| f_NL^{s=2} | 0, ±300, matched phases | 0, ±300, matched phases (seed 5001) |
| ICs | 2LPT at z = 127 | PLT + 2LPT at z = 99 (Abacus defaults) |
| N-body | pkdgrav3 | Abacus (25e7b5d9) |
| output | z = 2 | z = 2, all particles |
| realizations | 20 | 1 |

Three runs are needed: the response is [P(+300) − P(−300)] / P(0), so the f = 0 run is the
denominator, and it also shows whether +300 and −300 move symmetrically about it.

## Pieces

- **Cosmology**: `spin2test/quijote_fiducial/` (`CLASS.ini`, `CLASS_power` and `CLASS_transfer` at z = 1,
  `cosm.def`); the copy with `CLASS_primordial_dimensional` that the noise dump read is
  `/flare/Abacus/helenshao/ICs/spin2_quijote_test/quijote_fiducial/`. CLASS run in
  `../class_quijote_fiducial/` there, same settings as `tng_planck2015_class`; A_s = 2.133934e-9 gives
  sigma8 = 0.834. `make_primordial.py` writes the primordial file.
- **White noise** (done, job 9207845): `png_noise_run.sh`, N = 1280, float32, `SHAPES=spin2_PNG`,
  `COMBINE=spin2_PNG:300/-300/0`. 641 files per set in
  `/flare/Abacus/helenshao/ICs/spin2_quijote_test/noise/Spin2Q_L1000_N1280_seed5001/phi_spin2_PNG_fNL{0,300,-300}_divided_y.<y>`.
- **par2s**: `spin2test/` (`Spin2Test.def`, three par2s, `parfiles_spin2test`, the cosmology). They are
  written to sit in `<prod checkout>/untracked/spin2test/`, which `hashrun.sh` allows in a clean tree, so
  nothing is committed to the production repository. Checked with the Abacus parser (`parse_input`):
  160 keys; the three differ only in SimName, the directories derived from it, and `ZD_WhiteNoise`.

## Launch

Node count from the 1500³, 1 Gpc/h MuchoUchuu test (job 9153945): 4 nodes, z = 99 to 0 in 27 minutes.
This box has fewer particles and stops at z = 2.

```bash
# a clean run checkout at the commit that test used with this code hash
git -C ~/InitialConditions/AbacusAurora worktree add --detach ~/InitialConditions/AbacusAurora-run-spin2test 24ab8a4
mkdir -p ~/InitialConditions/AbacusAurora-run-spin2test/untracked
cp -r ~/InitialConditions/Zeldovich-PNG-charlie-aniso2/tests/spin2_png/abacus_run/spin2test \
      ~/InitialConditions/AbacusAurora-run-spin2test/untracked/

cd ~/InitialConditions/AbacusAurora-run-spin2test
export ABACUS_REPO=~/InitialConditions/abacus
job/hashrun.sh -nps 4 -t 01:00 25e7b5d9b4044456c549a4f695dfe2839ed93f45 untracked/spin2test/parfiles_spin2test -q debug-scaling
```

Three sims on 4 nodes each (12 nodes). Pass the full hash: a branch name resolves to the stale local branch.
Outputs: `/flare/Abacus/helenshao/AbacusAurora_spin2test_quijote_ph5001_{fnl0,p300,m300}/`.
In each sim's IC log, check for "Reading external white noise" and the file stem.

## Measurements at z = 2

All scripts take the line of sight along x, as the paper does.

1. **Matter** (`STAGE=matter`): `matter_response.py` — P_0, P_2, P_4 in real and redshift space and the
   response; saves the density grids. Expected to be consistent with zero at low k (null test).
   ```bash
   qsub run_measure.pbs
   ```
2. **Halos**: Rockstar, then `halo_response.py` — full sample (> 100 particles) and the two halves split at
   the median line-of-sight shape (`SPLIT=ax`: |A_x| of Rockstar's major axis; `axnorm`: |A_x|/|A|); halo
   auto and halo–matter spectra and their responses.
   ```bash
   ./build_rockstar.sh            # once, on a login node
   qsub run_rockstar.pbs          # 3 nodes: HDF5 conversion + Rockstar, one run per node
   qsub -v STAGE=halos run_measure.pbs
   ```
   Results: `/flare/Abacus/helenshao/ICs/spin2_quijote_test/analysis/`.

Status of these scripts: the density assignment and multipole estimator (`lss_tools.py`) were checked on
an existing 256³ run (CIC against a brute-force sum; Kaiser ratios at z = 49), and both response scripts
were run end to end on existing data. The Rockstar step (`build_rockstar.sh`, `rockstar_one.sh`,
`run_rockstar.pbs`) and the HDF5 converter have not been run.

Not known from the paper, asked of the authors: the exact line-of-sight shape quantity, whether the
median is taken within mass bins (`MASSBINS`), and the Rockstar settings. One realization against the
paper's 20: expect a noisier response at the lowest k.
