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

## Pieces

- **Cosmology**: `/flare/Abacus/helenshao/ICs/spin2_quijote_test/quijote_fiducial/`
  (`CLASS.ini`, `CLASS_power` and `CLASS_transfer` at z = 1, `cosm.def`, `CLASS_primordial_dimensional`).
  CLASS run in `../class_quijote_fiducial/` with the same settings as `tng_planck2015_class`;
  A_s = 2.133934e-9 gives sigma8 = 0.834. `make_primordial.py` writes the primordial file the noise dump needs.
- **White noise**: `png_noise_run.sh`, N = 1280, float32, `SHAPES=spin2_PNG`,
  `COMBINE=spin2_PNG:300/-300/0`, `COSM=<the directory above>`. Output:
  `/flare/Abacus/helenshao/ICs/spin2_quijote_test/noise/Spin2Q_L1000_N1280_seed5001/phi_spin2_PNG_fNL{0,300,-300}_divided_y.<y>`.
- **par2s**: `spin2test/` (`Spin2Test.def`, three par2s, `parfiles_spin2test`).

## Launch (from the production AbacusAurora checkout, clean tree)

1. Copy `quijote_fiducial/{CLASS.ini,CLASS_power,CLASS_transfer,cosm.def}` to `Cosmologies/quijote_fiducial/`
   and `spin2test/` to `Simulations/spin2test/`, then commit.
2. Submit with the full code hash (a branch name resolves to the stale local branch):

   ```bash
   job/hashrun.sh -nps 8 -t 02:00 25e7b5d9b4044456c549a4f695dfe2839ed93f45 Simulations/spin2test/parfiles_spin2test -q debug-scaling
   ```

   Three sims on 8 nodes each (24 nodes). The node count and time are estimates, not measured for this box.
3. In each sim's IC log, check for "Reading external white noise" and the file stem.

## After the runs

- Matter power spectrum multipoles in redshift space (line of sight along x) at z = 2 for the three runs;
  response = [P(+300) − P(−300)] / P(0), to compare with the matter curves of the paper's Fig. 2.
- Rockstar on the z = 2 particles; full sample (> 100 particles) and the two samples split at the median
  line-of-sight shape; same response for the halo auto and halo–matter spectra (Figs. 2 and 3).
- One realization against the paper's 20: expect a noisier response at the lowest k.
