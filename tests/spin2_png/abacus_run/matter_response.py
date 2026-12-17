"""Matter power-spectrum response to f_NL^{s=2} at z = 2 for the spin2_PNG test box
(the matter curves of arXiv:2609.35713 Fig. 2).

  python matter_response.py density  OUT_DIR TAG RUN_DIR     TAG = f0 | plus | minus
  python matter_response.py response OUT_DIR
      RUN_DIR = Abacus output directory (the one holding subsamples/z2.000/)
  env: Z (2.0), NGRID (512), KMIN (0.01), KMAX (0.5), DK (0.01), STRIDE (1: every particle),
       F (300), NPROC (8: files read in parallel)

density (once per run; the three runs can go in parallel)
  Reads every particle of the z = Z "all" time slice, CIC-assigns them to an NGRID^3 mesh twice
  (real space, and redshift space with the line of sight along x), Fourier transforms, and saves
  OUT_DIR/delta_<TAG>_<real|zs>.npy. halo_response.py uses the same files for the cross spectra.

response
  Measures the multipoles P_0, P_2, P_4 about the x axis and the paper's response,
      R_l(k) = [P_l(+F) - P_l(-F)] / P_l(0)   (l = 0, 2),     R_4 = [P_4(+F) - P_4(-F)] / P_0(0),
  with the numerator taken mode by mode: the three runs share phases, so cosmic variance largely
  cancels in it. The quoted error is the scatter between modes in each bin.
  Writes OUT_DIR/matter_response.txt and .png.

Expectation: the matter field has no O(f) response at tree level (the primordial bispectrum only
enters P through loops), so R_l should be consistent with zero on large scales and grow slowly with
k. This is the null test; the signal is in the orientation-selected halo samples.
"""
import glob, multiprocessing, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

Z = float(os.environ.get("Z", 2.0))
NGRID = int(os.environ.get("NGRID", 512))
KMIN = float(os.environ.get("KMIN", 0.01))
KMAX = float(os.environ.get("KMAX", 0.5))
DK = float(os.environ.get("DK", 0.01))
STRIDE = int(os.environ.get("STRIDE", 1))
F = float(os.environ.get("F", 300))
NPROC = int(os.environ.get("NPROC", 8))
TAGS = ("f0", "plus", "minus")


def _one_file(args):
    """Worker: CIC grids (real, redshift space) of one particle file."""
    f, L, shift, nthreads, ppd = args
    import numba
    from abacusnbody.data.read_abacus import read_asdf
    import lss_tools as T
    numba.set_num_threads(max(1, min(nthreads, numba.config.NUMBA_NUM_THREADS)))
    t = read_asdf(f, load=("pos", "vel", "pid"))
    # The "all" slice also holds MAP tracer entries: their Lagrangian index (pid) has a component
    # outside 0 .. ppd-1. Keep the dark-matter particles only; the count is checked against NP.
    dm = (np.asarray(t["pid"]) < ppd).all(axis=1)
    pos = np.asarray(t["pos"])[dm][::STRIDE] + 0.5 * L            # files hold [-L/2, L/2)
    vx = np.ascontiguousarray(np.asarray(t["vel"])[dm][::STRIDE, 0])
    real = np.zeros((NGRID,) * 3)
    zsp = np.zeros((NGRID,) * 3)
    T.cic_add(real, pos, L)
    T.cic_add(zsp, pos, L, vx, shift)
    return len(pos), real.astype(np.float32), zsp.astype(np.float32)


def density(out, tag, run):
    import asdf
    import lss_tools as T
    files = sorted(glob.glob(f"{run}/subsamples/z{Z:.3f}/**/*.asdf", recursive=True))
    assert files, f"no z{Z:.3f} particle files under {run}/subsamples"
    with asdf.open(files[0]) as af:
        hdr = dict(af["header"])
    L, Om = float(hdr["BoxSize"]), float(hdr["Omega_M"])
    shift = T.rsd_shift(Z, Om)
    ppd = int(round(int(hdr["NP"]) ** (1.0 / 3.0)))
    nproc = max(1, min(NPROC, len(files)))
    nthreads = max(1, (os.cpu_count() or 8) // nproc)
    real = np.zeros((NGRID,) * 3)
    zsp = np.zeros((NGRID,) * 3)
    npart, t0 = 0, time.time()
    # spawn, not fork: the parent already holds library threads, and a forked child can deadlock on them
    with ProcessPoolExecutor(nproc, mp_context=multiprocessing.get_context("spawn")) as ex:
        for i, (n, r, s) in enumerate(ex.map(_one_file, [(f, L, shift, nthreads, ppd) for f in files])):
            real += r
            zsp += s
            npart += n
            print(f"    {i + 1}/{len(files)} files, {npart} particles, {time.time() - t0:.0f} s", flush=True)
    print(f"  {tag}: {os.path.basename(run.rstrip('/'))}: {npart} particles (NP = {hdr['NP']}, stride {STRIDE}), "
          f"L = {L:g}, Omega_M = {Om}, RSD shift = {shift:.5f} Mpc/h per km/s")
    assert STRIDE > 1 or npart == int(hdr["NP"]), "particle count does not match NP"
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/delta_{tag}_real.npy", T.to_delta_k(real))
    np.save(f"{out}/delta_{tag}_zs.npy", T.to_delta_k(zsp))
    np.save(f"{out}/box_{tag}.npy", np.array([L, Om]))


def respond(out):
    import lss_tools as T
    L = float(np.load(f"{out}/box_f0.npy")[0])
    dk = {tag: {sp: np.load(f"{out}/delta_{tag}_{sp}.npy") for sp in ("real", "zs")} for tag in TAGS}
    B = T.Binner(NGRID, L, KMIN, KMAX, DK)
    cols, names = [B.k, B.nmodes], ["k", "Nmodes"]
    res = {}
    for sp in ("real", "zs"):
        X = {tag: B.power(dk[tag][sp]) for tag in TAGS}
        res[sp] = T.response(B, X["f0"], X["plus"], X["minus"])
        for l in (0, 2, 4):
            r, e, p = res[sp][l]
            cols += [p, r, e]
            names += [f"P{l}_{sp}(f=0)", f"R{l}_{sp}", f"err"]
    np.savetxt(f"{out}/matter_response.txt", np.column_stack(cols), fmt="%.6e",
               header=f"z = {Z:g}, f = +-{F:g}, NGRID = {NGRID}, stride {STRIDE}; R_l = [P_l(+) - P_l(-)] / P_l(0) "
                      f"(l = 4: / P_0(0)); line of sight x\n" + "  ".join(names))
    print("\n   k      Nmodes   real: R0 +- err          zs: R0 +- err         zs: R2 +- err         zs: R4 +- err")
    for i in range(B.nb):
        a, b, c, d = res["real"][0], res["zs"][0], res["zs"][2], res["zs"][4]
        print(f" {B.k[i]:.4f} {B.nmodes[i]:8.0f}  {a[0][i]:+.5f} {a[1][i]:.5f}   {b[0][i]:+.5f} {b[1][i]:.5f}"
              f"   {c[0][i]:+.5f} {c[1][i]:.5f}   {d[0][i]:+.5f} {d[1][i]:.5f}")
    plot(B, res, f"{out}/matter_response.png")


def main():
    if sys.argv[1] == "density":
        density(*sys.argv[2:5])
    elif sys.argv[1] == "response":
        respond(sys.argv[2])
    else:
        raise SystemExit(__doc__)


def plot(B, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        sys.path.insert(0, os.path.expanduser("~/InitialConditions/hackAurora"))
        from plot_style import apply_plot_style
        apply_plot_style("fresco")
    except Exception:
        pass
    fig, ax = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for a, sp, title in zip(ax, ("real", "zs"), ("real space", "redshift space (line of sight x)")):
        for l, c in zip((0, 2, 4), ("C0", "C1", "C2")):
            if sp == "real" and l > 0:
                continue
            r, e, _ = res[sp][l]
            a.errorbar(B.k, r, e, fmt="o-", ms=3, color=c, label=rf"$\ell={l}$")
        a.axhline(0, color="0.6", lw=0.8)
        a.set_xscale("log")
        a.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5])
        a.set_xticks([], minor=True)
        a.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
        a.set_xlim(0.8 * B.k[0], 1.1 * B.k[-1])
        a.set_xlabel(r"$k$ [$h$/Mpc]")
        a.set_title(f"matter, {title}")
        a.legend()
    ax[0].set_ylabel(rf"$[P_\ell(+{F:g})-P_\ell(-{F:g})]/P_\ell(0)$")
    fig.suptitle(rf"spin2_PNG test box, $z={Z:g}$: matter response (expected: consistent with zero at low $k$)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
