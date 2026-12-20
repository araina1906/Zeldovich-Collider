"""
Hybrid-binned QSF kernel table for one nu: step 2 of the collider IC pipeline.

    J tables (generate-qsf-kernel.py) -> K(k1, k2, k3) = ICutils.qsf_kernel  -> this script -> .npz
                                                                              -> MPI quadratic field

The hybrid basis (ICutils.hybrid_table / hybrid_K) approximates the kernel as

    K(k1, k2, k3) ~ sum_{a, b} psi_a(k1) psi_b(k2) sum_{p=0..3} alpha[p, a, b, l] u^p,
    l = bin of k3,   u = (ln k3 - ln c_l) / (ln e_{l+1} - ln e_l)  in [-1/2, 1/2],

with psi_a the cubic Lagrange basis in ln k on the geometric bin centres c (end treatment `ends`)
and a per-bin cubic in u on the output leg. alpha has shape (4, Nb, Nb, Nb), index order
[p, a, b, l], and is symmetric in (a, b). This is the `alpha` that
ICutils.quadratic_term(..., basis="hybrid") takes.

The kernel depends only on ratios of k, so alpha depends only on the ratios of the edges. The
edges themselves are stored in absolute units: the IC code compares them with |k| = (2 pi / L)|n|,
so give kmin, kmax in the units of 1 / BoxSize (h/Mpc for a box in Mpc/h).

Band. Modes outside [edges[0], edges[-1]) drop out of Q on every leg. Either give the band
directly (--kmin, --kmax), or give the box (--box, --N) and the band covers every mode of the
Zeldovich dump: k_f up to k_Nyq / kcut (the dump's ZD_k_cutoff sphere), widened by --margin so
that no mode sits exactly on an edge. kmax/kmin must fit in the J table (k_max/k_min = 6250 for
the Nb = 60 tables in collider/data/qsf-J, or $COLLIDER_QSF_J).

Run (in the collider env, collider/README.md), from the run file or from options (options override the file):
    python make-collider-table.py run.par
    python make-collider-table.py --nu 2.0j --Nb 30 --box 8000 --N 12000     # production band
    python make-collider-table.py --nu 0.6 --Nb 20 --box 2000 --N 64         # small local test
    python make-collider-table.py --nu 2.0j --Nb 20 --kmin 0.003 --kmax 1.6

Several models: list them (run file: Collider_nu = "1.2 2.2j 3j"; options: --nu 1.2 2.2j 3j) and
one table is written per nu, all on the same bins, as Collider_MPI needs to run them
together.

Run-file keys (zpng_io.RUN_KEYS): Collider_nu, Collider_Nb, BoxSize, NP (= N^3), ZD_k_cutoff,
Collider_margin, Collider_kmin / Collider_kmax (optional: the band directly), Collider_slopes,
Collider_ends, Collider_table (the outputs, one per nu or a template with {nu}; default
table_nu<tag>_Nb<Nb>.npz next to the run file).

Output without a run file (default): data/collider-tables/qsf_hybrid_nu{nu}_Nb{Nb}_kmin{kmin}_kmax{kmax}.npz with
    alpha (4, Nb, Nb, Nb), edges (Nb+1,), centres (Nb,), and metadata (nu, m, ends, slopes, eps,
    kmin, kmax, box, N, kcut, margin, J_file, created, layout) plus, unless --no-check, the
    accuracy of the table against qsf_kernel on random closed triangles (check_*).

Every .npz gets a binary twin with the same stem and the extension .bin (alpha, edges, Nb, ends,
nu, box, N: the format is in zpng_io.py), which the C pass (Zeldovich-PNG/src/collider) reads.
For tables made before the .bin existed:
    python make-collider-table.py --convert T1.npz T2.npz ...
"""


import argparse
import datetime
import os
import time

import numpy as np

import ICutils as ic
import zpng_io as zio


TABLE_FOLDER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "collider-tables"))

LAYOUT = ("K(k1,k2,k3) ~ sum_ab psi_a(k1) psi_b(k2) sum_p alpha[p,a,b,l] u^p; l = bin of k3, "
          "u = (ln k3 - ln centres[l]) / (ln edges[l+1] - ln edges[l]); psi = cubic Lagrange in ln k "
          "on centres (ICutils.lagrange_weights, ends as stored); zero for k3 outside [edges[0], edges[-1])")


nu_tag = zio.nu_tag


def band_from_box(box, N, kcut=1.0, margin=1e-3):

    """Band covering every mode of an N^3 Zeldovich dump in a box of side `box`: from the
    fundamental k_f = 2 pi / box up to k_Nyq / kcut, each widened by the relative margin."""

    kf = 2 * np.pi / box
    kNyq = np.pi * N / box
    return kf * (1 - margin), kNyq / kcut * (1 + margin)


def make_table(nu, Nb, kmin, kmax, slopes="exact", ends="clamp", eps=1e-5):

    """alpha (4, Nb, Nb, Nb), edges and centres of the hybrid-binned QSF kernel for index nu."""

    spline, F11, r_min = ic.qsf_spline(nu)               # loads the J table (error if missing)
    if (kmax / kmin) * np.exp(eps) > 1 / r_min:
        raise ValueError(f"kmax/kmin = {kmax / kmin:.4g} is wider than the J table for nu = {complex(nu)} "
                         f"allows ({1 / r_min:.4g}, less the slope step); narrow the band or rebuild the J table")

    edges, centres = ic.log_bins(kmin, kmax, Nb)
    K = lambda k1, k2, k3: ic.qsf_kernel(nu, k1, k2, k3)
    alpha = ic.hybrid_table(K, edges, slopes=slopes, eps=eps)
    return alpha, edges, centres


def check_table(nu, alpha, edges, ends="clamp", ntri=200_000, seed=0):

    """Compare the hybrid kernel with qsf_kernel on random closed triangles in the band.

    Legs are drawn log-uniform in [edges[0], edges[-1]). Returns a dict of relative RMS errors
    (RMS of the difference over RMS of K) for all triangles and for the interior ones (every leg
    between the first and last bin centre, i.e. away from the clamped band ends), the largest
    absolute error, and the number of triangles used."""

    rng = np.random.default_rng(seed)
    centres = np.sqrt(edges[:-1] * edges[1:])
    lo, hi = np.log(edges[0]), np.log(edges[-1])

    k1, k2, k3 = np.exp(rng.uniform(lo, hi, (3, 4 * ntri)))
    keep = ic.triangle_mask(k1, k2, k3)
    k1, k2, k3 = k1[keep][:ntri], k2[keep][:ntri], k3[keep][:ntri]

    K_true = ic.qsf_kernel(nu, k1, k2, k3)
    K_hyb = ic.hybrid_K(edges, alpha, ends=ends)(k1, k2, k3)
    err = K_hyb - K_true

    inner = np.all([(k >= centres[0]) & (k <= centres[-1]) for k in (k1, k2, k3)], axis=0)
    rel = lambda m: np.sqrt(np.mean(err[m]**2) / np.mean(K_true[m]**2))
    return dict(check_rel_rms=rel(slice(None)), check_rel_rms_interior=rel(inner),
                check_max_abs=np.max(np.abs(err)), check_ntri=k1.size, check_ntri_interior=int(inner.sum()))


def default_path(nu, Nb, kmin, kmax, folder=TABLE_FOLDER):

    return os.path.join(folder, f"qsf_hybrid_nu{nu_tag(nu)}_Nb{Nb}_kmin{kmin:.4g}_kmax{kmax:.4g}.npz")


def main():

    ap = argparse.ArgumentParser(description="Hybrid-binned QSF kernel tables (alpha), one .npz per nu.")
    ap.add_argument("par", nargs="?", help="run file (.par); the options below override its values")
    ap.add_argument("--nu", nargs="+",
                    help="QSF index, or several (one table each): real for light fields (0.6), imaginary "
                         "for heavy ones (2.0j); each must have a J table in collider/data/qsf-J or $COLLIDER_QSF_J (run file: Collider_nu)")
    ap.add_argument("--Nb", type=int, help="number of log bins, >= 4 (run file: Collider_Nb)")
    ap.add_argument("--kmin", type=float, help="lower band edge, in units of 1/BoxSize (run file: Collider_kmin)")
    ap.add_argument("--kmax", type=float, help="upper band edge, in units of 1/BoxSize (run file: Collider_kmax)")
    ap.add_argument("--box", type=float, help="BoxSize: the band from the grid unless kmin, kmax are given "
                                              "(run file: BoxSize)")
    ap.add_argument("--N", type=int, help="grid size per side, with the box (run file: NP = N^3)")
    ap.add_argument("--kcut", type=float,
                    help="the dump's ZD_k_cutoff: modes up to k_Nyq / kcut are kept (run file: ZD_k_cutoff; default 1)")
    ap.add_argument("--margin", type=float,
                    help="relative widening of the band from the box, so no mode sits on an edge "
                         "(run file: Collider_margin; default 1e-3)")
    ap.add_argument("--slopes", choices=["exact", "fd"],
                    help="output-leg edge slopes: exact or fd (paper / Aarambam) (run file: Collider_slopes; default exact)")
    ap.add_argument("--ends", choices=["clamp", "extrapolate"],
                    help="Lagrange end treatment, stored for the IC code (run file: Collider_ends; default clamp)")
    ap.add_argument("--eps", type=float, default=1e-5, help="step in ln k3 for the exact slopes")
    ap.add_argument("--no-check", action="store_true", help="skip the accuracy check against qsf_kernel")
    ap.add_argument("--convert", nargs="+", metavar="NPZ",
                    help="only write the .bin twin of existing .npz tables, then stop (nothing else is read)")
    ap.add_argument("--out", nargs="+",
                    help="output .npz, one per nu, or one template with {nu} (run file: Collider_table; default "
                         "table_nu<tag>_Nb<Nb>.npz next to the run file, or without one "
                         "data/collider-tables/qsf_hybrid_nu..._Nb..._kmin..._kmax....npz)")
    args = ap.parse_args()

    if args.convert:
        for npz in args.convert:
            try:
                out = zio.table_npz_to_bin(npz)
            except (OSError, ValueError, KeyError) as e:
                ap.error(f"--convert {npz}: {e}")
            print(f"wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB)")
        return

    try:
        cfg = zio.run_params(args.par) if args.par else {}
    except (OSError, ValueError) as e:
        ap.error(str(e))
    pick = lambda opt, key, default=None: opt if opt is not None else (cfg.get(key) if cfg.get(key) is not None else default)
    try:
        nus = zio.nu_list(args.nu) if args.nu else cfg.get("Collider_nu")
    except ValueError as e:
        ap.error(f"--nu: {e}")
    Nb = pick(args.Nb, "Collider_Nb")
    kmin, kmax = pick(args.kmin, "Collider_kmin"), pick(args.kmax, "Collider_kmax")
    box, N = pick(args.box, "BoxSize"), pick(args.N, "N")
    kcut, margin = pick(args.kcut, "ZD_k_cutoff", 1.0), pick(args.margin, "Collider_margin", 1e-3)
    slopes, ends = pick(args.slopes, "Collider_slopes", "exact"), pick(args.ends, "Collider_ends", "clamp")

    if nus is None or Nb is None:
        ap.error("need nu and Nb: Collider_nu and Collider_Nb in the run file, or --nu and --Nb")
    if Nb < 4:
        ap.error("the cubic Lagrange basis needs Nb >= 4")
    if (kmin is None) != (kmax is None):
        ap.error("kmin and kmax go together")
    if kmin is None and (box is None or N is None):
        ap.error("need the band: kmin and kmax, or the box and N (BoxSize and NP in the run file)")
    if (box is None) != (N is None):
        ap.error("the box and N go together")

    if kmin is None:
        kmin, kmax = band_from_box(box, N, kcut, margin)
    if not 0 < kmin < kmax:
        ap.error(f"need 0 < kmin < kmax, got kmin = {kmin}, kmax = {kmax}")

    try:
        if args.out:
            outs = zio.per_nu(args.out, nus, "--out")
        elif cfg.get("Collider_table") and args.nu is None:
            outs = cfg["Collider_table"]
        elif cfg:
            outs = [os.path.join(cfg["par_dir"], f"table_nu{nu_tag(nu)}_Nb{Nb}.npz") for nu in nus]
        else:
            outs = [default_path(nu, Nb, kmin, kmax) for nu in nus]
    except ValueError as e:
        ap.error(str(e))
    if len(set(map(os.path.abspath, outs))) != len(outs):
        ap.error(f"two models would write the same table: {outs}")

    for nu, out in zip(nus, outs):
        J = ic.load_qsf_J(nu)
        print(f"nu = {nu_tag(nu)} (m = {float(J['m']):.4g} H), Nb = {Nb}, "
              f"band [{kmin:.6g}, {kmax:.6g}] (kmax/kmin = {kmax / kmin:.4g}), slopes = {slopes}, ends = {ends}")

        t0 = time.perf_counter()
        alpha, edges, centres = make_table(nu, Nb, kmin, kmax, slopes, ends, args.eps)
        print(f"  alpha {alpha.shape} built in {time.perf_counter() - t0:.2f} s; "
              f"symmetric in (a, b): {np.array_equal(alpha, alpha.transpose(0, 2, 1, 3))}")

        check = {}
        if not args.no_check:
            t0 = time.perf_counter()
            check = check_table(nu, alpha, edges, ends)
            print(f"  check on {check['check_ntri']} closed triangles ({time.perf_counter() - t0:.2f} s): "
                  f"relative RMS error {check['check_rel_rms']:.3g} "
                  f"(interior, {check['check_ntri_interior']} triangles: {check['check_rel_rms_interior']:.3g}), "
                  f"max |error| {check['check_max_abs']:.3g}")

        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        np.savez(out, alpha=alpha, edges=edges, centres=centres,
                 kernel="qsf", basis="hybrid", nu=nu, m=float(J["m"]), Nb=Nb,
                 kmin=kmin, kmax=kmax, box=np.nan if box is None else box,
                 N=0 if N is None else N, kcut=kcut, margin=margin,
                 slopes=slopes, ends=ends, eps=args.eps,
                 run_file=os.path.abspath(args.par) if args.par else "",
                 J_file=os.path.abspath(ic.qsf_J_file(nu)), layout=LAYOUT,
                 created=datetime.datetime.now().isoformat(timespec="seconds"), **check)
        print(f"  saved {out} ({os.path.getsize(out) / 1e6:.2f} MB)")
        out_bin = zio.table_bin_path(out)
        zio.write_table_bin(out_bin, alpha, edges, ends, nu, box=np.nan if box is None else box,
                            N=0 if N is None else N, kernel="qsf")
        print(f"  saved {out_bin} (for the C pass)")

if __name__ == "__main__":
    main()
