"""Halo power-spectrum response to f_NL^{s=2} at z = 2, for the full halo sample and for the two
halves split by line-of-sight shape (the halo curves of arXiv:2609.35713 Figs. 2 and 3).

  python halo_response.py OUT_DIR ROCK_F0 ROCK_PLUS ROCK_MINUS
      ROCK_* = Rockstar output directories (out_0.list, or halos_0.*.ascii) for f = 0, +F, -F
      OUT_DIR = the directory matter_response.py wrote (needs its delta_<tag>_<space>.npy)
  env: Z (2.0), L (1000), OM (0.3175), NGRID (512), KMIN (0.01), KMAX (0.3), DK (0.01), F (300),
       NMIN (100: keep halos with more than NMIN particles),
       SPLIT (ax | axnorm | axrvir), MASSBINS (0)

Samples
  full   every halo with num_p > NMIN (the paper's "full sample").
  upper / lower   the halves above / below the median of the line-of-sight shape s, taken
         separately in each run. With MASSBINS = n > 0 the median is taken inside n equal-count
         bins of halo mass, so the two halves have the same mass distribution.

Line-of-sight shape s (the line of sight is x). Rockstar's catalogue gives the major axis of the
(weighted) shape ellipsoid as a vector A [kpc/h comoving], and the axis ratios:
  SPLIT = ax      s = |A_x|            projection of the major axis on the line of sight (default)
  SPLIT = axnorm  s = |A_x| / |A|      orientation only (cosine of the angle to the line of sight)
  SPLIT = axrvir  s = |A_x| / r_vir    projection in units of the halo radius
The paper says only that halos are split at the median line-of-sight shape from Rockstar's shape
tensor; which of these it is has been asked of the authors (see README).

Measured, for each sample, in real and redshift space (line of sight x):
  hh  halo auto spectrum (Poisson shot noise 1/nbar removed from the monopole)
  hm  halo-matter cross spectrum
and for each the response R_l = [P_l(+F) - P_l(-F)] / P_l(0) (l = 0, 2), R_4 = [..] / P_0(0),
with the numerator taken mode by mode (matched phases). Errors are the scatter between modes.

Expectation (the paper's result): the full sample shows no scale-dependent response; the two
shape-selected halves respond with opposite signs, growing towards low k (anisotropic
scale-dependent bias, ~ 1/k^2 relative to the matter response).
"""
import glob, os, sys
import numpy as np
import lss_tools as T

Z = float(os.environ.get("Z", 2.0))
L = float(os.environ.get("L", 1000.0))
OM = float(os.environ.get("OM", 0.3175))
NGRID = int(os.environ.get("NGRID", 512))
KMIN = float(os.environ.get("KMIN", 0.01))
KMAX = float(os.environ.get("KMAX", 0.3))
DK = float(os.environ.get("DK", 0.01))
F = float(os.environ.get("F", 300))
NMIN = int(os.environ.get("NMIN", 100))
SPLIT = os.environ.get("SPLIT", "ax")
MASSBINS = int(os.environ.get("MASSBINS", 0))
TAGS = ("f0", "plus", "minus")
SAMPLES = ("full", "upper", "lower")
COLS = ("num_p", "mvir", "rvir", "x", "y", "z", "vx", "A[x]", "A[y]", "A[z]")
ALIAS = {"np": "num_p"}                                   # out_N.list of older versions


def read_rockstar(d):
    """Columns COLS of every halo in a Rockstar output directory, as a dict of arrays."""
    files = sorted(glob.glob(f"{d}/out_0.list")) or sorted(glob.glob(f"{d}/halos_0.*.ascii"))
    assert files, f"no out_0.list or halos_0.*.ascii in {d}"
    parts = []
    for f in files:
        with open(f) as fp:
            names = [ALIAS.get(n.lower(), n.lower()) for n in fp.readline().lstrip("#").split()]
        idx = [names.index(c.lower()) for c in COLS]
        a = np.loadtxt(f, usecols=idx, ndmin=2)
        if a.size:
            parts.append(a)
    a = np.concatenate(parts)
    return {c: a[:, i] for i, c in enumerate(COLS)}, files


def los_shape(h):
    ax = np.abs(h["A[x]"])
    if SPLIT == "ax":
        return ax
    if SPLIT == "axnorm":
        return ax / np.maximum(np.sqrt(h["A[x]"] ** 2 + h["A[y]"] ** 2 + h["A[z]"] ** 2), 1e-30)
    if SPLIT == "axrvir":
        return ax / np.maximum(h["rvir"], 1e-30)
    raise SystemExit(f"unknown SPLIT = {SPLIT}")


def split_upper(s, mass):
    """Boolean mask of the halos above the median of s (within mass bins if MASSBINS > 0)."""
    if MASSBINS <= 0:
        return s > np.median(s)
    up = np.zeros(len(s), bool)
    order = np.argsort(mass, kind="stable")
    for chunk in np.array_split(order, MASSBINS):
        up[chunk] = s[chunk] > np.median(s[chunk])
    return up


def fields(h, mask, shift):
    """delta_k in real and redshift space of the halos in mask, and their Poisson shot noise."""
    pos = np.column_stack([h["x"][mask], h["y"][mask], h["z"][mask]])
    out = {}
    for sp, v in (("real", None), ("zs", h["vx"][mask])):
        g = np.zeros((NGRID,) * 3)
        T.cic_add(g, pos, L, v, shift if v is not None else 0.0)
        out[sp] = T.to_delta_k(g)
    return out, L ** 3 / mask.sum()


def main():
    out, rock = sys.argv[1], sys.argv[2:5]
    shift = T.rsd_shift(Z, OM)
    B = T.Binner(NGRID, L, KMIN, KMAX, DK)
    dk, shot = {}, {}
    for tag, d in zip(TAGS, rock):
        h, files = read_rockstar(d)
        keep = h["num_p"] > NMIN
        h = {c: v[keep] for c, v in h.items()}
        s = los_shape(h)
        up = split_upper(s, h["mvir"])
        masks = {"full": np.ones(len(s), bool), "upper": up, "lower": ~up}
        print(f"{tag}: {len(files)} file(s), {keep.sum()} halos with num_p > {NMIN} "
              f"(nbar = {keep.sum() / L ** 3:.3e} (h/Mpc)^3), median {SPLIT} = {np.median(s):.3f}; "
              f"mean log10 M: upper {np.log10(h['mvir'][up]).mean():.3f}, lower {np.log10(h['mvir'][~up]).mean():.3f}")
        for sm in SAMPLES:
            dk[tag, sm], shot[tag, sm] = fields(h, masks[sm], shift)
    matter = {(tag, sp): np.load(f"{out}/delta_{tag}_{sp}.npy") for tag in TAGS for sp in ("real", "zs")}
    assert matter["f0", "real"].shape == (NGRID, NGRID, NGRID // 2 + 1), "matter grids were made with another NGRID"

    res = {}
    for sm in SAMPLES:
        for sp in ("real", "zs"):
            X = {tag: B.power(dk[tag, sm][sp]) for tag in TAGS}
            res["hh", sm, sp] = T.response(B, X["f0"], X["plus"], X["minus"],
                                           shot["f0", sm], shot["plus", sm], shot["minus", sm])
            X = {tag: B.power(dk[tag, sm][sp], matter[tag, sp]) for tag in TAGS}
            res["hm", sm, sp] = T.response(B, X["f0"], X["plus"], X["minus"])
    for sm in SAMPLES:
        cols, names = [B.k, B.nmodes], ["k", "Nmodes"]
        for kind in ("hh", "hm"):
            for sp in ("real", "zs"):
                for l in (0, 2, 4):
                    r, e, p = res[kind, sm, sp][l]
                    cols += [p, r, e]
                    names += [f"P{l}_{kind}_{sp}(f=0)", f"R{l}_{kind}_{sp}", "err"]
        np.savetxt(f"{out}/halo_response_{sm}_{SPLIT}.txt", np.column_stack(cols), fmt="%.6e",
                   header=f"z = {Z:g}, f = +-{F:g}, sample {sm}, num_p > {NMIN}, SPLIT = {SPLIT}, MASSBINS = {MASSBINS}, "
                          f"NGRID = {NGRID}; R_l = [P_l(+) - P_l(-)] / P_l(0) (l = 4: / P_0(0)); line of sight x\n"
                          + "  ".join(names))
    print("\nhalo-matter cross spectrum, redshift space:  R0 and R2 (+- error)")
    print("    k     " + "".join(f"  {sm + ' R0':>18s}  {sm + ' R2':>18s}" for sm in SAMPLES))
    for i in range(B.nb):
        line = f" {B.k[i]:.4f}  "
        for sm in SAMPLES:
            r = res["hm", sm, "zs"]
            line += f"  {r[0][0][i]:+.4f} +- {r[0][1][i]:.4f}  {r[2][0][i]:+.4f} +- {r[2][1][i]:.4f}"
        print(line)
    plot(B, res, f"{out}/halo_response_{SPLIT}.png")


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
    fig, ax = plt.subplots(2, 3, figsize=(20, 11), sharex=True)
    color = {"full": "0.3", "upper": "C3", "lower": "C0"}
    label = {"full": "full sample", "upper": "upper half (long along the line of sight)",
             "lower": "lower half"}
    for row, (kind, name) in enumerate((("hh", "halo auto"), ("hm", "halo-matter cross"))):
        for col, l in enumerate((0, 2, 4)):
            a = ax[row, col]
            for sm in SAMPLES:
                r, e, _ = res[kind, sm, "zs"][l]
                a.errorbar(B.k, r, e, fmt="o-", ms=3, color=color[sm], label=label[sm])
            a.axhline(0, color="0.6", lw=0.8)
            a.set_xscale("log")
            a.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5])
            a.set_xticks([], minor=True)
            a.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5"])
            a.set_xlim(0.8 * B.k[0], 1.1 * B.k[-1])
            a.set_title(rf"{name}, $\ell={l}$")
            if row == 1:
                a.set_xlabel(r"$k$ [$h$/Mpc]")
            if col == 0:
                a.set_ylabel(rf"$[P_\ell(+{F:g})-P_\ell(-{F:g})]/P_\ell(0)$")
    ax[0, 0].legend()
    fig.suptitle(rf"spin2_PNG test box, $z={Z:g}$, redshift space: halos with more than {NMIN} particles, "
                 f"split by line-of-sight shape ({SPLIT})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
