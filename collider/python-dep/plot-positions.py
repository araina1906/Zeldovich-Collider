"""Particle positions for two particle sets on the same grid: f_NL = 0 (the dump) and f_NL = 500 (the load).

    python plot-positions.py --b load-collider_nu1.2-fNL500/ic      # dump/ic vs that load, plane z = N/2
    python plot-positions.py --b <load>/ic --index 10 --region 300 300 120 --amp 30
    python plot-positions.py --b <load>/ic --out /path/to/positions.png
Run it from the run folder: --a (default dump/ic) and --par (default run.par) are taken from there.

Left panel: one z-plane of particles, x = q + amp * Psi, in a zoomed region (--region x0 y0 size, Mpc/h).
At z = 49 the displacements Psi are ~0.15 Mpc/h against a 7.8 Mpc/h grid, so they are exaggerated by
--amp (default 20) to be visible; the two sets are drawn on top of each other.
Right panel: what f_NL changes, on the whole plane. Colour: Delta delta = delta_B - delta_A (density
files); arrows: the in-plane Delta Psi = Psi_B - Psi_A (own scale, every --stride-th particle). In the
Zel'dovich approximation delta = -div Psi, so the arrows should converge on red and leave blue.

Record (src/output/output_types.h, RVZelParticle, 32 B): uint16 i, j, k = z, y, x grid index, uint16 pad,
float32 displ[3] = (z, y, x) displacement in BoxSize units (Mpc/h), float32 vel[3]. Density files hold one
float32 per particle, same order. BoxSize comes from run.par (--par).
"""
import argparse
import glob
import os
import re

import numpy as np

REC = np.dtype([("i", "<u2"), ("j", "<u2"), ("k", "<u2"), ("res", "<u2"),
                ("displ", "<f4", 3), ("vel", "<f4", 3)])


def box_size(par):
    with open(par) as f:
        for line in f:
            m = re.match(r"\s*BoxSize\s*=\s*([0-9.eE+-]+)", line)
            if m:
                return float(m.group(1))
    raise SystemExit(f"BoxSize not found in {par}")


def load(icdir):
    """displacement [z, y, x, (dz, dy, dx)] and delta [z, y, x] on the N^3 grid (NaN where missing)."""
    files = sorted(glob.glob(os.path.join(icdir, "ic", "z*", "ic_*")) or glob.glob(os.path.join(icdir, "ic_*")))
    if not files:
        raise SystemExit(f"{icdir}: no particle files found")
    parts, dens = [], []
    for f in files:
        s = os.path.basename(f).split("_")[1]
        zdir = os.path.basename(os.path.dirname(f))
        if zdir.startswith("z") and os.path.basename(os.path.dirname(os.path.dirname(f))) == "ic":
            df = os.path.join(icdir, "dens", zdir, "dens_" + s)
        else:
            df = os.path.join(icdir, "dens_" + s)
        p = np.fromfile(f, dtype=REC)
        parts.append(p)
        dens.append(np.fromfile(df, dtype="<f4") if os.path.exists(df) else np.full(p.size, np.nan, "f4"))
    p = np.concatenate(parts)
    d = np.concatenate(dens)
    N = int(max(p["i"].max(), p["j"].max(), p["k"].max())) + 1
    disp = np.full((N, N, N, 3), np.nan, dtype=np.float32)
    delta = np.full((N, N, N), np.nan, dtype=np.float32)
    disp[p["i"], p["j"], p["k"]] = p["displ"]
    delta[p["i"], p["j"], p["k"]] = d
    missing = int(np.isnan(disp[..., 0]).sum())
    print(f"{icdir}: {p.size} particles, N = {N}" + (f"; WARNING: {missing} grid points missing" if missing else ""))
    return disp, delta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default=os.path.join("dump", "ic"), help="first set (default dump/ic, f_NL = 0)")
    ap.add_argument("--b", required=True, help="second set, e.g. load-collider_nu1.2-fNL500/ic")
    ap.add_argument("--label-a", default=r"$f_{NL} = 0$ (dump)")
    ap.add_argument("--label-b", default=r"$f_{NL} = 500$ (load)")
    ap.add_argument("--index", type=int, default=None, help="z-plane (grid index, default N/2)")
    ap.add_argument("--region", type=float, nargs=3, default=[0.0, 0.0, 100.0], metavar=("X0", "Y0", "SIZE"),
                    help="zoom of the left panel, Mpc/h (default 0 0 100)")
    ap.add_argument("--amp", type=float, default=20.0, help="displacement exaggeration in the left panel (default 20)")
    ap.add_argument("--stride", type=int, default=4, help="arrow every this many particles, right panel (default 4)")
    ap.add_argument("--par", default="run.par", help="run.par, for BoxSize (default: the current folder's)")
    ap.add_argument("--out", default=None, help="save the figure here instead of showing it")
    a = ap.parse_args()

    import matplotlib
    if a.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    dA, gA = load(a.a)
    dB, gB = load(a.b)
    if dA.shape != dB.shape:
        raise SystemExit("the two sets have different N")
    N = dA.shape[0]
    L = box_size(a.par)
    h = L / N
    iz = N // 2 if a.index is None else a.index
    q = (np.arange(N) * h)                                   # grid positions, Mpc/h
    QX, QY = np.meshgrid(q, q)                               # [y, x]
    sA, sB = dA[iz], dB[iz]                                  # [y, x, (dz, dy, dx)]

    BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.8))

    # left: positions in a zoomed region, displacements x amp
    x0, y0, size = a.region
    sel = (QX >= x0) & (QX < x0 + size) & (QY >= y0) & (QY < y0 + size)
    ax1.scatter(QX[sel], QY[sel], s=6, c=GRAY, marker="+", linewidths=0.6, label="grid point")
    for s, c, lab in [(sA, BLUE, a.label_a), (sB, ORANGE, a.label_b)]:
        X = QX + a.amp * s[..., 2]
        Y = QY + a.amp * s[..., 1]
        ax1.scatter(X[sel], Y[sel], s=14, color=c, alpha=0.85, edgecolors="white", linewidths=0.4, label=lab)
    ax1.set_xlim(x0 - 2 * h, x0 + size + h)
    ax1.set_ylim(y0 - 2 * h, y0 + size + h)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x  [Mpc/h]")
    ax1.set_ylabel("y  [Mpc/h]")
    ax1.set_title(f"positions, plane z = {iz * h:.1f} Mpc/h; displacements x {a.amp:g}", fontsize=10)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # right: what changed, whole plane
    dd = gB[iz] - gA[iz]
    vmax = float(np.nanpercentile(np.abs(dd), 99.5))
    cmap = LinearSegmentedColormap.from_list("d", ["#0d3a73", "#257de0", "#efefef", "#ec4647", "#7a1515"])
    im = ax2.imshow(dd, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax, extent=[0, L, 0, L],
                    interpolation="nearest")
    st = slice(0, N, a.stride)
    U = (sB[..., 2] - sA[..., 2])[st, st]
    V = (sB[..., 1] - sA[..., 1])[st, st]
    ax2.quiver(QX[st, st] + h / 2, QY[st, st] + h / 2, U, V, color="#1a1a1a", width=0.0025, angles="xy")
    ax2.set_xlim(0, L)
    ax2.set_ylim(0, L)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x  [Mpc/h]")
    ax2.set_ylabel("y  [Mpc/h]")
    rms = float(np.sqrt(np.nanmean((sB[..., 1:] - sA[..., 1:]) ** 2)))
    ax2.set_title(r"change: arrows $\Delta\Psi$ in plane (rms %.2g Mpc/h), colour $\Delta\delta$" % rms, fontsize=10)
    ax2.add_patch(plt.Rectangle((x0, y0), size, size, fill=False, lw=0.8, ec="#1a1a1a", ls="--"))
    cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cb.set_label(r"$\Delta\delta = \delta_B - \delta_A$")
    cb.outline.set_linewidth(0.5)
    for ax in (ax1, ax2):
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)

    dpsi = np.sqrt(np.nanmean((dB - dA) ** 2)) / np.sqrt(np.nanmean(dA ** 2))
    print(f"plane z = {iz}: in-plane rms Delta Psi = {rms:.3e} Mpc/h; whole box rms(Psi_B - Psi_A)/rms(Psi_A) = {dpsi:.3e}")
    fig.tight_layout()
    if a.out:
        fig.savefig(a.out, dpi=130)
        print(f"saved {a.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
