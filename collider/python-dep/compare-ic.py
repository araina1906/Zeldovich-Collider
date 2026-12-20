"""Compare two Zeldovich_MPI particle sets (ICFormat RVZel), particle by particle.

    python compare-ic.py <IC_dir_A> <IC_dir_B> N

<IC_dir> is the run's InitialConditionsDirectory. Both file layouts are read:
    mode 3/4 with z-groups:  <IC_dir>/ic/z###/ic_<s>_z###   (+ <IC_dir>/dens/z###/dens_<s>)
    mode 3, NumZRanks = 1:   <IC_dir>/ic_<s>                (+ <IC_dir>/dens_<s>)
Record (src/output/output_types.h, RVZelParticle, 32 B): uint16 i, j, k (= z, y, x grid index),
uint16 reserved (0), float32 displ[3], float32 vel[3]. Density files: one float32 per particle,
same order. Particles are matched by grid index, so file layout and rank count do not matter.

Prints, per component, the rms, max |diff|, rms diff / rms and the fraction of bit-identical
values. A set with fewer than N^3 particles (or duplicates) is reported; then only the particles
present in both sets are compared.
"""
import glob
import os
import sys

import numpy as np

REC = np.dtype([("i", "<u2"), ("j", "<u2"), ("k", "<u2"), ("res", "<u2"),
                ("displ", "<f4", 3), ("vel", "<f4", 3)])
assert REC.itemsize == 32


def load(icdir, N):
    files = sorted(glob.glob(os.path.join(icdir, "ic", "z*", "ic_*"))
                   or glob.glob(os.path.join(icdir, "ic_*")))
    if not files:
        sys.exit(f"{icdir}: no particle files found")
    parts, dens = [], []
    for f in files:
        if os.path.getsize(f) % REC.itemsize:
            sys.exit(f"{f}: size is not a multiple of {REC.itemsize} bytes")
        p = np.fromfile(f, dtype=REC)
        parts.append(p)
        s = os.path.basename(f).split("_")[1]
        zdir = os.path.basename(os.path.dirname(f))       # z### for the z-group layout
        if zdir.startswith("z") and os.path.basename(os.path.dirname(os.path.dirname(f))) == "ic":
            df = os.path.join(icdir, "dens", zdir, "dens_" + s)   # <IC_dir>/dens/z###/dens_<s>
        else:
            df = os.path.join(icdir, "dens_" + s)                 # <IC_dir>/dens_<s>
        df = os.path.normpath(df)
        d = np.fromfile(df, dtype="<f4") if os.path.exists(df) else None
        if d is not None and d.size != p.size:
            sys.exit(f"{df}: {d.size} densities for {p.size} particles")
        dens.append(d)
    p = np.concatenate(parts)
    d = np.concatenate(dens) if all(x is not None for x in dens) else None
    lin = (p["i"].astype(np.int64) * N + p["j"]) * N + p["k"]
    order = np.argsort(lin, kind="stable")
    lin = lin[order]
    n_empty = sum(os.path.getsize(f) == 0 for f in files)
    print(f"{icdir}: {len(files)} files ({n_empty} empty), {p.size} particles")
    if np.unique(lin).size != lin.size:
        print(f"  WARNING: duplicate particles")
    if p.size != N**3:
        print(f"  WARNING: {p.size} particles, expected N^3 = {N**3}")
    if not np.all(p["res"] == 0):
        print("  WARNING: nonzero padding word")
    return p[order], (d[order] if d is not None else None), lin


def stats(name, a, b):
    a = a.astype(np.float64)
    diff = b.astype(np.float64) - a
    rms = np.sqrt(np.mean(a**2))
    print(f"  {name:6s} rms={rms:.4e}  max|diff|={np.abs(diff).max():.3e}  "
          f"rms diff / rms={np.sqrt(np.mean(diff**2)) / rms:.3e}  identical={np.mean(diff == 0):.4f}")


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    A, B, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
    pA, dA, lA = load(A, N)
    pB, dB, lB = load(B, N)
    common, iA, iB = np.intersect1d(lA, lB, assume_unique=True, return_indices=True)
    print(f"compared: {common.size} particles present in both")
    pA, pB = pA[iA], pB[iB]
    for ax in range(3):
        stats(f"displ{ax}", pA["displ"][:, ax], pB["displ"][:, ax])
    for ax in range(3):
        stats(f"vel{ax}", pA["vel"][:, ax], pB["vel"][:, ax])
    if dA is not None and dB is not None:
        stats("dens", dA[iA], dB[iB])
    else:
        print("  density files not found in both sets: not compared")


if __name__ == "__main__":
    main()
