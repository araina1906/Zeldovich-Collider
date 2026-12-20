"""
Check the step-1 Gaussian potential of a run folder: a Zeldovich_MPI dump or a mock from
make-gaussian-slices.py (not in this repository).

Reads <ZD_PNG_DIR>/Phi_gaussian_y.{y}, y = 0 ... N/2, as written (no fix-ups), and prints

  1. the mode mask: which modes are zero, against the dump's rule (k = 0, any index at N/2, and
     |n|^2 >= (N/2)^2 / ZD_k_cutoff^2). A Zeldovich dump has exactly these zero; a mock keeps them all;
  2. how far plane y = 0 is from Hermitian within itself. A raw Zeldovich dump is NOT Hermitian there
     (it is written before Zeldovich's own self-conjugate fix-up); Collider_MPI repairs it on
     read, as Kernel_MPI does. A mock is exactly Hermitian;
  3. the shell-averaged power <|phi_k|^2> L^3 / P_Phi(k) in log bins of k, which should be 1 within
     about 1/sqrt(modes) per bin (phi_k = fftn(phi_x) / N^3, <|phi_k|^2> = P_Phi(k) / L^3).

The theory P_Phi(k) is picked from run.par:
  - Zeldovich dump (CPD and ZD_Pk_primordial_filename switched on): (9/25) P_zeta(k) from the CLASS file,
    interpolated in (ln k, ln P), with ZD_Pk_scale applied as Zeldovich does (k *= s, P /= s^3);
  - otherwise the mock: Mock_A k^-3 (k / Mock_kpivot)^(ZD_n_s - 1).

Run (in the collider env, collider/README.md):
    python check-gaussian-slices.py <run folder>
    python check-gaussian-slices.py <run folder> --nbins 20

Holds the N/2 + 1 planes in memory: about 8 N^3 bytes (17 MB at N = 128).
"""


import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zpng_io as zio


def check_slices(folder, P_theory, nbins=12):

    """Print the mask, the y = 0 Hermitian error and the shell-averaged power ratio for a run folder.
    P_theory(k) is P_Phi in the units of BoxSize (k in 1/BoxSize). Returns the planes, [y, z, x]."""

    cfg = zio.run_params(os.path.join(folder, "run.par"))
    L, png = cfg["BoxSize"], cfg["ZD_PNG_DIR"]                      # run_params gives ZD_PNG_DIR as a full path
    N, _ = zio.detect_slice(zio.phi_path(png, 0))
    planes = np.array([zio.read_slice(zio.phi_path(png, y), N) for y in range(N // 2 + 1)])    # [y, z, x]

    n = np.fft.fftfreq(N, 1 / N)
    ny, nz, nx = np.meshgrid(np.arange(N // 2 + 1), n, n, indexing="ij")
    n2 = nx**2 + ny**2 + nz**2
    k = 2 * np.pi / L * np.sqrt(n2)
    zeroed = ((n2 == 0) | (np.abs(nx) == N // 2) | (np.abs(ny) == N // 2) | (np.abs(nz) == N // 2)
              | (n2 >= (N // 2)**2 / cfg["ZD_k_cutoff"]**2))
    print(f"N = {N}, BoxSize = {L:g}: modes expected zero {zeroed.sum()}, of which nonzero "
          f"{np.count_nonzero(planes[zeroed])}; other modes that are zero: {np.count_nonzero(planes[~zeroed] == 0)}")

    P0 = planes[0]
    m = (-np.arange(N)) % N
    herm = np.abs(P0 - np.conj(P0[np.ix_(m, m)])).max() / np.abs(P0).max()
    print(f"plane y = 0 as written: max |P(z,x) - conj P(-z,-x)| / max|P| = {herm:.2e}  "
          f"(a raw Zeldovich dump is not Hermitian here)")

    keep = ~zeroed
    edges = np.geomspace(k[keep].min(), k[keep].max() * 1.0001, nbins + 1)
    idx = np.digitize(k[keep], edges) - 1
    ratio = (np.abs(planes[keep])**2 * L**3) / P_theory(k[keep])
    print("   k range (1/BoxSize)      modes   <|phi|^2> L^3 / P_theory   (expected 1 within ~1/sqrt(modes))")
    for b in range(nbins):
        s = idx == b
        if s.any():
            print(f"  {edges[b]:.4f} - {edges[b + 1]:.4f}   {s.sum():8d}   {ratio[s].mean():.3f}")
    return planes


def main():

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="run folder holding run.par")
    ap.add_argument("--nbins", type=int, default=12, help="log bins in k for the power ratio (default 12)")
    args = ap.parse_args()

    par = os.path.join(args.folder, "run.par")
    raw, cfg = zio.read_par(par), zio.run_params(par)
    if "CPD" in raw and "ZD_Pk_primordial_filename" in raw:
        scale = raw.get("ZD_Pk_scale", 1.0)
        kc, Pc = np.loadtxt(raw["ZD_Pk_primordial_filename"], unpack=True)
        kc, Pc = kc * scale, Pc / scale**3
        print("theory: Zeldovich dump, (9/25) P_zeta from", raw["ZD_Pk_primordial_filename"])
        P_theory = lambda k: 9 / 25 * np.exp(np.interp(np.log(k), np.log(kc), np.log(Pc)))
    else:
        A, ns, kp = cfg["Mock_A"], cfg["ZD_n_s"], cfg["Mock_kpivot"]
        print(f"theory: mock, Mock_A k^-3 (k / Mock_kpivot)^(ZD_n_s - 1), Mock_A = {A:g}, ZD_n_s = {ns:g}")
        P_theory = lambda k: A * k**-3 * (k / kp)**(ns - 1)
    check_slices(args.folder, P_theory, args.nbins)


if __name__ == "__main__":
    main()
