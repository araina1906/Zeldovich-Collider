"""T9: do the Abacus initial conditions made from the spin2_PNG white noise carry f * K_spin2?

Inputs: the RVZel_2D particle files written by the Abacus IC generator (run_abacus_ic.pbs) for
f = 0, +F, -F from the same Gaussian phases, and the Phi_gaussian / kernel_spin2_PNG files the
white noise was combined from.

Each IC particle is a lattice site (i, j, k) with a displacement psi. To linear order the density
is delta = -div psi, so in Fourier space delta(n) = -i (2 pi / N) n . psi(n) (lattice units; all
constants cancel below). The white noise is s (phi_G + f K), and the generator applies the same
linear operator (transfer function, growth, PLT) to it whatever f is. Hence, mode by mode,

    [delta_+F - delta_-F] / (2 F)  =  delta_0 * K / phi_G                                   (1)

with no cosmology or transfer function needed. Checks:
  (a) axes: find the map from the IC lattice axes (i, j, k) to the noise-file axes from the phase
      coherence of delta_0 with Phi_gaussian (must be ~1 for exactly one map);
  (b) the regression coefficient of the left side of (1) on the right side, in |n| bins: 1;
      it is odd in f by construction, so this is also the sign test;
  (c) even part: [delta_+F + delta_-F]/2 = delta_0 up to O(f^2), and the power spectra of the
      +F and -F fields agree to O(f);
  (d) the squeezed response R(mu) of tests/spin2_png/squeezed_check.py, measured on the kernel
      recovered from the ICs, K_IC = [delta_+ - delta_-]/(2F) * phi_G / delta_0: follows L_2(mu).
2LPT makes (1) inexact at relative order delta(z = 99) ~ 1e-2 and (c) inexact at O(f^2).

  python3 abacus_ic_check.py IC_ROOT NOISE_DIR [F=300]
      IC_ROOT/ic_0, ic_p<F>, ic_m<F>;  NOISE_DIR holds Phi_gaussian_y.*, kernel_spin2_PNG_y.*
"""
import itertools, os, sys
import numpy as np
import scipy.fft as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from squeezed_check import load_full                      # half-space files -> full cube [z, x, y]

W = os.cpu_count()
REC = np.dtype([("ijk", "<u2", 3), ("pad", "<u2"), ("displ", "<f4", 3), ("vel", "<f4", 3)])   # RVZelParticle


def read_delta(d, N):
    """All IC files under d -> delta(n) = -i n . psi(n) on the lattice axes [i, j, k]."""
    psi = np.zeros((3, N, N, N), np.float32)
    seen = 0
    for root, _, files in os.walk(d):
        for name in files:
            r = np.fromfile(os.path.join(root, name), REC)
            i, j, k = r["ijk"][:, 0], r["ijk"][:, 1], r["ijk"][:, 2]
            for a in range(3):
                psi[a][i, j, k] = r["displ"][:, a]
            seen += r.size
    if seen != N ** 3:
        raise SystemExit(f"{d}: {seen} particles, expected {N ** 3}")
    f = np.fft.fftfreq(N, 1.0 / N)
    n = (f[:, None, None], f[None, :, None], f[None, None, :])
    delta = np.zeros((N, N, N), np.complex128)
    for a in range(3):
        delta += -1j * n[a] * sf.fftn(psi[a].astype(np.float64), workers=W)
    return delta, float(np.sqrt(np.mean(psi.astype(np.float64) ** 2)))


def main():
    root, nd = sys.argv[1], sys.argv[2]
    F = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
    Fs = str(int(F))
    phi, N = load_full(nd, "Phi_gaussian")
    K = load_full(nd, "kernel_spin2_PNG")[0]
    f = np.fft.fftfreq(N, 1.0 / N).astype(int)
    FZ, FX, FY = np.meshgrid(f, f, f, indexing="ij")
    nn = np.sqrt(FZ ** 2 + FX ** 2 + FY ** 2).astype(float)
    nyq = (abs(FZ) == N // 2) | (abs(FX) == N // 2) | (abs(FY) == N // 2)
    ok = True

    d0, rms0 = read_delta(f"{root}/ic_0", N)
    dp, _ = read_delta(f"{root}/ic_p{Fs}", N)
    dm, _ = read_delta(f"{root}/ic_m{Fs}", N)
    print(f"N = {N}, F = {F:g}; rms displacement (f = 0) = {rms0:.4g} (file units)")

    # (a) lattice axes -> noise-file axes [z, x, y]: the 6 permutations (the fields are real, so
    #     conjugation is the same as n -> -n and is covered by comparing |corr|)
    low = (nn > 0) & (nn < N / 8) & ~nyq
    best = None
    print("\n(a) phase coherence of delta_0 with Phi_gaussian, by axis map (lattice axes -> [z, x, y]):")
    for perm in itertools.permutations(range(3)):
        t = np.transpose(d0, perm)
        # phase coherence: delta_0 = T(k) phi with T real, so the phases agree mode by mode for
        # the right map whatever the k dependence of T (an amplitude-weighted correlation would
        # be < 1 just because T varies steeply with k)
        c = np.sum(t[low] * np.conj(phi[low])) / np.sum(abs(t[low]) * abs(phi[low]))
        print(f"    transpose{perm}: phase coherence = {c.real:+.4f}{c.imag:+.4f}i")
        if best is None or abs(c) > best[1]:
            best = (perm, abs(c))
    perm = best[0]
    good = best[1] > 0.95
    ok &= good
    print(f"    -> using transpose{perm}, |coherence| = {best[1]:.4f}   {'PASS' if good else 'FAIL'} (> 0.95)")
    d0, dp, dm = (np.transpose(a, perm) for a in (d0, dp, dm))

    # (b) regression of the odd part on delta_0 K / phi, in |n| bins
    use = (nn > 0) & ~nyq & (abs(phi) > 0)
    pred = np.zeros_like(d0)
    pred[use] = d0[use] * K[use] / phi[use]
    odd = (dp - dm) / (2 * F)
    even = 0.5 * (dp + dm)
    edges = [1, 2, 4, 8, 16, 32, 64, N // 2]
    print("\n(b) odd part:  [delta_+ - delta_-]/(2F)  vs  delta_0 K/phi_G")
    print("      |n| bin       modes    coefficient   corr     rms resid / rms pred")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = use & (nn >= lo) & (nn < hi)
        if not m.any():
            continue
        c = np.sum(odd[m] * np.conj(pred[m])) / np.sum(abs(pred[m]) ** 2)
        r = abs(np.sum(odd[m] * np.conj(pred[m]))) / np.sqrt(np.sum(abs(odd[m]) ** 2) * np.sum(abs(pred[m]) ** 2))
        res = np.sqrt(np.mean(abs(odd[m] - pred[m]) ** 2) / np.mean(abs(pred[m]) ** 2))
        # 2LPT allows ~1e-2; require 5% on the coefficient for modes below a quarter of Nyquist
        test = hi <= N // 8
        good = (abs(c.real - 1) < 0.05 and abs(c.imag) < 0.05) if test else True
        ok &= good
        print(f"    [{lo:3d},{hi:3d})  {m.sum():9d}   {c.real:+.4f}{c.imag:+.4f}i  {r:.4f}   {res:.3e}"
              f"   {('PASS' if good else 'FAIL') if test else '(not tested)'}")

    # (c) even part and power
    print("\n(c) even part:  [delta_+ + delta_-]/2  vs  delta_0;   power of +F vs -F")
    print("      |n| bin     rms(even - delta_0)/rms(delta_0)    P_+/P_- - 1")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = use & (nn >= lo) & (nn < hi)
        if not m.any():
            continue
        e = np.sqrt(np.mean(abs(even[m] - d0[m]) ** 2) / np.mean(abs(d0[m]) ** 2))
        pr = np.sum(abs(dp[m]) ** 2) / np.sum(abs(dm[m]) ** 2) - 1
        print(f"    [{lo:3d},{hi:3d})        {e:.3e}                       {pr:+.3e}")

    # (d) squeezed response of the kernel recovered from the ICs
    Kic = np.zeros_like(K)
    safe = use & (abs(d0) > 0)
    Kic[safe] = odd[safe] * phi[safe] / d0[safe]
    long_modes = [(z, x, y) for z in range(-2, 3) for x in range(-2, 3) for y in range(0, 3)
                  if (y > 0 or z > 0 or (z == 0 and x > 0)) and z * z + x * x + y * y <= 6]
    short = (nn >= N / 16) & (nn < N / 8) & ~nyq           # well below Nyquist: 2LPT/PLT-safe
    binedges = np.linspace(-1, 1, 11)
    num = np.zeros((len(long_modes), 10)); den = np.zeros_like(num); l2 = np.zeros_like(num)
    norm = nn.copy(); norm[0, 0, 0] = 1.0
    for i, (qz, qx, qy) in enumerate(long_modes):
        pq = phi[qz % N, qx % N, qy % N]
        mu = (FZ * qz + FX * qx + FY * qy) / (norm * np.sqrt(qz * qz + qx * qx + qy * qy))
        b = np.clip(np.digitize(mu[short], binedges) - 1, 0, 9)
        w = 2 * abs(pq) ** 2 * abs(phi[short]) ** 2
        den[i] = np.bincount(b, w, 10)
        l2[i] = np.bincount(b, w * 0.5 * (3 * mu[short] ** 2 - 1), 10)
        Kk = np.roll(Kic, (-qz, -qx, -qy), axis=(0, 1, 2))
        num[i] = np.bincount(b, (Kk[short] * np.conj(phi[short]) * np.conj(pq)).real, 10)
    R = num.sum(0) / den.sum(0)
    expect = l2.sum(0) / den.sum(0)
    jk = np.array([(num.sum(0) - num[i]) / (den.sum(0) - den[i]) for i in range(len(long_modes))])
    E = np.sqrt((len(long_modes) - 1) * np.mean((jk - jk.mean(0)) ** 2, axis=0))
    print(f"\n(d) squeezed response of the kernel recovered from the ICs ({len(long_modes)} long modes):")
    print("      mu     L_2(mu)    R from ICs   +-")
    for j in range(10):
        print(f"    {0.5 * (binedges[j] + binedges[j + 1]):+.1f}   {expect[j]:+.4f}    {R[j]:+.4f}    {E[j]:.4f}")
    chi2 = float(np.sum(((R - expect) / E) ** 2))
    amp = float(np.sum(R * expect / E ** 2) / np.sum(expect ** 2 / E ** 2))
    good = chi2 < 30.0
    ok &= good
    print(f"    best-fit amplitude R = A L_2: A = {amp:.3f};  chi2 (A = 1) = {chi2:.1f} / 10 bins   "
          f"{'PASS' if good else 'FAIL'}")

    print("\nT9 Abacus ICs:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
