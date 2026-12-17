"""T7: two checks of kernel_spin2_PNG on a real Gaussian dump that do not use the tidal-tensor
decomposition (T_ab), the padded grid or any FFT.

(A) Brute-force mode sum. Eq. 10 is equivalent to
        K(k) = sum_{k1 + k2 = k} L_2(k1^ . k2^) phi(k1) phi(k2),   L_2(mu) = (3 mu^2 - 1)/2
    (local: weight 1). The sum is done directly over all k1 for a set of target modes k.

(B) Squeezed response. A long mode q modulates the short modes: K(k) contains
    2 W(mu) phi(q) phi(k - q), mu = q^ . (k - q)^, with W = L_2 (spin2) or 1 (local). So
        R(mu) = sum Re[K(k) phi*(k - q) phi*(q)] / sum 2 |phi(q)|^2 |phi(k - q)|^2
    binned in mu should follow L_2(mu) for spin2_PNG (zero mean, quadrupole) and 1 for local.
    The other mode pairs in K(k) average to zero, so R is noisy; the error is from the scatter
    over long modes.

  python3 squeezed_check.py DUMP_DIR [KERNEL_DIR]
  env PLOT=file.png: also plot R(mu) of part (B)
"""
import os, sys
import numpy as np


def detect(path):
    sz = os.path.getsize(path)
    for b, dt in ((16, np.complex128), (8, np.complex64)):
        n = int(round((sz / b) ** 0.5))
        if n * n * b == sz:
            return n, dt
    raise SystemExit(path)


def load_full(d, stem):
    """Half-space files [z][x] per y <= N/2 -> full cube [z, x, y] by Hermitian symmetry."""
    N, dt = detect(f"{d}/{stem}_y.0")
    a = np.zeros((N, N, N), np.complex128)
    for y in range(N // 2 + 1):
        a[:, :, y] = np.fromfile(f"{d}/{stem}_y.{y}", dt).reshape(N, N)
    idx = (-np.arange(N)) % N
    for y in range(N // 2 + 1, N):
        a[:, :, y] = np.conj(a[idx][:, idx][:, :, N - y])
    # y = 0 plane: the stored half (z < N/2) defines the rest, as in kernel_fix_self_conjugate_plane
    h = N // 2
    z = np.arange(1, h)
    a[(N - z)[:, None], idx[None, :], 0] = np.conj(a[z[:, None], np.arange(N)[None, :], 0])
    x = np.arange(1, h)
    for zr in (0, h):
        a[zr, N - x, 0] = np.conj(a[zr, x, 0])
    return a, N


def main():
    d = sys.argv[1]
    kd = sys.argv[2] if len(sys.argv) > 2 else d
    phi, N = load_full(d, "Phi_gaussian")
    f = np.fft.fftfreq(N, 1.0 / N).astype(int)
    FZ, FX, FY = np.meshgrid(f, f, f, indexing="ij")
    nyq = (abs(FZ) == N // 2) | (abs(FX) == N // 2) | (abs(FY) == N // 2)
    phi[nyq] = 0.0                                   # zero in real dumps; the kernel ignores them
    norm = np.sqrt(FZ ** 2 + FX ** 2 + FY ** 2).astype(float)
    norm[0, 0, 0] = 1.0
    K = {s: load_full(kd, f"kernel_{s}")[0] for s in ("spin2_PNG", "local")}
    rms = {s: np.sqrt(np.mean(abs(K[s]) ** 2)) for s in K}
    ok = True

    # ---------------- (A) brute-force sum over k1 for a few target modes ----------------
    rng = np.random.default_rng(1)
    targets = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, -1, 2), (3, 5, -2), (-7, 4, 9)]
    targets += [tuple(int(v) for v in rng.integers(-N // 2 + 1, N // 2, 3)) for _ in range(14)]
    worst = {s: 0.0 for s in K}
    for (tz, tx, ty) in targets:
        if ty < 0:
            tz, tx, ty = -tz, -tx, -ty               # compare in the stored half
        z2, x2, y2 = tz - FZ, tx - FX, ty - FY       # k2 = k - k1, no wrap-around (alias-free sum)
        inside = (abs(z2) < N // 2) & (abs(x2) < N // 2) & (abs(y2) < N // 2)
        p2 = np.where(inside, phi[z2 % N, x2 % N, y2 % N], 0.0)
        n2 = np.sqrt(z2 ** 2 + x2 ** 2 + y2 ** 2).astype(float)
        n2[n2 == 0] = 1.0
        mu = (FZ * z2 + FX * x2 + FY * y2) / (norm * n2)
        pair = phi * p2                              # zero where k1 = 0 or k2 = 0 (phi(0) = 0)
        want = {"spin2_PNG": np.sum(0.5 * (3 * mu ** 2 - 1) * pair), "local": np.sum(pair)}
        for s in K:
            worst[s] = max(worst[s], abs(K[s][tz % N, tx % N, ty % N] - want[s]) / rms[s])
    tol = 1e-11 if detect(f"{d}/Phi_gaussian_y.0")[1] == np.complex128 else 2e-4
    print(f"(A) brute-force sum_k1 W(mu) phi(k1) phi(k - k1) at {len(targets)} modes, N = {N}:")
    for s in K:
        good = worst[s] < tol
        ok &= good
        print(f"    {s:10s} max |K - sum| / rms(K) = {worst[s]:.2e}   {'PASS' if good else 'FAIL'} (tol {tol:g})")

    # ---------------- (B) squeezed response binned in mu ----------------
    long_modes = [(z, x, y) for z in range(-2, 3) for x in range(-2, 3) for y in range(0, 3)
                  if (y > 0 or z > 0 or (z == 0 and x > 0)) and z * z + x * x + y * y <= 6]
    short = (norm >= N / 8) & (norm < 3 * N / 8) & ~nyq      # the modes k - q
    edges = np.linspace(-1, 1, 11)
    cen = 0.5 * (edges[1:] + edges[:-1])
    num = {s: np.zeros((len(long_modes), 10)) for s in K}
    den = np.zeros((len(long_modes), 10))
    l2 = np.zeros((len(long_modes), 10))
    for i, (qz, qx, qy) in enumerate(long_modes):
        pq = phi[qz % N, qx % N, qy % N]
        qn = np.sqrt(qz * qz + qx * qx + qy * qy)
        mu = (FZ * qz + FX * qx + FY * qy) / (norm * qn)     # (k - q) is the array index
        b = np.clip(np.digitize(mu[short], edges) - 1, 0, 9)
        w = 2 * abs(pq) ** 2 * abs(phi[short]) ** 2
        den[i] = np.bincount(b, w, 10)
        l2[i] = np.bincount(b, w * 0.5 * (3 * mu[short] ** 2 - 1), 10)
        for s in K:
            Kk = np.roll(K[s], (-qz, -qx, -qy), axis=(0, 1, 2))   # K(k) stored at index k - q
            num[s][i] = np.bincount(b, (Kk[short] * np.conj(phi[short]) * np.conj(pq)).real, 10)
    print(f"\n(B) squeezed response R(mu), {len(long_modes)} long modes (|n|^2 <= 6), short |n| in [N/8, 3N/8):")
    print("      mu     L_2(mu)   R spin2_PNG  +-        R local   +-")
    expect = {"spin2_PNG": l2.sum(0) / den.sum(0), "local": np.ones(10)}
    R, E = {}, {}
    for s in K:
        R[s] = num[s].sum(0) / den.sum(0)
        # jackknife over long modes
        jk = np.array([(num[s].sum(0) - num[s][i]) / (den.sum(0) - den[i]) for i in range(len(long_modes))])
        E[s] = np.sqrt((len(long_modes) - 1) * np.mean((jk - jk.mean(0)) ** 2, axis=0))
    for j in range(10):
        print(f"    {cen[j]:+.1f}   {expect['spin2_PNG'][j]:+.4f}    {R['spin2_PNG'][j]:+.4f}  {E['spin2_PNG'][j]:.4f}"
              f"    {R['local'][j]:+.4f}  {E['local'][j]:.4f}")
    for s in K:
        chi2 = float(np.sum(((R[s] - expect[s]) / E[s]) ** 2))
        good = chi2 < 30.0                            # 10 bins; chi2 > 30 has p < 1e-3
        ok &= good
        print(f"    {s:10s} chi2 vs expectation = {chi2:.1f} / 10 bins   {'PASS' if good else 'FAIL'}")
    if os.environ.get("PLOT"):
        plot(os.environ["PLOT"], cen, R, E, expect, N, len(long_modes))
    print("\nT7 squeezed:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def plot(path, cen, R, E, expect, N, nlong):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, os.path.expanduser("~/InitialConditions/hackAurora"))
    from plot_style import apply_plot_style
    apply_plot_style("fresco")
    mu = np.linspace(-1, 1, 201)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.plot(mu, 0.5 * (3 * mu ** 2 - 1), "-", color="C1", label=r"$\mathcal{L}_2(\mu)$")
    ax.plot(cen, expect["spin2_PNG"], "_", color="C1", ms=22, mew=2, label=r"$\mathcal{L}_2$ averaged over each bin")
    ax.errorbar(cen, R["spin2_PNG"], E["spin2_PNG"], fmt="o", color="C0", label="spin2_PNG kernel")
    ax.axhline(1.0, color="0.5", ls="--", label="local expectation")
    ax.errorbar(cen, R["local"], E["local"], fmt="s", color="C2", label="local kernel")
    ax.set_xlabel(r"$\mu=\hat q\cdot\hat k_{\rm short}$")
    ax.set_ylabel(r"squeezed response $R(\mu)$")
    ax.set_title(f"Response of short modes to a long mode ($N={N}$, {nlong} long modes)")
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.62))        # inside the parabola, clear of the points
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
