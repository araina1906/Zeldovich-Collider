"""T10: Kernel_MPI spin2_PNG against the field exported from the authors' 2LPTIC code.

Will Coulton's export (export-for-helen-256.npz) holds two real-space 256^3 fields from one
2LPTIC run with ANISO_FNL, Fnl = 300 (Nmesh 256, Nsample 128, 1 Gpc/h, seed 64529):
    potential     the Gaussian potential  phi
    potential_ng  the non-Gaussian one    phi + 300 K_theirs

  python3 will_crosscheck.py make    NPZ DIR      write phi as Kernel_MPI input (Phi_gaussian_y.<y>)
  python3 will_crosscheck.py compare NPZ DIR OUT  read DIR/kernel_spin2_PNG_y.<y>, form
                                                  ours = phi + 300 K_ours, compare with potential_ng

Between the two steps run Kernel_MPI on DIR (run_will_crosscheck.pbs).

The Gaussian field is theirs in both cases (their random numbers cannot be regenerated with our
generator), so this tests the non-Gaussian step only: same input, two independent codes.
Array axes of the export are taken as Kernel_MPI's (z, x, y); the kernel is rotationally
covariant, so the labelling of the axes does not matter as long as it is used consistently.

compare writes  OUT/will_crosscheck_table.txt   100 random grid points: ours, theirs, difference
                OUT/will_crosscheck_summary.txt global numbers and the per-k-bin table
                OUT/T10_will_crosscheck.png     correlation coefficient and phase difference vs k
"""
import os, sys
import numpy as np

F = 300.0


def load_npz(path):
    d = np.load(path, allow_pickle=False)
    return d["potential"], d["potential_ng"]


def make(npz, out):
    p, _ = load_npz(npz)
    N = p.shape[0]
    a = np.fft.rfftn(p) / N ** 3                      # phi(k), phi(x) = sum_k phi(k) e^{+ik.x}; axes [z, x, y]
    os.makedirs(out, exist_ok=True)
    for y in range(N // 2 + 1):
        np.ascontiguousarray(a[:, :, y]).astype(np.complex128).tofile(f"{out}/Phi_gaussian_y.{y}")
    print(f"wrote {N // 2 + 1} planes, N = {N}, to {out}")


def load_kernel(d, N):
    a = np.empty((N, N, N // 2 + 1), np.complex128)
    for y in range(N // 2 + 1):
        a[:, :, y] = np.fromfile(f"{d}/kernel_spin2_PNG_y.{y}", np.complex128).reshape(N, N)
    return a


def compare(npz, d, out):
    p, q = load_npz(npz)
    N = p.shape[0]
    os.makedirs(out, exist_ok=True)
    Kk = load_kernel(d, N)                            # ours, Fourier space
    Dk = np.fft.rfftn(q - p) / N ** 3 / F             # theirs: (phi_NG - phi) / f
    K_x = np.fft.irfftn(Kk, s=(N, N, N), axes=(0, 1, 2)) * N ** 3
    ours = p + F * K_x                                # our non-Gaussian field, real space

    f1 = np.fft.fftfreq(N, 1.0 / N)
    nz, nx, ny = f1[:, None, None], f1[None, :, None], np.arange(N // 2 + 1.0)[None, None, :]
    kmag = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    nyq = (np.abs(nx) == N // 2) | (np.abs(ny) == N // 2) | (np.abs(nz) == N // 2)
    valid = ~nyq & (kmag > 0)

    S = []
    def say(s=""):
        print(s); S.append(s)

    # ---- real space, whole field ----
    diff = ours - q
    say(f"N = {N}, f = {F:g}; Helen's = phi + f K (Kernel_MPI), Will's = potential_ng (2LPTIC)")
    say(f"rms(phi)            = {p.std():.6e}")
    say(f"rms(Will's - phi)   = {(q - p).std():.6e}   (the non-Gaussian part)")
    say(f"max |Helen's - Will's| = {np.abs(diff).max():.3e}")
    say(f"rms (Helen's - Will's) = {diff.std():.3e}")
    say(f"   relative to rms of the non-Gaussian part: {diff.std() / (q - p).std():.3e}")
    say(f"   relative to rms(phi):                     {diff.std() / p.std():.3e}")
    say(f"grid points bit-identical (float64): {(ours == q).sum()} of {q.size}")
    r_all = np.corrcoef((ours - p).ravel(), (q - p).ravel())[0, 1]
    say(f"correlation coefficient of the non-Gaussian parts, real space: 1 - r = {1 - r_all:.3e}")
    # best-fit amplitude of theirs on our K
    fbest = np.vdot(Kk[valid], Dk[valid]).real / np.vdot(Kk[valid], Kk[valid]).real * F
    say(f"best-fit f of Will's field on Helen's kernel: {fbest:.10f}")
    say(f"modes on the Nyquist planes (Helen's code zeroes them): |Will's| max / rms(K) = "
        f"{np.abs(Dk[nyq]).max() / np.sqrt(np.mean(np.abs(Kk[valid]) ** 2)):.3e}")
    # Both fields with the Nyquist-plane modes of the non-Gaussian part removed. A mode at
    # n_i = N/2 is its own alias (+N/2 = -N/2 on the grid), so a padded product (ours) and an
    # unpadded one (theirs) legitimately differ there; these planes hold ~1e-6 of the power.
    full = np.broadcast_to(nyq, Kk.shape)
    w = np.where((ny == 0) | (ny == N // 2), 1.0, 2.0)
    say(f"fraction of the non-Gaussian power on the Nyquist planes: Helen's "
        f"{(w * np.abs(Kk) ** 2)[full].sum() / (w * np.abs(Kk) ** 2).sum():.3e}, Will's "
        f"{(w * np.abs(Dk) ** 2)[full].sum() / (w * np.abs(Dk) ** 2).sum():.3e}")
    ours_raw = ours
    ours = p + F * np.fft.irfftn(np.where(nyq, 0.0, Kk), s=(N, N, N), axes=(0, 1, 2)) * N ** 3
    Dk0 = np.where(nyq, 0.0, Dk)
    q0 = p + F * np.fft.irfftn(Dk0, s=(N, N, N), axes=(0, 1, 2)) * N ** 3
    d0 = ours - q0
    say("\nSame comparison after zeroing the Nyquist planes (|n_i| = N/2) of both non-Gaussian parts:")
    say(f"max |Helen's - Will's| = {np.abs(d0).max():.3e}")
    say(f"rms (Helen's - Will's) = {d0.std():.3e}")
    say(f"   relative to rms of the non-Gaussian part: {d0.std() / (q - p).std():.3e}")
    say(f"   relative to rms(phi):                     {d0.std() / p.std():.3e}")
    say(f"   largest |Helen's - Will's| / |Helen's| at any grid point: {np.abs(d0 / ours).max():.3e}")
    say(f"grid points bit-identical (float64): {(ours == q0).sum()} of {q.size}")

    # ---- per k bin: r(k), amplitude ratio, phase difference ----
    edges = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 222])
    say("\n  |n| bin       modes      1 - r(k)    P_Helen's/P_Will's - 1   rms phase diff [rad]   max phase diff [rad]")
    cen, omr, amp, phr, phm = [], [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = valid & (kmag >= lo) & (kmag < hi)
        if not m.any():
            continue
        a, b = Kk[m], Dk[m]
        paa, pbb = np.vdot(a, a).real, np.vdot(b, b).real
        if paa == 0 or pbb == 0:
            continue
        r = np.vdot(a, b).real / np.sqrt(paa * pbb)
        # 1 - r evaluated without cancellation: |a/|a| - b/|b||^2 / 2
        one_minus_r = 0.5 * np.sum(np.abs(a / np.sqrt(paa) - b / np.sqrt(pbb)) ** 2)
        dphi = np.angle(a * np.conj(b))
        cen.append(np.sqrt(lo * hi)); omr.append(one_minus_r); amp.append(paa / pbb - 1)
        phr.append(np.sqrt(np.mean(dphi ** 2))); phm.append(np.abs(dphi).max())
        say(f"  [{lo:3d},{hi:3d})  {m.sum():9d}   {one_minus_r:.3e}   {paa / pbb - 1:+.3e}            "
            f"{phr[-1]:.3e}              {phm[-1]:.3e}")
        del r
    open(f"{out}/will_crosscheck_summary.txt", "w").write("\n".join(S) + "\n")

    # ---- table of 100 random grid points ----
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, N, size=(100, 3))
    with open(f"{out}/will_crosscheck_table.txt", "w") as fh:
        fh.write("# 100 random grid points of the 256^3 non-Gaussian potential (real space, f = 300)\n"
                 "# Helen's   = phi + 300 K, K from Kernel_MPI (spin2_PNG) run on Will's Gaussian phi\n"
                 "# Will's = potential_ng from Will's 2LPTIC export\n"
                 "# Helen's*, Will's* = the same with the Nyquist-plane modes (|n_i| = N/2) of the non-Gaussian part\n"
                 "#   set to zero in both (a padded and an unpadded product differ on those planes; they\n"
                 "#   hold ~1e-6 of the non-Gaussian power). The last two columns use Helen's* and Will's*.\n"
                 "# i j k are the array indices of the export; values printed to 17 significant digits\n"
                 f"# {'i':>3s} {'j':>3s} {'k':>3s} {'gaussian phi':>24s} {"Helen's":>24s} {"Will's":>24s} "
                 f"{"Helen's-Will's":>16s} {"Helen's*-Will's*":>17s} {"(Helen's*-Will's*)/|Helen's*|":>30s}\n")
        for i, j, k in idx:
            fh.write(f"  {i:3d} {j:3d} {k:3d} {p[i, j, k]:24.16e} {ours_raw[i, j, k]:24.16e} {q[i, j, k]:24.16e} "
                     f"{ours_raw[i, j, k] - q[i, j, k]:16.3e} {ours[i, j, k] - q0[i, j, k]:17.3e} "
                     f"{(ours[i, j, k] - q0[i, j, k]) / abs(ours[i, j, k]):30.3e}\n")

    plot(out, np.array(cen), np.array(omr), np.array(amp), np.array(phr), np.array(phm),
         (ours - p).ravel(), (q0 - p).ravel(), N)


def plot(out, cen, omr, amp, phr, phm, a, b, N):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        sys.path.insert(0, os.path.expanduser("~/InitialConditions/hackAurora"))
        from plot_style import apply_plot_style
        apply_plot_style("fresco")
    except Exception as e:
        print("plot style not applied:", e)
    kf = 2 * np.pi / 1000.0
    fig, ax = plt.subplots(1, 3, figsize=(27, 8))
    ax[0].loglog(cen * kf, omr, "o-", label=r"$1-r(k)$")
    ax[0].loglog(cen * kf, np.abs(amp), "s--", label=r"$|P_{\rm Helen}/P_{\rm Will}-1|$")
    ax[0].axhline(2.2e-16, color="gray", ls=":", label="float64 epsilon")
    ax[0].set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$"); ax[0].set_ylabel("departure from 1")
    ax[0].set_title("Correlation coefficient and amplitude"); ax[0].legend()
    ax[0].set_ylim(1e-32, 1e-6)
    ax[1].loglog(cen * kf, phr, "o-", label="rms")
    ax[1].loglog(cen * kf, phm, "s--", label="max")
    ax[1].set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$"); ax[1].set_ylabel("phase difference [rad]")
    ax[1].set_title("Phase of Helen's vs. Will's, mode by mode"); ax[1].legend()
    sel = np.random.default_rng(1).choice(a.size, 20000, replace=False)
    s = 1e9
    ax[2].plot(b[sel] * s, a[sel] * s, ".", ms=3, rasterized=True)
    lim = np.abs(b[sel]).max() * s * 1.05
    ax[2].plot([-lim, lim], [-lim, lim], "k-", lw=1)
    ax[2].set_xlabel(r"Will's: $\Phi_{\rm NG}-\Phi_{\rm G}$  [$10^{-9}$]")
    ax[2].set_ylabel(r"Helen's: $\Phi_{\rm NG}-\Phi_{\rm G}$  [$10^{-9}$]")
    ax[2].set_title("Real space, 20000 random grid points")
    omr_x = 0.5 * np.sum((a / np.linalg.norm(a) - b / np.linalg.norm(b)) ** 2)
    ax[2].text(0.04, 0.9, rf"$1-r$ = {omr_x:.1e}", transform=ax[2].transAxes)
    fig.suptitle(rf"spin2_PNG: Helen's Kernel_MPI vs. Will's 2LPTIC field (${N}^3$, $f=300$, same Gaussian input)")
    fig.tight_layout()
    fig.savefig(f"{out}/T10_will_crosscheck.png", dpi=110)
    print("wrote", f"{out}/T10_will_crosscheck.png")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3])
    else:
        compare(sys.argv[2], sys.argv[3], sys.argv[4])
