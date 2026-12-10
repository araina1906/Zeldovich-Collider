"""T2: independent numpy implementation of arXiv:2609.35713 Supp. Eq. 10, compared with Kernel_MPI.

    Phi_NG = phi + (2/3) f sum_ij [Phi_ij^2 - <Phi_ij^2>],   Phi_ij = (3/2)(k_i k_j / k^2 - delta_ij/3) phi

The reference is written literally from Eq. 10 (all nine Phi_ij, symmetric duplicates included),
not from the paired-pass formula Kernel_MPI uses, so it checks the algebra as well as the code:
    K_ref(k) = FFT[ (2/3) sum_ij Phi_ij(x)^2 ](k),  k != 0;   K_ref(0) = 0
The quadratic product is formed on the same alias-free padded grid as Kernel_MPI (M = 3N/2 by
default), with Kernel_MPI's Fourier convention phi(x) = sum_k phi(k) e^{+ik.x}. local
(K = phi^2) is checked the same way.

  python3 numpy_reference.py DUMP_DIR [KERNEL_DIR] [M]

DUMP_DIR holds Phi_gaussian_y.<y>; KERNEL_DIR (default DUMP_DIR) holds kernel_<shape>_y.<y>.
Prints the max and rms difference relative to rms(K), overall and in |k| bins.
Pass: max relative difference < 1e-12 (float64 input) or < 2e-4 (float32 input; see the tol comment).
"""
import os, sys
import numpy as np
import scipy.fft as sf

W = os.cpu_count()


def detect(path):
    sz = os.path.getsize(path)
    for b, dt in ((16, np.complex128), (8, np.complex64)):
        n = int(round((sz / b) ** 0.5))
        if n * n * b == sz:
            return n, dt
    raise SystemExit(f"{path}: not N*N complex")


def load(d, stem, N, dt):
    """Files are one [z][x] plane per y = 0..N/2 -> array [z, x, y] (y = the rfft half axis)."""
    a = np.empty((N, N, N // 2 + 1), np.complex128)
    for y in range(N // 2 + 1):
        a[:, :, y] = np.fromfile(f"{d}/{stem}_y.{y}", dt).reshape(N, N)
    return a


def fix_self_conjugate(pl, N):
    """Kernel_MPI's kernel_fix_self_conjugate_plane on the y = 0 plane [z, x]: keep rows z < N/2
    (and x < N/2 on rows z = 0, N/2), set the rest from Hermitian symmetry."""
    h = N // 2
    z = np.arange(1, h); x = np.arange(N)
    pl[(N - z)[:, None], ((N - x) % N)[None, :]] = np.conj(pl[z[:, None], x[None, :]])
    xs = np.arange(1, h)
    for zr in (0, h):
        pl[zr, N - xs] = np.conj(pl[zr, xs])
    for zr, xr in ((0, 0), (0, h), (h, 0), (h, h)):
        pl[zr, xr] = pl[zr, xr].real


def pad(a, N, M):
    """[N, N, N/2+1] -> [M, M, M/2+1] with Kernel_MPI's pad_idx: i < N/2 stays, i >= N/2 -> i + M - N."""
    lo = N // 2
    b = np.zeros((M, M, M // 2 + 1), np.complex128)
    for zs, zd in ((slice(0, lo), slice(0, lo)), (slice(lo, N), slice(lo + M - N, M))):
        for xs, xd in ((slice(0, lo), slice(0, lo)), (slice(lo, N), slice(lo + M - N, M))):
            b[zd, xd, :N // 2 + 1] = a[zs, xs, :]
    return b


def crop(b, N, M):
    lo = N // 2
    a = np.empty((N, N, N // 2 + 1), np.complex128)
    for zs, zd in ((slice(0, lo), slice(0, lo)), (slice(lo, N), slice(lo + M - N, M))):
        for xs, xd in ((slice(0, lo), slice(0, lo)), (slice(lo, N), slice(lo + M - N, M))):
            a[zs, xs, :] = b[zd, xd, :N // 2 + 1]
    return a


def to_real(ak, N, M):
    """Unnormalized backward transform on the padded grid: r(x) = sum_k a(k) e^{+ik.x}."""
    return sf.irfftn(pad(ak, N, M), s=(M, M, M), axes=(0, 1, 2), workers=W) * float(M) ** 3


def to_k(r, N, M):
    """Q(k) = (1/M^3) sum_x r(x) e^{-ik.x}, cropped to N, DC set to 0 (the mean subtraction)."""
    q = crop(sf.rfftn(r, axes=(0, 1, 2), workers=W) / float(M) ** 3, N, M)
    q[0, 0, 0] = 0.0
    return q


def main():
    d = sys.argv[1]
    kd = sys.argv[2] if len(sys.argv) > 2 else d
    N, dt = detect(f"{d}/Phi_gaussian_y.0")
    M = int(sys.argv[3]) if len(sys.argv) > 3 else next(m for m in range(-(-3 * N // 2), 4 * N)
                                                        if m % 4 == 0 and (m - N) % 2 == 0)
    print(f"N={N} M={M} input {np.dtype(dt).name} files; dump {d}; kernels {kd}")
    phi = load(d, "Phi_gaussian", N, dt)
    pl = phi[:, :, 0].copy(); fix_self_conjugate(pl, N); phi[:, :, 0] = pl

    # Integer frequencies on the original grid, array axes [z, x, y]
    f = np.fft.fftfreq(N, 1.0 / N)
    nz, nx, ny = f[:, None, None], f[None, :, None], np.arange(N // 2 + 1, dtype=float)[None, None, :]
    nn = nx ** 2 + ny ** 2 + nz ** 2
    nyq = (np.abs(nx) == N // 2) | (np.abs(ny) == N // 2) | (np.abs(nz) == N // 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        inv = np.where((nn > 0) & ~nyq, 1.0 / nn, 0.0)
    comp = {"x": nx, "y": ny, "z": nz}

    # spin2: literal Eq. 10, all nine (i, j)
    acc = np.zeros((M, M, M), np.float64)
    for i in "xyz":
        for j in "xyz":
            T = comp[i] * comp[j] * inv - (1.0 / 3.0 if i == j else 0.0) * (inv > 0)
            Phi_ij = to_real(1.5 * T * phi, N, M)
            acc += Phi_ij ** 2
    ref = {"spin2_PNG": to_k((2.0 / 3.0) * acc, N, M)}
    del acc
    ref["local"] = to_k(to_real(phi, N, M) ** 2, N, M)

    kmag = np.sqrt(nn)
    edges = [0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    edges = [e for e in edges if e < N] + [N]          # last bin reaches the cube corners (|n| < sqrt(3) N/2)
    ok = True
    for shape, K_ref in ref.items():
        K = load(kd, f"kernel_{shape}", N, detect(f"{kd}/kernel_{shape}_y.0")[1])
        valid = ~nyq & (kmag > 0)                       # every mode except DC and the Nyquist planes
        rms = np.sqrt(np.mean(np.abs(K_ref[valid]) ** 2))
        diff = np.abs(K - K_ref)
        rel_max = diff[valid].max() / rms
        print(f"\n[{shape}] max |K - K_ref| / rms(K_ref) = {rel_max:.3e},  rms diff / rms = "
              f"{np.sqrt(np.mean(diff[valid] ** 2)) / rms:.3e}   (all modes but DC and Nyquist planes)")
        print("     |n| bin        modes     max rel     rms rel")
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = valid & (kmag >= lo) & (kmag < hi)
            if m.any():
                print(f"   [{lo:4d},{hi:4d})  {m.sum():9d}   {diff[m].max() / rms:.3e}   "
                      f"{np.sqrt(np.mean(diff[m] ** 2)) / rms:.3e}")
        # float32: Kernel_MPI's FFTs on the M^3 grid round at ~1e-7 per mode, but the max over ~1e7
        # modes is quoted relative to rms(K) and the low-k modes are several times the rms, so the
        # unchanged local shape itself sits at ~6e-5 (N=256). 2e-4 flags anything beyond that.
        tol = 1e-12 if dt == np.complex128 else 2e-4
        ok &= rel_max < tol
        print(f"   -> {'PASS' if rel_max < tol else 'FAIL'} (tol {tol:g})")
    print("\nT2 numpy reference:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
