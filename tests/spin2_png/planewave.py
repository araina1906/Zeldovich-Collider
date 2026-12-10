"""T6: exact plane-wave test of the spin2_PNG (and local) kernels.

A potential made of a few Fourier modes,
    phi(x) = sum_j [ a_j e^{i k_j.x} + c.c. ],
has a kernel with lines only at k_i + k_j, k_i - k_j and 2 k_i (and 0, which is removed).
For spin2_PNG, K = (3/2) sum_ab (T_ab phi)^2 with T_ab = k^_a k^_b - delta_ab/3, and
sum_ab T_ab(k1^) T_ab(k2^) = (2/3) L2(k1^.k2^), so the line amplitudes are
    K(k_i + k_j) = 2 L2(k_i^.k_j^) a_i a_j        (i != j)
    K(k_i - k_j) = 2 L2(k_i^.k_j^) a_i conj(a_j)  (L2 is even)
    K(2 k_i)     =   a_i^2                        (L2(1) = 1)
and for local (K = phi^2) the same with L2 -> 1. This is the tree-level bispectrum kernel
f L2(k1^.k2^) of arXiv:2609.35713 (B = 2 f L2 P1 P2 + perms), tested mode by mode, with no
cosmic variance. Squeezed pairs (|k_i| << |k_j|) test the squeezed-limit angular dependence.

  python3 planewave.py make  DIR N SEED   writes DIR/Phi_gaussian_y.<y> (complex128) + modes.npz
  python3 planewave.py check DIR [OUTDIR] checks OUTDIR/kernel_{spin2_PNG,local}_y.<y> (default DIR)

The file convention is Kernel_MPI's: plane y holds phi[z][x] for ky = y (0 <= y <= N/2), with
phi(x) = sum_k phi(k) e^{+ik.x}; modes with ky < 0 are the Hermitian mirrors of plane -ky.
"""
import sys, itertools
import numpy as np


def L2(mu):
    return 0.5 * (3.0 * mu * mu - 1.0)


def make(d, N, seed):
    rng = np.random.default_rng(seed)
    h = N // 2
    # One long mode plus short modes: every pair sum/difference must be distinct, nonzero,
    # different from every input mode, and inside the grid without touching Nyquist.
    for _ in range(10000):
        nmodes = 7
        ks = [rng.integers(-2, 3, size=3)]                      # the long mode, |n| ~ 1-3
        ks += [rng.integers(-h // 2 + 1, h // 2, size=3) for _ in range(nmodes - 1)]
        ks = [np.array(k) for k in ks]
        if any(k[1] <= 0 for k in ks):                          # store every mode in a primary plane ky > 0
            continue
        if any(np.abs(k).max() >= h // 2 for k in ks):
            continue
        lines = {}
        ok = True
        for i, j in itertools.combinations_with_replacement(range(nmodes), 2):
            for sgn in ((+1,) if i == j else (+1, -1)):
                q = tuple(ks[i] + sgn * ks[j])
                key = q if (q[1] > 0 or (q[1] == 0 and (q[2] > 0 or (q[2] == 0 and q[0] > 0)))) else tuple(-np.array(q))
                if key == (0, 0, 0) or key in lines or any(key == tuple(k) for k in ks):
                    ok = False
                lines[key] = (i, j, sgn)
        if ok:
            break
    else:
        raise SystemExit("could not place non-overlapping modes")
    a = rng.normal(size=nmodes) + 1j * rng.normal(size=nmodes)
    planes = np.zeros((h + 1, N, N), np.complex128)              # [y][z][x]
    for k, aj in zip(ks, a):
        planes[k[1], k[2] % N, k[0] % N] = aj
    for y in range(h + 1):
        planes[y].tofile(f"{d}/Phi_gaussian_y.{y}")
    np.savez(f"{d}/modes.npz", ks=np.array(ks), a=a, N=N)
    print(f"wrote {h + 1} planes N={N}; modes (nx, ny, nz):", [tuple(int(c) for c in k) for k in ks])


def read_mode(planes, N, q):
    """Fourier coefficient at integer frequency q from half-plane files (Hermitian mirror for ky < 0)."""
    qx, qy, qz = q
    if qy >= 0:
        return planes[qy][qz % N, qx % N]
    return np.conj(planes[-qy][(-qz) % N, (-qx) % N])


def check(d, outdir=None):
    outdir = outdir or d
    m = np.load(f"{d}/modes.npz")
    ks, a, N = m["ks"], m["a"], int(m["N"])
    h = N // 2
    nhat = [k / np.linalg.norm(k) for k in ks]
    worst = {}
    for shape in ("spin2_PNG", "local"):
        planes = [np.fromfile(f"{outdir}/kernel_{shape}_y.{y}", np.complex128).reshape(N, N) for y in range(h + 1)]
        rows, err_max, scale = [], 0.0, 0.0
        expected_power = 0.0
        for i, j in itertools.combinations_with_replacement(range(len(ks)), 2):
            for sgn in ((+1,) if i == j else (+1, -1)):
                q = ks[i] + sgn * ks[j]
                mu = float(nhat[i] @ nhat[j])
                w = L2(mu) if shape == "spin2_PNG" else 1.0
                if i == j:
                    exp = w * a[i] ** 2                       # w = L2(1) = 1 or 1
                else:
                    exp = 2.0 * w * a[i] * (a[j] if sgn > 0 else np.conj(a[j]))
                got = read_mode(planes, N, tuple(int(c) for c in q))
                err = abs(got - exp)
                err_max = max(err_max, err)
                scale = max(scale, abs(exp))
                expected_power += abs(exp) ** 2 * (1 if i == j else 1)
                rows.append((i, j, sgn, mu, w, exp, got, err))
        # Everything off the predicted lines must be zero (to rounding), DC included
        total_power = sum(float(np.sum(np.abs(p) ** 2)) for p in planes)
        # each predicted line with ky != 0 appears once in the half planes; ky = 0 lines appear twice
        on_lines = 0.0
        for (i, j, sgn, mu, w, exp, got, err) in rows:
            q = ks[i] + sgn * ks[j]
            on_lines += abs(exp) ** 2 * (2 if q[1] == 0 else 1)
        leak = abs(total_power - on_lines) / on_lines
        print(f"\n[{shape}] {len(rows)} lines; max |K - expected| = {err_max:.3e} (max |expected| {scale:.3e}); "
              f"relative {err_max / scale:.3e}; power off the lines / on {leak:.3e}")
        print("   i  j  +/-   mu(k_i,k_j)   weight      |expected|     |got - exp|")
        for (i, j, sgn, mu, w, exp, got, err) in rows[:40]:
            tag = "squeezed" if (i == 0) != (j == 0) else ""
            print(f"  {i:2d} {j:2d}  {'+' if sgn > 0 else '-'}   {mu:+.6f}   {w:+.6f}   {abs(exp):.6e}   {err:.3e}  {tag}")
        worst[shape] = max(err_max / scale, leak)
    ok = all(v < 1e-12 for v in worst.values())
    print("\nT6 plane-wave:", "PASS" if ok else "FAIL", {k: f"{v:.2e}" for k, v in worst.items()})
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        sys.exit(0 if check(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None) else 1)
