"""T11: binned bispectrum quadrupole B_{L=2} of the spin2_PNG initial potential, the check of
Yap, Coulton & Irsic (arXiv:2609.35713) Supplementary Eq. 11 / Fig. 5.

Definition (their Eq. 11), for the three sides of a closed triangle k1 + k2 + k3 = 0:

    B_{L=2}(k1,k2,k3) = < [L_2(k1^.k2^) + L_2(k1^.k3^) + L_2(k2^.k3^)] Phi(k1) Phi(k2) Phi(k3) >

with L_2(mu) = (3 mu^2 - 1)/2, averaged over all triangles whose side lengths fall in three of
NBIN equal k-bins between KMIN and KMAX. "+ permutations" is read as the 3 distinct pairs
(PERMS = 3; set PERMS = 6 to count each pair twice).

A second quantity is computed alongside: the plain binned bispectrum <Phi1 Phi2 Phi3> (no L_2
weight). The theory curve of the paper's Fig. 5 follows this one, not the weighted one, in the
squeezed bins (see compare_fig5.py), so both are written out.

Measured side. Phi_NG = Phi_G + f K is formed from the files written by the pipeline
(Phi_gaussian and kernel_spin2_PNG), for +f and -f. Only modes with k < KMAX are needed, so they
are copied onto a small grid (side > 3 n_max, so the triple products are alias-free) and the sum
over triangles is done with FFTs:

    L_2(k1^.k2^) = sum_{m=1..5} y_m(k1^) y_m(k2^)          (addition theorem, real l = 2 harmonics)
    sum_{k1 in i, k2 in j, k3 in l, closed} L_2(k1^.k2^) Phi1 Phi2 Phi3
        = sum_m sum_x a_im(x) a_jm(x) b_l(x) / M^3,
    a_im(x) = sum_{k in bin i} y_m(k^) Phi(k) e^{ikx},   b_l(x) = sum_{k in bin l} Phi(k) e^{ikx}

The number of triangles is the same sum with Phi -> 1 and no y_m. This uses the five l = 2
harmonics, not the six k^_a k^_b - delta_ab/3 components Kernel_MPI is built on.
Half the difference (B_+ - B_-)/2 is the part odd in f: the Gaussian field's own (noise)
bispectrum cancels exactly, leaving the f-linear signal plus O(f^3).

Theory side. The template the code is meant to produce,

    B_Phi(k1,k2,k3) = AMP f [L_2(mu12) P1 P2 + L_2(mu13) P1 P3 + L_2(mu23) P2 P3],  AMP = 2,

is put through the same estimator on the same discrete triangles (again with FFTs; the products
of two L_2 factors become sums over pairs (m, m')). P is the input P_Phi = (9/25) P_R.

Units. Phi_gaussian holds Fourier coefficients with <|phi_k|^2> = P_Phi / L^3, so
B = L^6 <phi phi phi>. The plotted quantity is (k1 k2 k3)^2 B_{L=2}, dimensionless, as in Fig. 5.
Two ways to apply the k factors: per triangle (KW = "tri", default) or bin centres (KW = "cen").

  python3 bispec_quadrupole.py OUT_PREFIX DUMP_DIR [DUMP_DIR ...]
  env: F (300), BOX (1000 Mpc/h), KMIN (0.01), KMAX (0.15), NBIN (6), PERMS (3), AMP (2), KW (tri),
       PRIM (primordial P_R file; default: read from DUMP_DIR/png_noise_info.txt)
"""
import itertools, os, re, sys
import numpy as np
from squeezed_check import load_full

F = float(os.environ.get("F", 300))
BOX = float(os.environ.get("BOX", 1000.0))
KMIN = float(os.environ.get("KMIN", 0.01))
KMAX = float(os.environ.get("KMAX", 0.15))
NBIN = int(os.environ.get("NBIN", 6))
PERMS = int(os.environ.get("PERMS", 3))
AMP = float(os.environ.get("AMP", 2.0))
KW = os.environ.get("KW", "tri")
PAIRS = [(0, 1), (0, 2), (1, 2)]


class Grid:
    """Small Fourier grid holding every mode with k < KMAX, and the binned real-space legs."""

    def __init__(self):
        self.kf = 2 * np.pi / BOX
        self.nmax = int(np.floor(KMAX / self.kf))
        self.M = 2 * ((3 * self.nmax + 2) // 2 + 1)            # even, > 3 n_max
        n = np.fft.fftfreq(self.M, 1.0 / self.M)
        a, b, c = np.meshgrid(n, n, n, indexing="ij")
        nn = np.sqrt(a * a + b * b + c * c)
        self.k = self.kf * nn
        nn[0, 0, 0] = 1.0
        x, y, z = a / nn, b / nn, c / nn
        s3 = np.sqrt(3.0)
        # real l = 2 harmonics with sum_m y_m(a) y_m(b) = L_2(a.b)
        self.y = [0.5 * (3 * z * z - 1), s3 * x * z, s3 * y * z, 0.5 * s3 * (x * x - y * y), s3 * x * y]
        self.edges = np.linspace(KMIN, KMAX, NBIN + 1)
        self.cen = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.W = [(self.k >= self.edges[b]) & (self.k < self.edges[b + 1]) for b in range(NBIN)]
        self.kpow = self.k ** 2 if KW == "tri" else np.ones_like(self.k)
        self.ntri = {}
        I = [self.real(w.astype(float)) for w in self.W]
        Ik = [self.real(w * self.kpow) for w in self.W]
        self.triples = []
        # order of the paper's Fig. 5: largest bin, then middle, then smallest
        for t in sorted(itertools.combinations_with_replacement(range(NBIN), 3), key=lambda t: t[::-1]):
            nt = np.sum(I[t[0]] * I[t[1]] * I[t[2]]) / self.M ** 3
            if nt > 0.5:
                self.triples.append(t)
                self.ntri[t] = nt
        # mean of (k1 k2 k3)^2 over the triangles of each bin triple (for reference)
        self.k6 = {t: np.sum(Ik[t[0]] * Ik[t[1]] * Ik[t[2]]) / self.M ** 3 / self.ntri[t] for t in self.triples}

    def real(self, Ak):
        """sum_k A(k) e^{ikx} for a Hermitian A (so the result is real)."""
        return np.fft.ifftn(Ak).real * self.M ** 3

    def sub(self, full, N):
        """Copy the modes |n_i| <= n_max of an N^3 cube onto the small grid."""
        n = np.arange(-self.nmax, self.nmax + 1)
        out = np.zeros((self.M,) * 3, complex)
        out[np.ix_(n % self.M, n % self.M, n % self.M)] = full[np.ix_(n % N, n % N, n % N)]
        return out

    def kfactor(self, t):
        return 1.0 if KW == "tri" else float(np.prod(self.cen[list(t)]) ** 2)

    def measure(self, phik):
        """(k1 k2 k3)^2 times [B_{L=2}, plain B] per bin triple for one field (coefficients phi_k)."""
        b = [self.real(w * self.kpow * phik) for w in self.W]
        a = [[self.real(w * self.kpow * ym * phik) for ym in self.y] for w in self.W]
        out = []
        for t in self.triples:
            s = 0.0
            for (p, q) in PAIRS:
                r = 3 - p - q
                s += sum(np.sum(a[t[p]][m] * a[t[q]][m] * b[t[r]]) for m in range(5))
            s0 = np.sum(b[t[0]] * b[t[1]] * b[t[2]])
            c = BOX ** 6 / self.M ** 3 / self.ntri[t] * self.kfactor(t)
            out.append([c * (PERMS / 3) * s, c * s0])
        return np.array(out).T

    def theory(self, Pk):
        """Both estimators applied to AMP f [L_2(mu12) P1 P2 + 2 perms], P given on the grid."""
        cache = {}

        def leg(b, ms, p):
            key = (b, tuple(sorted(ms)), p)
            if key not in cache:
                A = self.W[b] * self.kpow * (Pk if p else 1.0)
                for m in ms:
                    A = A * self.y[m]
                cache[key] = self.real(A)
            return cache[key]

        out = []
        for t in self.triples:
            s, s0 = 0.0, 0.0
            for tp in PAIRS:                       # pair carrying the template's L_2 P P
                for m in range(5):                 # plain bispectrum: no estimator weight
                    prod = 1.0
                    for e in range(3):
                        prod = prod * leg(t[e], [m] if e in tp else [], e in tp)
                    s0 += np.sum(prod)
                for wp in PAIRS:                   # pair carrying the estimator's L_2
                    for m in range(5):
                        for mp in range(5):
                            prod = 1.0
                            for e in range(3):
                                ms = ([m] if e in wp else []) + ([mp] if e in tp else [])
                                prod = prod * leg(t[e], ms, e in tp)
                            s += np.sum(prod)
            c = AMP * F / self.M ** 3 / self.ntri[t] * self.kfactor(t)
            out.append([c * (PERMS / 3) * s, c * s0])
        return np.array(out).T


def primordial(dump):
    """P_Phi(k) = (9/25) P_R(k) [(Mpc/h)^3] from the primordial file the dump used."""
    path = os.environ.get("PRIM")
    if not path:
        txt = open(f"{dump}/png_noise_info.txt").read()
        path = re.search(r"ZD_Pk_primordial_filename = (\S+)", txt).group(1)
    k, p = np.loadtxt(path, unpack=True)
    return lambda kk: 0.36 * np.exp(np.interp(np.log(np.maximum(kk, k[0])), np.log(k), np.log(p)))


def main():
    prefix, dumps = sys.argv[1], sys.argv[2:]
    g = Grid()
    print(f"k_f = {g.kf:.5f} h/Mpc, n_max = {g.nmax}, small grid {g.M}^3, {len(g.triples)} bin triples, "
          f"f = {F:g}, PERMS = {PERMS}, AMP = {AMP:g}, k weighting = {KW}")
    Pphi = primordial(dumps[0])
    Pk = Pphi(g.k)
    Pk[0, 0, 0] = 0.0
    th = g.theory(Pk)                                   # [2, n_triples]: L_2-weighted, plain
    odd, gauss, pr = [], [], []
    for d in dumps:
        phi, N = load_full(d, "Phi_gaussian")
        K, _ = load_full(d, "kernel_spin2_PNG")
        phi, K = g.sub(phi, N), g.sub(K, N)
        sel = (g.k >= KMIN) & (g.k < KMAX)
        pr.append(np.mean(abs(phi[sel]) ** 2 * BOX ** 3 / Pk[sel]))
        odd.append(0.5 * (g.measure(phi + F * K) - g.measure(phi - F * K)))
        gauss.append(g.measure(phi))
        print(f"  {os.path.basename(d.rstrip('/'))}: N = {N}, <|phi|^2 L^3 / P_Phi> = {pr[-1]:.4f}", flush=True)
    odd, gauss = np.array(odd), np.array(gauss)         # [n_real, 2, n_triples]
    n, nt = len(dumps), len(g.triples)
    err = lambda a: a.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(a.shape[1:], np.nan)
    om, oe, gm, ge = odd.mean(0), err(odd), gauss.mean(0), err(gauss)
    np.savetxt(prefix + ".txt",
               np.column_stack([np.arange(nt), np.array(g.triples), [g.ntri[t] for t in g.triples],
                                [g.k6[t] for t in g.triples], th[0], om[0], oe[0], gm[0], ge[0],
                                th[1], om[1], oe[1], gm[1], ge[1]]),
               fmt="%3d %d %d %d %12.0f %.5e " + "%+.5e " * 10,
               header=f"(k1 k2 k3)^2 B, f={F:g}, {n} realizations, PERMS={PERMS}, AMP={AMP:g}, KW={KW}; "
                      "odd = (B+ - B-)/2, err = error of the mean\n"
                      "idx i j l  N_tri  <(k1k2k3)^2> | L2-weighted (Eq. 11): theory odd err gauss(f=0) err "
                      "| plain bispectrum: theory odd err gauss(f=0) err")
    np.save(prefix + "_odd.npy", odd)
    ok = True
    for q, name in enumerate(("L_2-weighted B_{L=2} (Eq. 11)", "plain bispectrum")):
        print(f"\n{name}\n idx  bins    N_tri      theory       odd part     +- (mean)    ratio")
        for i, t in enumerate(g.triples):
            print(f" {i:3d}  {t[0]}{t[1]}{t[2]}  {g.ntri[t]:9.0f}  {th[q][i]:+.4e}  {om[q][i]:+.4e}  {oe[q][i]:.1e}"
                  f"  {om[q][i] / th[q][i]:+.3f}")
        if n > 1:
            # one amplitude for all bins: weighted least squares of the mean odd part on the theory
            w = 1.0 / oe[q] ** 2
            A = np.sum(w * om[q] * th[q]) / np.sum(w * th[q] ** 2)
            sA = 1.0 / np.sqrt(np.sum(w * th[q] ** 2))
            chi2 = np.sum(w * (om[q] - th[q]) ** 2)
            print(f" amplitude measured / theory = {A:.4f} +- {sA:.4f};  chi2(amplitude 1) = {chi2:.1f} / {nt} bins")
            ok &= abs(A - 1) < max(5 * sA, 0.02) and chi2 < nt + 5 * np.sqrt(2 * nt)
        else:
            A = np.sum(om[q] * th[q]) / np.sum(th[q] ** 2)
            print(f" unweighted amplitude measured / theory = {A:.4f} (one realization, no errors)")
            ok &= abs(A - 1) < 0.1
    print("T11 bispectrum quadrupole:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
