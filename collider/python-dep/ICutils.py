"""
Binned-kernel non-Gaussian initial conditions, dealiased with the 3/2 rule.

    Phi_NG(k) = Phi_G(k) + fNL * Q(k)
    Q(k)      = sum_{k1 + k2 = k} K(|k1|, |k2|, |k|) Phi_G(k1) Phi_G(k2) / N^d
    K         ~ sum_{ijl} alpha_ijl Theta_i(k1) Theta_j(k2) Theta_l(k3)     (top-hat bins)

quadratic_term(..., basis=) picks the binning: "tophat" (above), "cubic" (Lagrange psi_i in ln k on
all three legs) or "hybrid" (Lagrange on k1, k2; per-bin cubic in u on k3). The description below
is for top-hats; the other bases replace Theta_i by psi_i on the inputs and Theta_l by their
output functions, with the same FFT counts except contract + hybrid (4 Nb forward FFTs).

Two equivalent evaluations of Q (exactly equal; "contract" is the default):

  method="pairs"     one forward FFT per pair i <= j, weighted by g_ij(k) = alpha_ij[l(k)].
                     Nb + Nb(Nb+1)/2 FFTs (230 for Nb = 20). Kept as a cross-check.

  method="contract"  swap the sums: since g_ij(k) = sum_l alpha_ijl Theta_l(k),
                         Q(k) = sum_l Theta_l(k) FT[S_l](k),
                         S_l(x) = sum_{i<=j} w_ij alpha_ijl Phi_i(x) Phi_j(x),
                     S_l is a per-pixel quadratic form in the shell fields (a matrix multiply,
                     no FFTs), so the cost is Nb inverse + Nb forward FFTs (40 for Nb = 20).

Dealiasing: every real-space product is formed on a padded grid of M = 3N/2 points per side
(Grid.M). Shells are zero-padded N -> M before the inverse FFT; the forward FFT of each product
is truncated M -> N, which discards all modes |k_i| >= kNyq, aliased ones included. Bins may
therefore extend up to kmax = kNyq. With pad=1 (M = N) there is no dealiasing, and kmax must
be <= (2/3) kNyq for an alias-free result.

Conventions: scipy.fft, unnormalised forward transform; Fourier-space arrays use the rfftn layout
(last axis halved). The Nyquist plane is always dropped.

Binned kernels as plain functions of (k1, k2, k3), for checking the binning against theory
(each matches the kernel quadratic_term uses for the same basis):

  binned_K   top-hat in all three legs, alpha_ijl at the bin centres
  cubic_K    cubic Lagrange in ln k (4-node stencil per gap) in all three legs
  hybrid_K   cubic Lagrange in k1, k2; per-bin cubic in u = ln k3 on the output leg (paper eqs. 2.6-2.9)

Shape templates S(k1, k2, k3) and their kernels K = S / [(k1 k2 k3)^2 sum_{i<j} (k_i k_j)^-3]
are normalised so that S = 3 and K = 1 at the equilateral point.

Numerical QSF shape (qsf_kernel, qsf_shapefunction, qsf_bispectrum): the exact quasi-single-field
triple-exchange result, interpolated from the Im J(nu; r2, r3) tables in collider/data/qsf-J that
generate-qsf-kernel.py writes. S_qsf / K_qsf are the Chen-Wang template sqrt(kappa) Y_nu(8 kappa).
"""


import itertools
import os
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
from scipy import special
from scipy.interpolate import RectBivariateSpline

_FFT_KW = dict(workers=-1)          # multithreaded FFTs


# --------------------------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------------------------

@dataclass
class Grid:
    N: int
    L: float
    ndim: int
    pix: float
    kf: float           # fundamental mode 2 pi / L
    kNyq: float         # Nyquist pi N / L
    kgrid: np.ndarray   # |k| on the rfftn layout, shape (N,)*(ndim-1) + (N//2+1,)
    M: int              # padded size for dealiased products (3/2 rule)

    @property
    def shape(self):
        return (self.N,) * self.ndim

    @property
    def pshape(self):
        return (self.M,) * self.ndim

    @property
    def axes(self):
        return tuple(range(-self.ndim, 0))


def make_grid(N, L, ndim=3, pad=1.5):
    
    """Periodic box of side L with N points per side; products are formed on M = pad*N."""
    
    assert N % 2 == 0, "N must be even"
    pix = L / N
    kfull = 2 * np.pi * np.fft.fftfreq(N, d=pix)
    khalf = 2 * np.pi * np.fft.rfftfreq(N, d=pix)
    kk = np.meshgrid(*([kfull] * (ndim - 1) + [khalf]), indexing="ij", sparse=True)
    kgrid = np.sqrt(sum(k**2 for k in kk))
    M = 2 * int(np.ceil(pad * N / 2))
    return Grid(N, L, ndim, pix, 2 * np.pi / L, np.pi * N / L, kgrid, M)


def resample_k(fk, n_from, n_to, ndim):
    
    """Zero-pad (n_to > n_from) or truncate (n_to < n_from) an rfftn array.

    Copies the modes |k_i| < min(n_from, n_to)/2 on every axis and drops the Nyquist plane.
    The factor (n_to/n_from)^ndim keeps the real-space field unchanged under the unnormalised
    forward FFT, so padding = exact Fourier interpolation, truncation = ideal low-pass.
    """
    
    n = min(n_from, n_to)
    h = n // 2
    full = [(slice(0, h), slice(0, h)),                                   # k >= 0
            (slice(n_from - h + 1, n_from), slice(n_to - h + 1, n_to))]   # k < 0
    half = [(slice(0, h), slice(0, h))]                                   # rfft axis
    out = np.zeros((n_to,) * (ndim - 1) + (n_to // 2 + 1,), dtype=fk.dtype)
    for combo in itertools.product(*([full] * (ndim - 1) + [half])):
        out[tuple(c[1] for c in combo)] = fk[tuple(c[0] for c in combo)]
    return out * (n_to / n_from) ** ndim


# --------------------------------------------------------------------------------------------
# Gaussian field
# --------------------------------------------------------------------------------------------

def band_power(grid, Pfunc, kmin, kmax):
    
    """P(|k|) on the rfft layout, zero outside [kmin, kmax)."""
    
    Pgrid = np.zeros_like(grid.kgrid)
    band = (grid.kgrid >= kmin) & (grid.kgrid < kmax)
    Pgrid[band] = Pfunc(grid.kgrid[band])
    return Pgrid


def gaussian_field(grid, Pgrid, rng):
    
    """Real Gaussian field with power spectrum Pgrid (continuum normalisation)."""
    
    white = rng.standard_normal(grid.shape)
    fk = sfft.rfftn(white, **_FFT_KW) * np.sqrt(Pgrid / grid.pix**grid.ndim)
    return sfft.irfftn(fk, s=grid.shape, axes=grid.axes, **_FFT_KW)


# --------------------------------------------------------------------------------------------
# Bins and kernel table
# --------------------------------------------------------------------------------------------

def log_bins(kmin, kmax, Nb):
    
    """Log-spaced edges and geometric centres."""
    
    edges = np.geomspace(kmin, kmax, Nb + 1)
    return edges, np.sqrt(edges[:-1] * edges[1:])


def bin_index(k, edges):
    
    """Bin of each k; -1 for anything outside [edges[0], edges[-1])."""
    
    Nb = len(edges) - 1
    ib = np.digitize(k, edges) - 1
    ib[(ib < 0) | (ib >= Nb)] = -1
    return ib


def kernel_table(K, centres):
    
    """alpha_ijl = K(k_i, k_j, k_l) at bin centres, symmetrised in the two input legs.

    K must be element-wise (broadcastable) in (k1, k2, k3), with k3 the output leg.
    """
    
    c = np.asarray(centres)
    alpha = K(c[:, None, None], c[None, :, None], c[None, None, :]) * np.ones((c.size,) * 3)
    return 0.5 * (alpha + alpha.transpose(1, 0, 2))


def binned_K(edges, alpha):
    
    """The binned kernel as an ordinary function of (k1, k2, k3); zero if any leg is out of band."""
    
    Nb = len(edges) - 1
    alpha_pad = np.zeros((Nb + 1,) * 3)
    alpha_pad[:Nb, :Nb, :Nb] = alpha          # index -1 lands on the zero slice

    def K(k1, k2, k3):
        k1, k2, k3 = np.broadcast_arrays(k1, k2, k3)
        return alpha_pad[bin_index(k1, edges), bin_index(k2, edges), bin_index(k3, edges)]
    return K


def triangle_mask(k1, k2, k3):

    """True where (k1, k2, k3) close a triangle."""

    return (k1 + k2 >= k3) & (k2 + k3 >= k1) & (k3 + k1 >= k2)


# Cubic Lagrange basis ---------------------------------------------------------------------

def lagrange_weights(k, edges, ends="clamp"):

    """Cubic Lagrange weights in ln k on the bin centres: returns (idx, w), each (4,) + k.shape.

    For k between nodes j and j+1 the stencil is nodes j-1..j+2 (clipped to 0..Nb-1 at the ends),
    and K(k) ~ sum_m w[m] K(node idx[m]). ends="clamp" puts all weight on the end node outside
    the first/last centre; "extrapolate" extends the end cubics instead. Zero out of band.
    """

    edges = np.asarray(edges, dtype=float)
    k = np.asarray(k, dtype=float)
    xn = np.log(np.sqrt(edges[:-1] * edges[1:]))              # node positions in ln k
    n = xn.size
    assert n >= 4, "cubic Lagrange needs at least 4 bins"

    kk = k.ravel()
    inband = (kk >= edges[0]) & (kk < edges[-1])
    x = np.log(np.where(inband, kk, edges[0]))                 # safe log; out-of-band points are zeroed below

    base = np.clip(np.searchsorted(xn, x, side="right") - 2, 0, n - 4)
    idx = base + np.arange(4)[:, None]                         # (4, npts) stencil node indices
    xs = xn[idx]
    w = np.ones(idx.shape)
    for m in range(4):
        for q in range(4):
            if q != m:
                w[m] *= (x - xs[q]) / (xs[m] - xs[q])

    if ends == "clamp":
        for outside, node in ((x <= xn[0], 0), (x >= xn[-1], n - 1)):
            idx[:, outside] = node
            w[:, outside] = 0.0
            w[0, outside] = 1.0
    elif ends != "extrapolate":
        raise ValueError(f"ends must be 'clamp' or 'extrapolate', not {ends!r}")

    w[:, ~inband] = 0.0
    return idx.reshape((4,) + k.shape), w.reshape((4,) + k.shape)


def psi(i, k, edges, ends="clamp"):

    """The i-th cubic Lagrange basis function psi_i(k) (the smooth analogue of Theta_i)."""

    idx, w = lagrange_weights(k, edges, ends)
    return np.where(idx == i, w, 0.0).sum(axis=0)


def cubic_K(edges, alpha, ends="clamp"):

    """The kernel with cubic Lagrange interpolation in all three legs, as a function of (k1, k2, k3)."""

    def K(k1, k2, k3):
        k1, k2, k3 = np.broadcast_arrays(k1, k2, k3)
        (i1, w1), (i2, w2), (i3, w3) = (lagrange_weights(k, edges, ends) for k in (k1, k2, k3))
        out = np.zeros(k1.shape)
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    out += w1[a] * w2[b] * w3[c] * alpha[i1[a], i2[b], i3[c]]
        return out
    return K


# Hybrid: Lagrange on k1, k2; per-bin cubic on k3 ------------------------------------------

def hybrid_table(K, edges, slopes="fd", eps=1e-5):

    """Per-bin cubic coefficients c_a[i, j, l] (shape (4, Nb, Nb, Nb)) for the output leg.

    In bin l, K(k_i, k_j, k3) ~ c0 + c1 u + c2 u^2 + c3 u^3 with u = (ln k3 - ln k_l) / bin width,
    fixed by K at the bin centre and both edges plus the edge slopes. slopes="fd" takes the slopes
    by finite differences of neighbouring edge values (as in the paper / Aarambam); "exact" uses a
    central difference of step eps in ln k3 (more accurate for smooth analytic kernels).
    """

    edges = np.asarray(edges, dtype=float)
    c = np.sqrt(edges[:-1] * edges[1:])
    n = c.size
    I, J = c[:, None, None], c[None, :, None]
    Ke = K(I, J, edges[None, None, :]) * np.ones((n, n, n + 1))    # K at the k3 edges
    Kc = K(I, J, c[None, None, :]) * np.ones((n, n, n))            # K at the k3 centres
    x = np.log(edges)

    if slopes == "fd":
        d = np.empty_like(Ke)
        d[..., 1:-1] = (Ke[..., 2:] - Ke[..., :-2]) / (x[2:] - x[:-2])
        d[..., 0] = (Ke[..., 1] - Ke[..., 0]) / (x[1] - x[0])
        d[..., -1] = (Ke[..., -1] - Ke[..., -2]) / (x[-1] - x[-2])
    elif slopes == "exact":
        e3 = edges[None, None, :]
        d = (K(I, J, e3 * np.exp(eps)) - K(I, J, e3 * np.exp(-eps))) / (2 * eps) * np.ones_like(Ke)
    else:
        raise ValueError(f"slopes must be 'fd' or 'exact', not {slopes!r}")

    w = np.diff(x)                                       # bin widths in ln k
    ym, yp, y0 = Ke[..., :-1], Ke[..., 1:], Kc           # edge and centre values
    dm, dp = d[..., :-1] * w, d[..., 1:] * w             # edge slopes in u units
    D = yp - ym
    c3 = (dp + dm) - 2 * D                               # odd part: edge values + mean edge slope
    c1 = D - c3 / 4
    c2 = 2 * (yp + ym - 2 * y0)                          # even part: centre + edge values
    coeff = np.stack([y0, c1, c2, c3])
    return 0.5 * (coeff + coeff.transpose(0, 2, 1, 3))  # symmetrise in the two input legs


def hybrid_K(edges, coeff, ends="clamp"):

    """The hybrid kernel as a function of (k1, k2, k3); zero if k3 is out of band."""

    edges = np.asarray(edges, dtype=float)
    lnc = np.log(np.sqrt(edges[:-1] * edges[1:]))
    w = np.diff(np.log(edges))

    def K(k1, k2, k3):
        k1, k2, k3 = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (k1, k2, k3)))
        (i1, w1), (i2, w2) = (lagrange_weights(k, edges, ends) for k in (k1, k2))
        l = bin_index(k3, edges)
        ok = l >= 0
        l = np.where(ok, l, 0)
        u = (np.log(np.where(ok, k3, edges[0])) - lnc[l]) / w[l]
        out = np.zeros(k1.shape)
        for a in range(4):
            for b in range(4):
                C = coeff[:, i1[a], i2[b], l]
                out += w1[a] * w2[b] * (C[0] + u * (C[1] + u * (C[2] + u * C[3])))
        return np.where(ok, out, 0.0)
    return K


# Kernel templates -------------------------------------------------------------------------

def K_local(k1, k2, k3):

    return np.ones(np.broadcast(k1, k2, k3).shape)


def K_osc(k1, k2, k3, mu=4.0, Delta=1.5, delta=0.5):

    """Collider-like toy kernel (used by make_Q.py and the MPI tests):
    (k_min/k_max)^Delta cos(mu ln(k_min/k_max) + delta). Not the QSF-osc template below."""

    kmin = np.minimum(np.minimum(k1, k2), k3)
    kmax = np.maximum(np.maximum(k1, k2), k3)
    lnr = np.log(kmin / kmax)
    return np.exp(Delta * lnr) * np.cos(mu * lnr + delta)


# Shape templates S(k1, k2, k3) and their kernels (S = 3, K = 1 at the equilateral point) ---

def shape_to_kernel(S, k1, k2, k3):

    """K = S / [(k1 k2 k3)^2 ((k1 k2)^-3 + (k2 k3)^-3 + (k3 k1)^-3)]."""

    return S / (k1 * k2 * k3)**2 / ((k1 * k2)**-3 + (k2 * k3)**-3 + (k3 * k1)**-3)


def S_local(k1, k2, k3):

    return k1**2 / k2 / k3 + k2**2 / k1 / k3 + k3**2 / k1 / k2


def S_equil(k1, k2, k3):

    T1 = (k1 * k2)**-3 + (k2 * k3)**-3 + (k3 * k1)**-3
    T2 = (k1 * k2 * k3)**-2
    T3 = (k1**-1 * k2**-2 * k3**-3) + (k2**-1 * k1**-2 * k3**-3) + \
         (k2**-1 * k3**-2 * k1**-3) + (k3**-1 * k2**-2 * k1**-3) + \
         (k3**-1 * k1**-2 * k2**-3) + (k1**-1 * k3**-2 * k2**-3)
    return 3 * (k1 * k2 * k3)**2 * (-T1 - 2 * T2 + T3)


def K_equil(k1, k2, k3):

    return shape_to_kernel(S_equil(k1, k2, k3), k1, k2, k3)



## OLD templates from Dhayaa's paper...

# def S_qsf(k1, k2, k3, nu):

#     """Quasi-single-field shape, sqrt(kappa) Y_nu(8 kappa) with kappa = k1 k2 k3 / (k1 + k2 + k3)^3."""

#     kappa = (k1 * k2 * k3) / (k1 + k2 + k3)**3
#     return 9 * (3 * kappa)**0.5 * special.yv(nu, 8 * kappa) / special.yv(nu, 8 / 27)


# def K_qsf(k1, k2, k3, nu):

#     return shape_to_kernel(S_qsf(k1, k2, k3, nu), k1, k2, k3)


# def S_qsfosc(k1, k2, k3, nu, omega, delta, A=4.0, cut=None):

#     """QSF times collider oscillations: S_qsf [1 + A/2 sum_{a != c} cos(omega ln(k_a/k_c) + delta)],
#     each term kept only where k_c/k_a < cut (cut=None keeps all), normalised to S = 3 at equilateral."""

#     ks = (k1, k2, k3)
#     osc = 0.0
#     for a, c in itertools.permutations(range(3), 2):
#         term = np.cos(omega * np.log(ks[a] / ks[c]) + delta)
#         osc = osc + (term if cut is None else term * (ks[c] / ks[a] < cut))
#     osc_equil = 6 * np.cos(delta) if (cut is None or cut > 1) else 0.0
#     return S_qsf(k1, k2, k3, nu) * (1 + 0.5 * A * osc) / (1 + 0.5 * A * osc_equil)


# def K_qsfosc(k1, k2, k3, nu, omega, delta, A=4.0, cut=None):

#     return shape_to_kernel(S_qsfosc(k1, k2, k3, nu, omega, delta, A=A, cut=cut), k1, k2, k3)


# Numerical QSF shape, from the J tables of generate-qsf-kernel.py ----------------------------
#
# The table holds Im J(nu; r2, r3) at node ratios r = k/k1 (k1 the largest side), r from 1 down
# to k_min/k_max. We interpolate, in (ln r2, ln r3), the bounded kernel factor
#     F(r2, r3) = (r2 r3)^{3/2} / (1 + r2^3 + r3^3) * Im J(nu; r2, r3),
# rather than Im J itself, which grows like a power of 1/r for light fields.
# The kernel is then K = F(r2, r3) / F(1, 1), which is 1 at the equilateral point.


# The J tables: $COLLIDER_QSF_J if set, else collider/data/qsf-J next to this folder (collider/python-dep)
QSF_J_FOLDER = os.environ.get("COLLIDER_QSF_J") or os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "qsf-J"))


def qsf_J_file(nu, folder=QSF_J_FOLDER):

    """Path of the J table for index nu: real for light fields (0.4), imaginary for heavy (2j)."""

    nu = complex(nu)
    return os.path.join(folder, f"J_nu_{nu.real:.6f}{nu.imag:+.6f}j.npz")


def load_qsf_J(nu, folder=QSF_J_FOLDER):

    """Load the J table for index nu. Returns a dict with r (1 down to k_min/k_max), J (Im J on
    the r x r grid), nu, m (in units of H), Nb, k_min, k_max. A missing nu is an error that
    lists the tables there are."""

    path = qsf_J_file(nu, folder)
    if not os.path.exists(path):
        have = sorted(f[5:-4] for f in os.listdir(folder) if f.startswith("J_nu_") and f.endswith(".npz"))
        raise FileNotFoundError(f"no J table for nu = {complex(nu)} in {folder}; available nu: {', '.join(have)}")
    with np.load(path) as d:
        return {key: d[key] for key in d.files}


_QSF_SPLINES = {}                # (nu, folder) -> (spline of F in (ln r2, ln r3), F(1,1), smallest r)


def qsf_spline(nu, folder=QSF_J_FOLDER):

    """Bicubic spline of F on the table's (ln r, ln r) grid, built once per nu.
    Returns (spline, F(1, 1), smallest r in the table)."""

    key = (complex(nu), folder)
    if key not in _QSF_SPLINES:
        d = load_qsf_J(nu, folder)
        r, J = d["r"][::-1], d["J"][::-1, ::-1]        # the spline wants increasing ln r
        r2, r3 = r[:, None], r[None, :]
        F = (r2 * r3)**1.5 / (1 + r2**3 + r3**3) * J

        lnr = np.log(r)
        spline = RectBivariateSpline(lnr, lnr, F, kx=3, ky=3)   # s = 0: passes through every table value
        _QSF_SPLINES[key] = (spline, F[-1, -1], r[0])  # F(1, 1) is the last entry after reversing
    return _QSF_SPLINES[key]


def sorted_ratios(k1, k2, k3):

    """(r2, r3) = (k_mid/k_max, k_min/k_max) for any order of k1, k2, k3. Works on arrays."""

    k = np.sort(np.stack(np.broadcast_arrays(k1, k2, k3)).astype(float), axis=0)
    return k[1] / k[2], k[0] / k[2]


def qsf_kernel(nu, k1, k2, k3, folder=QSF_J_FOLDER):

    """The QSF kernel K(k1, k2, k3) (eq. 22 of NG-shapes.tex), normalised to K = 1 at the
    equilateral point, from a bicubic spline of the J table. Works on arrays, any order of
    k1, k2, k3. Ratios below the table's k_min/k_max are an error, not extrapolated.
    For kernel_table / hybrid_table pass lambda k1, k2, k3: qsf_kernel(nu, k1, k2, k3)."""

    spline, F11, r_min = qsf_spline(nu, folder)
    r2, r3 = sorted_ratios(k1, k2, k3)

    if np.any(r3 < r_min * (1 - 1e-9)):
        raise ValueError(f"a ratio k_min/k_max is below the table's {r_min:.3g}; rebuild with a wider k range")

    F = spline.ev(np.log(r2), np.log(r3)).reshape(np.shape(r2))   # scalar in, scalar out
    return F / F11


def qsf_shapefunction(nu, k1, k2, k3, folder=QSF_J_FOLDER):

    """The QSF shape function S(k1, k2, k3), normalised to S = 3 at the equilateral point
    (the general recipe of NG-shapes.tex). It follows from the kernel by
        S = K (k1 k2 k3)^2 [(k1k2)^-3 + (k2k3)^-3 + (k3k1)^-3] = K (k1^3 + k2^3 + k3^3) / (k1 k2 k3),
    which with k1 the largest side is S = 3 sqrt(r2 r3) Im J(nu; r2, r3) / Im J(nu; 1, 1)."""

    k1, k2, k3 = (np.asarray(k, dtype=float) for k in (k1, k2, k3))
    K = qsf_kernel(nu, k1, k2, k3, folder)
    return K * (k1**3 + k2**3 + k3**3) / (k1 * k2 * k3)


def qsf_bispectrum(nu, k1, k2, k3, A=1.0, folder=QSF_J_FOLDER):

    """The QSF template bispectrum, i.e. the bispectrum per unit f_NL, for P(k) = A k^-3:
        B = 2 A^2 S / (k1 k2 k3)^2 = 2 K [P1 P2 + P2 P3 + P3 P1].
    A = 1 (default) gives the k-dependence only. For the potential Phi pass
    A = A_Phi = 18 pi^2 P_zeta / 25, and multiply by f_NL^Phi for the physical bispectrum."""

    k1, k2, k3 = (np.asarray(k, dtype=float) for k in (k1, k2, k3))
    S = qsf_shapefunction(nu, k1, k2, k3, folder)
    return 2 * A**2 * S / (k1 * k2 * k3)**2


# --------------------------------------------------------------------------------------------
# The quadratic term
# --------------------------------------------------------------------------------------------

def _padded_ifft(fk, grid):
    
    """IFT of an N-grid rfftn array onto the padded M grid, flattened."""
    
    sk = resample_k(fk, grid.N, grid.M, grid.ndim)
    return sfft.irfftn(sk, s=grid.pshape, axes=grid.axes, **_FFT_KW).ravel()


def shell_fields(phik, ibin, Nb, grid):
    
    """Phi_i(x) = IFT[Theta_i(k) Phi(k)] for all i, on the padded M grid: (Nb, M**ndim)."""
    
    out = np.empty((Nb, grid.M**grid.ndim))
    for i in range(Nb):
        out[i] = _padded_ifft(np.where(ibin == i, phik, 0), grid)
    return out


def _truncated_fft(field_M, grid):
    
    """rfftn on the M grid, truncated back to the N grid (drops |k_i| >= kNyq)."""
    
    Fk = sfft.rfftn(field_M.reshape(grid.pshape), **_FFT_KW)
    return resample_k(Fk, grid.M, grid.N, grid.ndim)


def _grid_basis(kgrid, edges, basis, ends):
    
    """Everything the quadratic term needs about the basis, evaluated on the |k| array kgrid
    (the full rfft grid here, or one rank's Fourier slab in ng_mpi).

    Returns (psi_in, out_terms, g_out):
      psi_in(i)  -> input filter of leg i on the grid (Theta_i, or the Lagrange psi_i)
      out_terms  -> list of (p, B) with B(n) the output weight of output function n on the grid;
                    the table entry multiplying B(n) is alpha[i, j, n] (tophat, cubic) or
                    coeff[p, i, j, n] (hybrid, p = power of u)            [used by contract]
      g_out(t)   -> the output-leg kernel g_ij(k) on the grid, given the table slice t = alpha[i, j]
                    (or coeff[:, i, j] for hybrid)                          [used by pairs]
    """
    
    ibin = bin_index(kgrid, edges)
    if basis == "tophat":
        psi_in = lambda i: (ibin == i).astype(float)
        g_out = lambda t: np.append(t, 0.0)[ibin]                          # index -1 -> 0
        return psi_in, [(None, psi_in)], g_out

    lidx, lw = lagrange_weights(kgrid, edges, ends)
    psi_in = lambda i: np.where(lidx == i, lw, 0.0).sum(axis=0)
    if basis == "cubic":
        g_out = lambda t: sum(lw[m] * t[lidx[m]] for m in range(4))
        return psi_in, [(None, psi_in)], g_out

    if basis == "hybrid":
        lnc = np.log(np.sqrt(edges[:-1] * edges[1:]))
        ok = ibin >= 0
        l = np.where(ok, ibin, 0)
        u = (np.log(np.where(ok, kgrid, edges[0])) - lnc[l]) / np.diff(np.log(edges))[l]
        g_out = lambda t: ok * (t[0][l] + u * (t[1][l] + u * (t[2][l] + u * t[3][l])))
        return psi_in, [(p, lambda n, p=p: (ibin == n) * u**p) for p in range(4)], g_out

    raise ValueError(f"basis must be 'tophat', 'cubic' or 'hybrid', not {basis!r}")


def quadratic_term(phi, grid, edges, alpha, method="contract", basis="tophat", ends="clamp",
                   chunk=2**15):
    
    """Q(x) for a Gaussian field phi, dealiased on the padded grid. Mean zero (k=0 out of band).

    basis   "tophat"  K ~ sum alpha_ijl Theta_i(k1) Theta_j(k2) Theta_l(k)
            "cubic"   K ~ sum alpha_ijl psi_i(k1) psi_j(k2) psi_l(k)          (Lagrange in ln k)
            "hybrid"  K ~ sum psi_i(k1) psi_j(k2) Theta_l(k) sum_p c_pijl u_l(k)^p
    alpha   (Nb, Nb, Nb) from kernel_table for "tophat"/"cubic"; (4, Nb, Nb, Nb) from hybrid_table
            for "hybrid". Must be symmetric in the two input legs (both table builders are).
    ends    end treatment of the Lagrange basis ("clamp" or "extrapolate").

    Both methods use the same input fields Phi_i = IFT[psi_i Phi] and give the same Q:
      pairs     Q = sum_{i<=j} w_ij g_ij(k) FT[Phi_i Phi_j], g_ij(k) = output-leg kernel
      contract  Q = sum_n B_n(k) FT[S_n], S_n = sum_{i<=j} w_ij T_ijn Phi_i Phi_j
                (Nb output functions B_n for tophat/cubic, 4 Nb for hybrid: one set per power of u)

    Peak memory ~ Nb padded real grids (the input fields), 2 Nb for contract with "hybrid".
    """
    
    Nb = len(edges) - 1
    want = (4, Nb, Nb, Nb) if basis == "hybrid" else (Nb, Nb, Nb)
    if np.shape(alpha) != want:
        raise ValueError(f"basis={basis!r} needs a table of shape {want}, got {np.shape(alpha)}")

    psi_in, out_terms, g_out = _grid_basis(grid.kgrid, edges, basis, ends)
    phik = sfft.rfftn(phi, **_FFT_KW)
    shells = np.empty((Nb, grid.M**grid.ndim))
    for i in range(Nb):
        shells[i] = _padded_ifft(psi_in(i) * phik, grid)
    Qk = np.zeros_like(phik)

    if method == "contract":
        
        # One pass per output group (1 for tophat/cubic, 4 for hybrid). S_n = A @ (pair products),
        # A[n, p] = w_p T[i_p, j_p, n], done in pixel chunks so the (Npairs, chunk) block stays
        # small. The last group overwrites the shells in place; earlier ones need a buffer.
        
        iu, ju = np.triu_indices(Nb)
        wts = np.where(iu == ju, 1.0, 2.0)
        buf = np.empty_like(shells) if len(out_terms) > 1 else None
        for g, (p, B) in enumerate(out_terms):
            T = alpha if p is None else alpha[p]
            A = (T[iu, ju, :] * wts[:, None]).T                            # (Nb, Npairs)
            S = shells if g == len(out_terms) - 1 else buf
            for s in range(0, shells.shape[1], chunk):
                blk = shells[:, s:s + chunk]
                S[:, s:s + chunk] = A @ (blk[iu] * blk[ju])
            for n in range(Nb):
                Bn = B(n)
                if np.any(Bn):
                    Qk += Bn * _truncated_fft(S[n], grid)

    elif method == "pairs":
        
        for i in range(Nb):
            for j in range(i, Nb):
                w = 1.0 if i == j else 2.0
                g_ij = g_out(alpha[:, i, j] if basis == "hybrid" else alpha[i, j])
                Qk += w * g_ij * _truncated_fft(shells[i] * shells[j], grid)

    else:
        raise ValueError(f"unknown method {method!r}")

    return sfft.irfftn(Qk, s=grid.shape, axes=grid.axes, **_FFT_KW)


def ng_field(phi, grid, edges, alpha, fNL, **kw):
    """Phi_NG = Phi_G + fNL * Q."""
    return phi + fNL * quadratic_term(phi, grid, edges, alpha, **kw)


'''
# --------------------------------------------------------------------------------------------
# Brute force (tiny grids only): the convolution summed mode by mode, without aliasing
# --------------------------------------------------------------------------------------------

def brute_force_quadratic(phi, grid, K, kmin, kmax):
    """Q via the direct double sum over modes, the exact (continuum, alias-free) answer.

        Q~(k) = N^{-d} sum_{k1} K(|k1|, |k - k1|, |k|) phi~(k1) phi~(k - k1)

    k - k1 is the true difference vector (no wrap-around); every leg is restricted to
    [kmin, kmax). Cost O(N^{2d}).
    """
    d, N = grid.ndim, grid.N
    phik = np.fft.fftn(phi).ravel()
    nvec = np.round(np.fft.fftfreq(N) * N).astype(int)              # signed integer modes
    idx = np.indices(grid.shape).reshape(d, -1).T                    # (Npix, d) array indices
    nk = nvec[idx]                                                   # (Npix, d) signed modes
    kmag = grid.kf * np.sqrt((nk**2).sum(-1))
    inband = (kmag >= kmin) & (kmag < kmax)

    a = np.flatnonzero(inband)                                       # output modes
    b = a                                                            # input leg 1
    diff = nk[a][:, None, :] - nk[b][None, :, :]                     # true k - k1, (a, b, d)
    fits = np.all(np.abs(diff) < N // 2, axis=-1)                    # representable on the grid
    c = np.ravel_multi_index(np.moveaxis(diff % N, -1, 0), grid.shape)
    valid = fits & inband[c]
    Kv = np.zeros(c.shape)
    A, B = np.broadcast_to(a[:, None], c.shape), np.broadcast_to(b[None, :], c.shape)
    Kv[valid] = K(kmag[B[valid]], kmag[c[valid]], kmag[A[valid]])

    Qk = np.zeros(N**d, dtype=complex)
    Qk[a] = (Kv * phik[b][None, :] * phik[c]).sum(1) / N**d
    return np.fft.ifftn(Qk.reshape(grid.shape)).real
'''

