"""Shared pieces of the late-time measurements for the spin2_PNG test box
(matter_response.py, halo_response.py).

Conventions
  * Positions in Mpc/h comoving, wrapped into [0, L). Velocities in km/s (peculiar).
  * Line of sight = x axis (as in arXiv:2609.35713). Redshift space:
        x_s = x + v_x (1 + z) / (100 E(z))      [Mpc/h; H(z) = 100 h E(z) km/s/Mpc]
  * Density fields are CIC-assigned on an NGRID^3 mesh, Fourier transformed with rfftn (axes x, y, z;
    the half axis is z, so the line of sight is a full axis) and divided by the CIC window.
  * Multipoles: P_l(k) = (2l + 1) < L_l(mu) X(k) > over the modes of a k bin, mu = k_x / k,
    X = V Re[a(k) b*(k)] for the fields a, b (V = L^3; delta_k normalised as fftn / NGRID^3).
"""
import numpy as np
import numba


def E_of_z(z, Om):
    """H(z)/H0 for flat LCDM without radiation (what Abacus integrates for this cosmology)."""
    return np.sqrt(Om * (1 + z) ** 3 + 1 - Om)


def rsd_shift(z, Om):
    """Mpc/h of line-of-sight displacement per km/s of peculiar velocity."""
    return (1 + z) / (100.0 * E_of_z(z, Om))


@numba.njit(parallel=True)
def _cic(grid, pos, shift, vlos, L):
    """Add particles to grid (NGRID^3, float64) with CIC weights. shift * vlos is added to x.

    Parallel over slabs of the x index: each thread owns the particles whose lower x cell is in its
    slab parity class, so no two threads write the same cell (two passes: even slabs, odd slabs).
    """
    n = grid.shape[0]
    npart = pos.shape[0]
    nth = numba.get_num_threads()
    nslab = max(2, 2 * nth)
    while n % nslab != 0 or n // nslab < 2:
        nslab -= 2
        if nslab < 2:
            nslab = 2
            break
    width = n // nslab
    scale = n / L
    slab = np.empty(npart, np.int32)
    for i in numba.prange(npart):
        x = (pos[i, 0] + shift * vlos[i]) * scale
        ix = int(np.floor(x)) % n
        slab[i] = ix // width
    for parity in range(2):
        for s in numba.prange(nslab // 2):
            mine = 2 * s + parity
            for i in range(npart):
                if slab[i] != mine:
                    continue
                x = (pos[i, 0] + shift * vlos[i]) * scale
                y = pos[i, 1] * scale
                z = pos[i, 2] * scale
                fx, fy, fz = np.floor(x), np.floor(y), np.floor(z)
                dx, dy, dz = x - fx, y - fy, z - fz
                ix, iy, iz = int(fx) % n, int(fy) % n, int(fz) % n
                jx, jy, jz = (ix + 1) % n, (iy + 1) % n, (iz + 1) % n
                grid[ix, iy, iz] += (1 - dx) * (1 - dy) * (1 - dz)
                grid[ix, iy, jz] += (1 - dx) * (1 - dy) * dz
                grid[ix, jy, iz] += (1 - dx) * dy * (1 - dz)
                grid[ix, jy, jz] += (1 - dx) * dy * dz
                grid[jx, iy, iz] += dx * (1 - dy) * (1 - dz)
                grid[jx, iy, jz] += dx * (1 - dy) * dz
                grid[jx, jy, iz] += dx * dy * (1 - dz)
                grid[jx, jy, jz] += dx * dy * dz


def cic_add(grid, pos, L, vlos=None, shift=0.0):
    """CIC-assign pos [n, 3] (any real dtype, any periodic image) onto grid; optional RSD along x."""
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    if vlos is None:
        vlos = np.zeros(len(pos), np.float32)
        shift = 0.0
    _cic(grid, pos, float(shift), np.ascontiguousarray(vlos, dtype=np.float32), float(L))


def to_delta_k(grid):
    """Counts on the mesh -> delta_k (rfftn / N^3), CIC window divided out, DC set to zero."""
    n = grid.shape[0]
    dk = np.fft.rfftn(grid / grid.mean() - 1.0) / n ** 3
    w = np.sinc(np.fft.fftfreq(n)) ** 2
    wz = np.sinc(np.fft.rfftfreq(n)) ** 2
    dk /= w[:, None, None] * w[None, :, None] * wz[None, None, :]
    dk[0, 0, 0] = 0.0
    return dk.astype(np.complex64)


class Binner:
    """k bins and Legendre weights on the rfftn grid, for multipoles about the x axis."""

    def __init__(self, n, L, kmin, kmax, dk):
        self.n, self.L = n, L
        kf = 2 * np.pi / L
        kx = np.fft.fftfreq(n, 1.0 / n)[:, None, None] * kf
        ky = np.fft.fftfreq(n, 1.0 / n)[None, :, None] * kf
        kz = np.fft.rfftfreq(n, 1.0 / n)[None, None, :] * kf
        k = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2).astype(np.float32)
        self.edges = np.arange(kmin, kmax + 0.5 * dk, dk)
        self.nb = len(self.edges) - 1
        ib = np.digitize(k, self.edges) - 1
        # each stored mode with 0 < kz < Nyquist stands for itself and its conjugate partner
        wgt = np.full(k.shape, 2.0, np.float32)
        wgt[:, :, 0] = 1.0
        if n % 2 == 0:
            wgt[:, :, -1] = 1.0
        sel = (ib >= 0) & (ib < self.nb)
        self.sel = sel
        self.ib = ib[sel]
        self.w = wgt[sel]
        mu2 = (kx ** 2 / np.maximum(k, 1e-30).astype(np.float64) ** 2 * np.ones_like(k))[sel]
        self.leg = {0: np.ones_like(mu2), 2: 2.5 * (3 * mu2 - 1),                 # (2l+1) L_l(mu)
                    4: 9.0 * (35 * mu2 ** 2 - 30 * mu2 + 3) / 8.0}
        self.nmodes = np.bincount(self.ib, self.w, self.nb)
        self.k = np.bincount(self.ib, self.w * k[sel], self.nb) / np.maximum(self.nmodes, 1)

    def power(self, a, b=None):
        """X(k) = V Re[a b*] on the selected modes (b = a for an auto spectrum)."""
        a = a[self.sel]
        b = a if b is None else b[self.sel]
        return (self.L ** 3 * (a.real * b.real + a.imag * b.imag)).astype(np.float64)

    def multipoles(self, X):
        """Mean and error of the mean of (2l+1) L_l(mu) X over each k bin, l = 0, 2, 4.

        The error is the scatter between modes, std / sqrt(N_modes): it treats modes as independent,
        which holds where the field is close to Gaussian (large scales)."""
        out = {}
        for l, leg in self.leg.items():
            v = leg * X
            m = np.bincount(self.ib, self.w * v, self.nb) / np.maximum(self.nmodes, 1)
            m2 = np.bincount(self.ib, self.w * v * v, self.nb) / np.maximum(self.nmodes, 1)
            out[l] = (m, np.sqrt(np.maximum(m2 - m * m, 0) / np.maximum(self.nmodes - 1, 1)))
        return out


def response(binner, X0, Xp, Xm, shot0=0.0, shotp=0.0, shotm=0.0):
    """The paper's response: [P_l(+f) - P_l(-f)] / P_l(0) for l = 0, 2 and / P_0(0) for l = 4.

    The numerator is binned from the per-mode difference Xp - Xm, so with matched phases its error
    reflects the difference only (cosmic variance largely cancels). Poisson shot noise (1 / nbar of
    each run; zero for matter and for cross spectra) is removed from the monopoles: shot0 in the
    denominator, shotp - shotm in the numerator. Returns {l: (response, error, P_l(0))}.
    """
    P0 = binner.multipoles(X0)
    D = binner.multipoles(Xp - Xm)
    out = {}
    for l in (0, 2, 4):
        den = P0[0][0] - shot0 if l in (0, 4) else P0[2][0]
        num = D[l][0] - (shotp - shotm if l == 0 else 0.0)
        out[l] = (num / den, D[l][1] / np.abs(den), P0[l][0] - (shot0 if l == 0 else 0.0))
    return out
