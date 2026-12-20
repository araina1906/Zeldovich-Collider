#ifndef COLLIDER_BASIS_H
#define COLLIDER_BASIS_H

// ====================================================================================
// BASIS OF THE HYBRID TABLE: what each grid mode contributes, given only |k|
// ====================================================================================
// The table (collider_table.h) approximates the kernel as
//     K(k1, k2, k3) ~ sum_{i,j} psi_i(k1) psi_j(k2) g_ij(k3).
// This file evaluates the two k-dependent pieces, mode by mode:
//
//   Input legs k1, k2: psi_i, the cubic Lagrange basis in ln k on the bin centres
//     c_i = sqrt(e_i e_{i+1}). At any k at most four psi_i are non-zero, i = base .. base+3:
//     psi_{base+m}(k) = w[m]. The shells of stage A are Phi_i = IFT[psi_i phi].
//     For k between nodes j and j+1 the stencil is nodes j-1 .. j+2, shifted to stay in 0 .. Nb-1.
//     Beyond the first / last centre, ends = clamp puts all weight on the end node;
//     extrapolate continues the end cubic. Zero outside [e_0, e_Nb).
//
//   Output leg k3: the bin l (e_l <= k < e_{l+1}) and the position in it
//     u = (ln k - ln c_l) / (ln e_{l+1} - ln e_l), in [-1/2, 1/2),
//     at which g_ij is evaluated (collider_table_g). Not kept: out of band, or a Nyquist mode.
//
// Everything is in double and follows collider/python-dep/ICutils.py (lagrange_weights, bin_index) and
// the Python reference pass collider_mpi.py (plane_kmag, nyquist_free, output_leg; not in this repository)
// operation for operation, so the two codes give the same numbers to rounding (checked by a test kept
// with the Python reference).
// Bitwise, except that a compiler fusing multiply-adds (FMA, on by default in optimised builds)
// moves |k| by up to 1 ulp: harmless, since the table's cubics agree at the bin edges.
// k is in the units of the edges: |k| = (2 pi / BoxSize) |n|.
// ====================================================================================

#include <math.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int Nb;
    int ends;              // COLLIDER_ENDS_CLAMP or COLLIDER_ENDS_EXTRAPOLATE (collider_table.h)
    double *edges;         // [Nb + 1], copied
    double *xn;            // [Nb] node positions ln c_i
    double *width;         // [Nb] bin widths ln e_{i+1} - ln e_i
} ColliderBasis;

// Sets up the basis for these edges. Needs Nb >= 4 (a cubic stencil) and positive, increasing
// edges. Returns 0, or non-zero with a one-line message in err (if not NULL) and B left empty.
int collider_basis_init(ColliderBasis *B, const double *edges, int Nb, int ends,
                        char *err, size_t errlen);

void collider_basis_free(ColliderBasis *B);

// Input legs: the stencil at k. Returns 1 in band, with psi_{base+m}(k) = w[m] (m = 0..3);
// 0 out of band, with base = 0 and w = 0.
int collider_basis_stencil(const ColliderBasis *B, double k, int *base, double w[4]);

// psi_i from a stencil
static inline double collider_basis_psi_of(int base, const double w[4], int i)
{
    const int m = i - base;
    return (m >= 0 && m < 4) ? w[m] : 0.0;
}

// Output leg: returns 1 in band, with the bin l and u; 0 out of band, with l = 0, u = 0.
// (The Nyquist part of "kept" is collider_nyquist_free.)
int collider_basis_output(const ColliderBasis *B, double k, int *l, double *u);

// Signed FFT frequency of index i on an n-point grid; index n/2 is -n/2 (as zpng_layout.kfreq).
static inline long collider_kfreq(long i, long n)
{
    return i < n / 2 ? i : i - n;
}

// |k| of mode (x, y, z) of an N^3 grid with fundamental kf = 2 pi / BoxSize, rounded as
// collider_mpi.py plane_kmag rounds it: sqrt((f_z kf)^2 + (f_x kf)^2 + (f_y kf)^2).
static inline double collider_kmag(long N, double kf, long y, long z, long x)
{
    const double fz = (double)collider_kfreq(z, N) * kf;
    const double fx = (double)collider_kfreq(x, N) * kf;
    const double fy = (double)collider_kfreq(y, N) * kf;
    return sqrt((fz * fz + fx * fx) + fy * fy);
}

// 1 if mode (x, y, z) has no index at N/2 (as collider_mpi.py nyquist_free)
static inline int collider_nyquist_free(long N, long y, long z, long x)
{
    const long h = N / 2;
    return y != h && z != h && x != h;
}

#ifdef __cplusplus
}
#endif

#endif
