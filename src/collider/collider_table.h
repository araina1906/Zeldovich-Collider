#ifndef COLLIDER_TABLE_H
#define COLLIDER_TABLE_H

// ====================================================================================
// HYBRID KERNEL TABLE (one collider model), as written by make-collider-table.py
// ====================================================================================
// The kernel is approximated as
//     K(k1, k2, k3) ~ sum_{a,b} psi_a(k1) psi_b(k2) g_ab(k3),
//     g_ab(k) = sum_{p=0..3} alpha[p][a][b][l] u^p,   l = bin of k,
//     u = (ln k - ln c_l) / (ln e_{l+1} - ln e_l) in [-1/2, 1/2],  c_l = sqrt(e_l e_{l+1}),
// with psi_a the cubic Lagrange basis in ln k on the bin centres c (end treatment `ends`),
// and zero outside [e_0, e_Nb). k in units of 1/BoxSize, as |k| = (2 pi / BoxSize)|n|.
//
// File (<table>.bin, the twin of <table>.npz; the writer is collider/python-dep/zpng_io.py), little-endian:
//     offset  0  char[8]   "COLLTAB\0"
//             8  int32     version (1)
//            12  int32     header_bytes (128): where the arrays start
//            16  int32     Nb
//            20  int32     ends: 0 clamp, 1 extrapolate
//            24  float64   Re nu, Im nu
//            40  float64   box the band was set for (NaN: not recorded)
//            48  int64     N the band was set for (0: not recorded)
//            56  char[32]  kernel label, NUL-padded
//     header_bytes  float64  edges[Nb + 1]
//                   float64  alpha[4][Nb][Nb][Nb]  (l fastest)
//
// In memory the coefficients are reordered so that one pair's table is contiguous:
//     coeff[((a * Nb + b) * 4 + p) * Nb + l] = alpha[p][a][b][l]
// ====================================================================================

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define COLLIDER_TABLE_VERSION 1
#define COLLIDER_ENDS_CLAMP 0
#define COLLIDER_ENDS_EXTRAPOLATE 1

typedef struct {
    int Nb;
    int ends;              // COLLIDER_ENDS_CLAMP or COLLIDER_ENDS_EXTRAPOLATE
    double nu_re, nu_im;
    double box;            // NaN if not recorded
    long long N;           // 0 if not recorded
    char kernel[33];       // label, NUL-terminated
    double *edges;         // [Nb + 1], increasing
    double *coeff;         // [Nb][Nb][4][Nb], see above
} ColliderTable;

// Reads and checks one table: magic, version, size, Nb >= 4, edges increasing, alpha symmetric
// in (a, b) to 1e-12 of its largest entry. Returns 0 on success; otherwise non-zero, T is left
// empty and err (if not NULL) holds a one-line message.
int collider_table_read(const char *path, ColliderTable *T, char *err, size_t errlen);

void collider_table_free(ColliderTable *T);

// The four-by-Nb block of pair (a, b): t[p * Nb + l]
static inline const double *collider_table_pair(const ColliderTable *T, int a, int b)
{
    return T->coeff + ((size_t)a * T->Nb + b) * 4 * T->Nb;
}

// g_ab at output bin l, position u (Horner, as g_out in the Python reference pass (collider_mpi.py, not in this repository))
static inline double collider_table_g(const ColliderTable *T, const double *t, int l, double u)
{
    const int Nb = T->Nb;
    return t[l] + u * (t[Nb + l] + u * (t[2 * Nb + l] + u * t[3 * Nb + l]));
}

// Short label of a QSF index for file names, as collider/python-dep/zpng_io.py nu_tag: "1.2" for a real nu,
// "2.2j" for an imaginary one (nu = i mu). Writes at most len bytes, NUL included.
void collider_nu_tag(char *buf, size_t len, double nu_re, double nu_im);

// Two tables can share one pass (shells, products, exchanges) when their bins agree:
// same Nb, same ends, edges equal to rtol 1e-12. Returns 1 if they do.
int collider_table_same_bins(const ColliderTable *A, const ColliderTable *B);

#ifdef __cplusplus
}
#endif

#endif // COLLIDER_TABLE_H
