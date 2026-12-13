#ifndef KERNEL_TERMS_H
#define KERNEL_TERMS_H

// ====================================================================================
// KERNEL TERM TABLES (f_NL kernels for Kernel_MPI)
// ====================================================================================
// Every kernel term has the form
//     G(k) = cG * A_G(k^) * |k|^pG,   H(k) = cH * A_H(k^) * |k|^pH,   J(k) = cJ * |k|^pJ
// and contributes
//     coef * J(k) * Q(k),   Q = FFT[ q(g, h) ],   g = IFFT(G*phi),  h = IFFT(H*phi)
// with q(g, h) = g*h (Q_PRODUCT) or g^2 + h^2 (Q_SUMSQ). Each f_NL type is a list of
// (shape, coef) terms summed into one output.
//
// A_G, A_H are direction factors (KernelAngular). For the isotropic shapes (local, equil,
// orthoCMB, orthoLSS) they are ANG_NONE (= 1), cG = cH = 1 and q = g*h, which is exactly the
// original term G = |k|^pG, H = |k|^pH.
//
// The spin-2 shape (spin2_PNG) uses the trace-free tidal filters
//     T_ab(k^) = k^_a k^_b - delta_ab / 3          (delta_ab = Kronecker delta)
// of Yap, Coulton & Irsic (arXiv:2609.35713), Supplementary Eq. 10:
//     Phi_NG = phi + (2/3) f sum_ab [Phi_ab^2 - <Phi_ab^2>],   Phi_ab = (3/2) T_ab phi
// so the kernel that PNG_Combine adds as f * K is
//     K = (3/2) sum_ab (T_ab phi)^2 - mean
//       = (3/2) [Txx^2 + Tyy^2 + Tzz^2] + 3 [Txy^2 + Txz^2 + Tyz^2] - mean
// (the mean is removed by zeroing Q's k = 0 mode in stage_return).
// ====================================================================================

#include <math.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    // Isotropic terms (equil, orthoCMB, orthoLSS from kernel_MPI.py; local = A1)
    KSHAPE_A1 = 0,  // G=1,     H=1,     J=1
    KSHAPE_C1,      // G=k,     H=k,     J=1/(3k^2)
    KSHAPE_B1,      // G=k,     H=1,     J=1/k
    KSHAPE_B2,      // G=k^2,   H=1,     J=1/k^2
    KSHAPE_D1,      // G=1/k,   H=1/k,   J=k^2
    KSHAPE_E2,      // G=k^2,   H=1/k,   J=1/(2k)
    KSHAPE_F1,      // G=1/k,   H=1,     J=k
    KSHAPE_G1,      // G=1/k,   H=k,     J=1
    // spin2_PNG, production path: two tidal components per pass, q = g^2 + h^2
    KSHAPE_S2_XX_YY,  // G=Txx,  H=Tyy,           q = Txx^2 + Tyy^2
    KSHAPE_S2_ZZ_XY,  // G=Tzz,  H=sqrt(2) Txy,   q = Tzz^2 + 2 Txy^2
    KSHAPE_S2_XZ_YZ,  // G=Txz,  H=Tyz,           q = Txz^2 + Tyz^2
    // spin2_PNG, reference path (KERNEL_SPIN2_DIRECT=1): one component per pass, q = g*h, G=H
    KSHAPE_S2_XX,     // q = Txx^2
    KSHAPE_S2_YY,     // q = Tyy^2
    KSHAPE_S2_ZZ,     // q = Tzz^2
    KSHAPE_S2_XY,     // q = Txy^2
    KSHAPE_S2_XZ,     // q = Txz^2
    KSHAPE_S2_YZ,     // q = Tyz^2
    KSHAPE_COUNT
} KernelShapeId;

// Direction factor of a filter: 1, or one component of T_ab(k^) = k^_a k^_b - delta_ab/3
typedef enum {
    ANG_NONE = 0,
    ANG_TXX, ANG_TYY, ANG_TZZ,   // k^_a^2 - 1/3
    ANG_TXY, ANG_TXZ, ANG_TYZ    // k^_a k^_b
} KernelAngular;

// How the real-space fields g = Re z and h = Im z of z = IFFT[(G + iH) phi] are combined
typedef enum {
    // Multiplying two fields point by point puts into each mode k a sum over all pairs with k1 + k2 = k, 
    // which is a triangle. So a quadratic term Σ W(k1, k2, k)·φ(k1)φ(k2) produces a bispectrum of 2·W·P(k1)P(k2) 
    // plus permutations. Choosing W chooses the shape.

    Q_PRODUCT = 0,   // q = g * h          (= Im(z^2) / 2)
    Q_SUMSQ          // q = g^2 + h^2      (= |z|^2): two squares in one pass
} KernelQMode;

typedef struct {
    const char *name;
    int pG, pH, pJ;          // powers of |k| for G, H, J
    double cJ;               // constant prefactor of J
    KernelAngular angG, angH;  // direction factors of G and H
    double cG, cH;           // constant prefactors of G and H
    KernelQMode qmode;       // g*h or g^2 + h^2
} KernelShape;

typedef struct {
    KernelShapeId shape;
    double coef;      // coefficient of this term in the f_NL sum
} KernelTerm;

// The f_NL types. The order is the order of fnl[] in KernelParams and of the
// ZD_f_NL_<name> keys; fnl_type_name() gives the name used in keys and file names.
typedef enum {
    FNL_NONE = -1,
    FNL_LOCAL = 0,
    FNL_EQUIL,
    FNL_ORTHOCMB,
    FNL_ORTHOLSS,
    FNL_SPIN2,
    FNL_COUNT
} FnlType;

#define KERNEL_MAX_TERMS 8

// Flags for kernel_terms_for()
#define KERNEL_TERMS_SPIN2_DIRECT 1   // spin2_PNG: 6 single-component passes instead of 3 paired ones

const KernelShape *kernel_shape(KernelShapeId id);

// Returns the shape id for a name like "A1" or "S2_XX_YY", or -1 if unknown
int kernel_shape_from_name(const char *name);

// "local", "equil", "orthoCMB", "orthoLSS", "spin2_PNG" (key ZD_f_NL_<name>, files kernel_<name>_y.*)
const char *fnl_type_name(FnlType type);

// Fills terms[] (size >= KERNEL_MAX_TERMS) in the same order kernel_MPI.py adds them
// (isotropic shapes) and returns the number of terms. flags: KERNEL_TERMS_SPIN2_DIRECT or 0.
int kernel_terms_for(FnlType type, int flags, KernelTerm *terms);

// 1 if the shape has a direction factor or a constant on G or H (the isotropic terms do not,
// and stage_forward then uses exactly the original arithmetic)
static inline int kernel_shape_has_filter_factor(const KernelShape *s)
{
    return s->angG != ANG_NONE || s->angH != ANG_NONE || s->cG != 1.0 || s->cH != 1.0;
}

// |k|^p with the kernel_MPI.py DC convention: kpow(0, 0) = 1, kpow(0, p != 0) = 0
static inline double kpow(double k, int p)
{
    if (p == 0) return 1.0;
    if (k == 0.0) return 0.0;
    switch (p) {
        case 1:  return k;
        case 2:  return k * k;
        case -1: return 1.0 / k;
        case -2: return 1.0 / (k * k);
        default: return pow(k, (double)p);
    }
}

// Direction factor A(k^) at the integer frequencies (nx, ny, nz) of an N^3 grid (nyq = N/2).
// Only the direction of k enters, so the factor is independent of BoxSize and of
// KernelPowerSpecK. Conventions:
//   - k = 0: 0 (k^ is undefined; phi's DC mode is zero anyway);
//   - any |n_a| = N/2 (a Nyquist plane): 0. There kfreq gives -N/2 for both a mode and its
//     Hermitian mirror, so the off-diagonal T_ab would flip sign under k -> -k and the
//     filtered field would not be real. phi is zero on Nyquist planes in real dumps, so this
//     only matters for synthetic inputs; zeroing all components keeps every filter even.
static inline double kernel_angular(KernelAngular a, int nx, int ny, int nz, int nyq)
{
    if (a == ANG_NONE) return 1.0;
    if (abs(nx) == nyq || abs(ny) == nyq || abs(nz) == nyq) return 0.0;
    const double x = nx, y = ny, z = nz;
    const double nn = x * x + y * y + z * z;
    if (nn == 0.0) return 0.0;
    // Different direction factors that filter carries
    switch (a) {
        case ANG_TXX: return x *7 x / nn - 1.0 / 3.0;
        case ANG_TYY: return y * y / nn - 1.0 / 3.0;
        case ANG_TZZ: return z * z / nn - 1.0 / 3.0;
        case ANG_TXY: return x * y / nn;
        case ANG_TXZ: return x * z / nn;
        case ANG_TYZ: return y * z / nn;
        default:      return 1.0;
    }
}

#ifdef __cplusplus
}
#endif

#endif
