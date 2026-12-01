#ifndef KERNEL_GENGARS_H
#define KERNEL_GENGARS_H

// ====================================================================================
// GENGARS KERNEL METHOD (Fondi et al. 2025, arXiv:2508.01855; Wagner & Verde 2012)
// ====================================================================================
// Reduced-bispectrum kernel
//     W(k1,k2,k3) = B(k1,k2,k3) / (2 f_NL [P1 P2 + P2 P3 + P1 P3])
// made separable with the Schwinger trick. With S = 1/P1 + 1/P2 + 1/P3 the denominator is
// P1 P2 P3 S, and
//     1/S = int_0^inf e^{-tS} dt = int e^{u - S e^u} du       (t = e^u)
//         ~= sum_m w_m e^{-t_m S},   t_m = e^{u_m},  w_m = h t_m   (uniform grid in u)
// In u every S gives the same bump shifted to u = -ln S, so the trapezoid rule converges
// exponentially and one rule covers the whole range of S on the grid. The relative error of
// W at a triangle is the relative error of this sum at that triangle's S, so the rule is
// checked once, in 1-D, over [S_min, S_max].
//
// Normalization: W has degree 0 in P, so P~(n) = n^(n_s - 4) with n = |k|/k_F. Then
// S_min = 3 (all |n| >= 1) and S_max = 3 (sqrt(3) N/2)^(4 - n_s). BoxSize does not enter.
//
// Each separable bispectrum term b1(k1) b2(k2) b3(k3), b_j = P^a_j, becomes one kernel pass
// per t node, with Schwinger profiles J <- a1 (output k), G <- a2, H <- a3 and coefficient
// coef * w_m. Terms that only swap G and H are merged (Q is symmetric under G <-> H).
// ====================================================================================

#include "kernel_terms.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GENGARS_MAX_TERMS 8

typedef struct {
    double aJ, aG, aH;   // powers of P on the output k, k', and k - k'
    double coef;         // coefficient of B / (2 f_NL) for this (merged) term
} GengarsTerm;

// Separable template of B/(2 f_NL), merged under G <-> H. Supported: local, equil, orthoCMB.
// Returns the number of terms, or 0 if the shape has no GENGARS template.
int gengars_terms_for(FnlType type, GengarsTerm *terms);

typedef struct {
    int nt;              // number of t nodes
    double *t, *w;       // [nt] nodes and weights
    double h, u_lo, u_hi;
    double q;            // 4 - n_s
    double S_min, S_max;
    double eps;          // requested max relative error
    double max_err;      // achieved max relative error of S * sum_m w_m e^{-t_m S}
} GengarsRule;

// Builds the t rule for an N^3 grid. Starts at h = 1 and shrinks h in 3% steps until the max relative
// error over [S_min, S_max] is <= eps. Returns 0 on success.
int gengars_rule_build(int N, double n_s, double eps, GengarsRule *r);
void gengars_rule_free(GengarsRule *r);

#ifdef __cplusplus
}
#endif

#endif
