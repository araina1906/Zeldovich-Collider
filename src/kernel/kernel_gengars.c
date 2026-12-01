// ====================================================================================
// GENGARS KERNEL METHOD: templates and the Schwinger t rule (see kernel_gengars.h)
// ====================================================================================

#include "kernel_gengars.h"
#include <math.h>
#include <stdlib.h>

// B/(2 f_NL) as sums of P1^aJ P2^aG P3^aH (1 = output k, 2 = k', 3 = k - k'), all
// permutations written out, then merged under aG <-> aH.
//
// local    B/(2f) = P1P2 + P2P3 + P1P3                                  (paper Eq. 2.2)
//          (1,1,0)+(1,0,1) -> 2 x (1,1,0);  (0,1,1)
// equil    B/(2f) = 3 [ -(P1P2 + 2 perm) - 2 (P1P2P3)^(2/3)
//                       + (P1^(1/3) P2^(2/3) P3 + 5 perm) ]               (paper Eq. 2.3)
// orthoCMB B/(2f) = 3 [ -3 (P1P2 + 2 perm) - 8 (P1P2P3)^(2/3)
//                       + 3 (P1^(1/3) P2^(2/3) P3 + 5 perm) ]             (paper Eq. 2.4)
// For the 6 permutations of (1/3, 2/3, 1), each choice of aJ appears twice (G <-> H).
int gengars_terms_for(FnlType type, GengarsTerm *terms)
{
    const double t1 = 1.0 / 3.0, t2 = 2.0 / 3.0;
    double cPP, cPPP, cPerm;   // coefficients of the three groups above
    switch (type) {
        case FNL_LOCAL:
            terms[0] = (GengarsTerm){1.0, 1.0, 0.0, 2.0};
            terms[1] = (GengarsTerm){0.0, 1.0, 1.0, 1.0};
            return 2;
        case FNL_EQUIL:    cPP = -3.0; cPPP =  -6.0; cPerm = 3.0; break;
        case FNL_ORTHOCMB: cPP = -9.0; cPPP = -24.0; cPerm = 9.0; break;
        default: return 0;
    }
    int n = 0;
    terms[n++] = (GengarsTerm){1.0, 1.0, 0.0, 2.0 * cPP};
    terms[n++] = (GengarsTerm){0.0, 1.0, 1.0, cPP};
    terms[n++] = (GengarsTerm){t2, t2, t2, cPPP};
    terms[n++] = (GengarsTerm){t1, t2, 1.0, 2.0 * cPerm};
    terms[n++] = (GengarsTerm){t2, t1, 1.0, 2.0 * cPerm};
    terms[n++] = (GengarsTerm){1.0, t1, t2, 2.0 * cPerm};
    return n;
}

void gengars_rule_free(GengarsRule *r)
{
    free(r->t);
    free(r->w);
    r->t = r->w = NULL;
    r->nt = 0;
}

// Fills nodes/weights for step h on [u_lo, u_hi]; returns the max relative error of
// S * sum_m w_m exp(-t_m S) - 1 on a dense log grid of S in [S_min, S_max].
static double rule_fill(GengarsRule *r, double h)
{
    gengars_rule_free(r);
    r->h = h;
    r->nt = (int)ceil((r->u_hi - r->u_lo) / h) + 1;
    r->t = (double*)malloc(sizeof(double) * r->nt);
    r->w = (double*)malloc(sizeof(double) * r->nt);
    if (r->t == NULL || r->w == NULL) return INFINITY;
    for (int m = 0; m < r->nt; m++) {
        double u = r->u_lo + m * h;
        r->t[m] = exp(u);
        r->w[m] = h * r->t[m];
    }

    // The quadrature error oscillates in ln S with period h: sample >= 40 points per period
    double lnS0 = log(r->S_min), lnS1 = log(r->S_max);
    int npts = (int)(40.0 * (lnS1 - lnS0) / h) + 1;
    if (npts < 4000) npts = 4000;
    double max_err = 0.0;
    for (int i = 0; i < npts; i++) {
        double S = exp(lnS0 + (lnS1 - lnS0) * i / (npts - 1));
        double sum = 0.0;
        for (int m = 0; m < r->nt; m++) sum += r->w[m] * exp(-r->t[m] * S);
        double err = fabs(S * sum - 1.0);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

int gengars_rule_build(int N, double n_s, double eps, GengarsRule *r)
{
    r->t = r->w = NULL;
    r->nt = 0;
    if (N < 2 || !(eps > 0.0 && eps < 0.1) || !(n_s < 4.0)) return 1;

    r->eps = eps;
    r->q = 4.0 - n_s;
    r->S_min = 3.0;
    r->S_max = 3.0 * pow(sqrt(3.0) * 0.5 * N, r->q);

    // Truncation of the u integral, each tail given eps/4:
    //   left  (t -> 0):   relative error ~ S_max e^{u_lo}
    //   right (t -> inf): relative error ~ exp(-S_min e^{u_hi})
    r->u_lo = log(0.25 * eps / r->S_max);
    r->u_hi = log(log(4.0 / eps) / r->S_min);

    double h = 1.0;
    for (int it = 0; it < 200; it++, h *= 0.97) {   // fine steps: N_t within ~3% of the minimum
        r->max_err = rule_fill(r, h);
        if (r->max_err <= eps) return 0;
    }
    return 2;
}
