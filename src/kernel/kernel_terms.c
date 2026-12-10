// ====================================================================================
// KERNEL TERM TABLES

// ====================================================================================

#include "kernel_terms.h"
#include <string.h>

// Each shape is {name, pG, pH, pJ, cJ, angG, angH, cG, cH, qmode}: see kernel_terms.h.
// G = cG * angG(k^) * |k|^pG,  H = cH * angH(k^) * |k|^pH,  J = cJ * |k|^pJ,
// contributing J(k) * FFT[ q(IFFT(G*phi), IFFT(H*phi)) ].
// E.g. C1 = {1, 1, -2, 1/3}: G = k, H = k, J = 1/(3k^2), q = g*h.
#define ISO ANG_NONE, ANG_NONE, 1.0, 1.0, Q_PRODUCT   // isotropic term: the original form
static const KernelShape kernel_shapes[KSHAPE_COUNT] = {
    [KSHAPE_A1] = {"A1",  0,  0,  0, 1.0,       ISO},
    [KSHAPE_C1] = {"C1",  1,  1, -2, 1.0 / 3.0, ISO},
    [KSHAPE_B1] = {"B1",  1,  0, -1, 1.0,       ISO},
    [KSHAPE_B2] = {"B2",  2,  0, -2, 1.0,       ISO},
    [KSHAPE_D1] = {"D1", -1, -1,  2, 1.0,       ISO},
    [KSHAPE_E2] = {"E2",  2, -1, -1, 1.0 / 2.0, ISO},
    [KSHAPE_F1] = {"F1", -1,  0,  1, 1.0,       ISO},
    [KSHAPE_G1] = {"G1", -1,  1,  0, 1.0,       ISO},

    // spin2_PNG, paired (production): q = g^2 + h^2. The sqrt(2) on Txy makes the pass give
    // Tzz^2 + 2 Txy^2, so all three passes share the coefficients of the K formula.
    [KSHAPE_S2_XX_YY] = {"S2_XX_YY", 0, 0, 0, 1.0, ANG_TXX, ANG_TYY, 1.0, 1.0,           Q_SUMSQ},
    [KSHAPE_S2_ZZ_XY] = {"S2_ZZ_XY", 0, 0, 0, 1.0, ANG_TZZ, ANG_TXY, 1.0, 1.4142135623730951, Q_SUMSQ},
    [KSHAPE_S2_XZ_YZ] = {"S2_XZ_YZ", 0, 0, 0, 1.0, ANG_TXZ, ANG_TYZ, 1.0, 1.0,           Q_SUMSQ},

    // spin2_PNG, single component (reference): G = H = T_ab, q = g*h = T_ab^2
    [KSHAPE_S2_XX] = {"S2_XX", 0, 0, 0, 1.0, ANG_TXX, ANG_TXX, 1.0, 1.0, Q_PRODUCT},
    [KSHAPE_S2_YY] = {"S2_YY", 0, 0, 0, 1.0, ANG_TYY, ANG_TYY, 1.0, 1.0, Q_PRODUCT},
    [KSHAPE_S2_ZZ] = {"S2_ZZ", 0, 0, 0, 1.0, ANG_TZZ, ANG_TZZ, 1.0, 1.0, Q_PRODUCT},
    [KSHAPE_S2_XY] = {"S2_XY", 0, 0, 0, 1.0, ANG_TXY, ANG_TXY, 1.0, 1.0, Q_PRODUCT},
    [KSHAPE_S2_XZ] = {"S2_XZ", 0, 0, 0, 1.0, ANG_TXZ, ANG_TXZ, 1.0, 1.0, Q_PRODUCT},
    [KSHAPE_S2_YZ] = {"S2_YZ", 0, 0, 0, 1.0, ANG_TYZ, ANG_TYZ, 1.0, 1.0, Q_PRODUCT},
};
#undef ISO

const KernelShape *kernel_shape(KernelShapeId id)
{
    return &kernel_shapes[id];
}

int kernel_shape_from_name(const char *name)
{
    for (int i = 0; i < KSHAPE_COUNT; i++) {
        if (strcmp(name, kernel_shapes[i].name) == 0) return i;
    }
    return -1;
}

const char *fnl_type_name(FnlType type)
{
    switch (type) {
        case FNL_LOCAL:    return "local";
        case FNL_EQUIL:    return "equil";
        case FNL_ORTHOCMB: return "orthoCMB";
        case FNL_ORTHOLSS: return "orthoLSS";
        case FNL_SPIN2:    return "spin2_PNG";
        default:           return "none";
    }
}

int kernel_terms_for(FnlType type, int flags, KernelTerm *terms)
{
    int n = 0;
    switch (type) {
        case FNL_LOCAL:
            terms[n++] = (KernelTerm){KSHAPE_A1, 1.0};
            break;

        // kernel_equil = -3*K_A1 - 6*K_C1 + 4*K_B1 + 2*K_B2
        case FNL_EQUIL:
            terms[n++] = (KernelTerm){KSHAPE_A1, -3.0};
            terms[n++] = (KernelTerm){KSHAPE_C1, -6.0};
            terms[n++] = (KernelTerm){KSHAPE_B1,  4.0};
            terms[n++] = (KernelTerm){KSHAPE_B2,  2.0};
            break;

        // kernel_orthoCMB = -9*K_A1 - 24*K_C1 + 10*K_B1 + 8*K_B2
        case FNL_ORTHOCMB:
            terms[n++] = (KernelTerm){KSHAPE_A1,  -9.0};
            terms[n++] = (KernelTerm){KSHAPE_C1, -24.0};
            terms[n++] = (KernelTerm){KSHAPE_B1,  10.0};
            terms[n++] = (KernelTerm){KSHAPE_B2,   8.0};
            break;

        // Derived assuming a scale invariant spectrum (n2=1), as in kernel_MPI.py
        case FNL_ORTHOLSS: {
            double p = 27.0 / (-21.0 + (743.0) / (7.0 * (20.0 * M_PI * M_PI - 193.0)));
            double t = (2.0 + (60.0 * p) / 27.0) / (6.0 * (1.0 + (15.0 * p) / 27.0));
            terms[n++] = (KernelTerm){KSHAPE_A1, -3.0 * (1.0 + (9.0 * p) / 27.0)};
            terms[n++] = (KernelTerm){KSHAPE_C1, -3.0 * (2.0 + (60.0 * p) / 27.0)};
            terms[n++] = (KernelTerm){KSHAPE_B1, 2.0 * 3.0 * (1.0 + (15.0 * p) / 27.0) * (1.0 - t)};
            terms[n++] = (KernelTerm){KSHAPE_B2, 2.0 * 3.0 * (1.0 + (15.0 * p) / 27.0) * t};
            terms[n++] = (KernelTerm){KSHAPE_D1, 3.0 * p / 27.0};
            terms[n++] = (KernelTerm){KSHAPE_E2, -2.0 *3.0 *(20.0 * p) / 27.0};
            terms[n++] = (KernelTerm){KSHAPE_F1, -2.0 * 3.0 * 6.0 * p / 27.0};
            terms[n++] = (KernelTerm){KSHAPE_G1, 2.0 * 3.0 * 15.0 * p / 27.0};
            break;
        }

        // Spin-2 (anisotropic) PNG, arXiv:2609.35713 Supp. Eq. 10 (see kernel_terms.h):
        //   K = (3/2) [Txx^2 + Tyy^2 + Tzz^2] + 3 [Txy^2 + Txz^2 + Tyz^2]
        case FNL_SPIN2:
            if (flags & KERNEL_TERMS_SPIN2_DIRECT) {
                // Reference: one tidal component per pass (6 passes)
                terms[n++] = (KernelTerm){KSHAPE_S2_XX, 1.5};
                terms[n++] = (KernelTerm){KSHAPE_S2_YY, 1.5};
                terms[n++] = (KernelTerm){KSHAPE_S2_ZZ, 1.5};
                terms[n++] = (KernelTerm){KSHAPE_S2_XY, 3.0};
                terms[n++] = (KernelTerm){KSHAPE_S2_XZ, 3.0};
                terms[n++] = (KernelTerm){KSHAPE_S2_YZ, 3.0};
            } else {
                // Production: two components per pass (3 passes)
                //   1.5 (Txx^2 + Tyy^2) + 1.5 (Tzz^2 + 2 Txy^2) + 3 (Txz^2 + Tyz^2)
                terms[n++] = (KernelTerm){KSHAPE_S2_XX_YY, 1.5};
                terms[n++] = (KernelTerm){KSHAPE_S2_ZZ_XY, 1.5};
                terms[n++] = (KernelTerm){KSHAPE_S2_XZ_YZ, 3.0};
            }
            break;

        default:
            break;
    }
    return n;
}
