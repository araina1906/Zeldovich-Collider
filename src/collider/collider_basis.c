// Basis of the hybrid table: Lagrange stencil (input legs) and output bin (output leg).
// See collider_basis.h; the Python it follows is collider/python-dep/ICutils.py and the Python reference pass (collider_mpi.py, not in this repository).

#include "collider_basis.h"
#include "collider_table.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(char *err, size_t errlen, const char *fmt, ...)
{
    if (err && errlen) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return 1;
}

// Number of a[0..n-1] that are <= v (a increasing): numpy searchsorted(a, v, side="right")
static int count_le(const double *a, int n, double v)
{
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (a[mid] <= v)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

static int in_band(const ColliderBasis *B, double k)
{
    return k >= B->edges[0] && k < B->edges[B->Nb];     // false for NaN
}

int collider_basis_init(ColliderBasis *B, const double *edges, int Nb, int ends,
                        char *err, size_t errlen)
{
    memset(B, 0, sizeof(*B));
    if (Nb < 4)
        return fail(err, errlen, "the cubic basis needs at least 4 bins, got Nb = %d", Nb);
    if (ends != COLLIDER_ENDS_CLAMP && ends != COLLIDER_ENDS_EXTRAPOLATE)
        return fail(err, errlen, "ends must be %d (clamp) or %d (extrapolate), got %d",
                    COLLIDER_ENDS_CLAMP, COLLIDER_ENDS_EXTRAPOLATE, ends);
    for (int i = 0; i <= Nb; i++) {
        if (!(isfinite(edges[i]) && edges[i] > 0.0))
            return fail(err, errlen, "edge %d is %g, not a positive number", i, edges[i]);
        if (i > 0 && !(edges[i] > edges[i - 1]))
            return fail(err, errlen, "edges not increasing at %d (%g after %g)", i, edges[i],
                        edges[i - 1]);
    }

    double *e = malloc((size_t)(Nb + 1) * sizeof *e);
    double *xn = malloc((size_t)Nb * sizeof *xn);
    double *width = malloc((size_t)Nb * sizeof *width);
    if (!e || !xn || !width) {
        free(e);
        free(xn);
        free(width);
        return fail(err, errlen, "out of memory for the basis (Nb = %d)", Nb);
    }
    memcpy(e, edges, (size_t)(Nb + 1) * sizeof *e);
    for (int i = 0; i < Nb; i++) {
        xn[i] = log(sqrt(e[i] * e[i + 1]));             // ICutils: log(sqrt(e[:-1] * e[1:]))
        width[i] = log(e[i + 1]) - log(e[i]);           // collider_mpi: diff(log(edges))
    }

    B->Nb = Nb;
    B->ends = ends;
    B->edges = e;
    B->xn = xn;
    B->width = width;
    return 0;
}

void collider_basis_free(ColliderBasis *B)
{
    free(B->edges);
    free(B->xn);
    free(B->width);
    memset(B, 0, sizeof(*B));
}

int collider_basis_stencil(const ColliderBasis *B, double k, int *base, double w[4])
{
    const int n = B->Nb;
    if (!in_band(B, k)) {
        *base = 0;
        w[0] = w[1] = w[2] = w[3] = 0.0;
        return 0;
    }
    const double x = log(k);
    const double *xn = B->xn;

    if (B->ends == COLLIDER_ENDS_CLAMP) {               // all weight on the end node
        if (x <= xn[0]) {
            *base = 0;
            w[0] = 1.0;
            w[1] = w[2] = w[3] = 0.0;
            return 1;
        }
        if (x >= xn[n - 1]) {
            *base = n - 4;
            w[0] = w[1] = w[2] = 0.0;
            w[3] = 1.0;
            return 1;
        }
    }

    int b = count_le(xn, n, x) - 2;                     // nodes j-1 .. j+2 for xn[j] <= x < xn[j+1]
    if (b < 0)
        b = 0;
    if (b > n - 4)
        b = n - 4;
    const double *xs = xn + b;
    for (int m = 0; m < 4; m++) {                       // same products, same order as ICutils
        double wm = 1.0;
        for (int q = 0; q < 4; q++)
            if (q != m)
                wm *= (x - xs[q]) / (xs[m] - xs[q]);
        w[m] = wm;
    }
    *base = b;
    return 1;
}

int collider_basis_output(const ColliderBasis *B, double k, int *l, double *u)
{
    if (!in_band(B, k)) {
        *l = 0;
        *u = 0.0;
        return 0;
    }
    const int b = count_le(B->edges, B->Nb + 1, k) - 1;   // numpy digitize(k, edges) - 1
    *l = b;
    *u = (log(k) - B->xn[b]) / B->width[b];
    return 1;
}
