// Hybrid kernel table I/O (see collider_table.h).

#include "collider_table.h"

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HEADER_MIN 88       // bytes of the fields above; header_bytes may be larger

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

void collider_table_free(ColliderTable *T)
{
    if (!T) return;
    free(T->edges);
    free(T->coeff);
    memset(T, 0, sizeof(*T));
}

int collider_table_read(const char *path, ColliderTable *T, char *err, size_t errlen)
{
    memset(T, 0, sizeof(*T));
    FILE *f = fopen(path, "rb");
    if (!f) return fail(err, errlen, "%s: cannot open", path);

    unsigned char h[HEADER_MIN];
    if (fread(h, 1, HEADER_MIN, f) != HEADER_MIN) {
        fclose(f);
        return fail(err, errlen, "%s: shorter than the table header", path);
    }
    if (memcmp(h, "COLLTAB\0", 8) != 0) {
        fclose(f);
        return fail(err, errlen, "%s: not a collider table (bad magic)", path);
    }
    int32_t version, header_bytes, Nb, ends;
    double nu[2], box;
    int64_t N;
    memcpy(&version, h + 8, 4);
    memcpy(&header_bytes, h + 12, 4);
    memcpy(&Nb, h + 16, 4);
    memcpy(&ends, h + 20, 4);
    memcpy(nu, h + 24, 16);
    memcpy(&box, h + 40, 8);
    memcpy(&N, h + 48, 8);
    if (version != COLLIDER_TABLE_VERSION) {
        fclose(f);
        return fail(err, errlen, "%s: version %d, this reader knows %d (or the file is big-endian)",
                    path, (int)version, COLLIDER_TABLE_VERSION);
    }
    if (Nb < 4 || Nb > 4096 || header_bytes < HEADER_MIN ||
        (ends != COLLIDER_ENDS_CLAMP && ends != COLLIDER_ENDS_EXTRAPOLATE)) {
        fclose(f);
        return fail(err, errlen, "%s: bad header (Nb = %d, ends = %d, header_bytes = %d)",
                    path, (int)Nb, (int)ends, (int)header_bytes);
    }

    const size_t n_edges = (size_t)Nb + 1, n_alpha = 4 * (size_t)Nb * Nb * Nb;
    const long long expect = (long long)header_bytes + 8LL * (long long)(n_edges + n_alpha);
    if (fseek(f, 0, SEEK_END) != 0 || ftell(f) != expect) {
        long long got = ftell(f);
        fclose(f);
        return fail(err, errlen, "%s: %lld bytes, expected %lld for Nb = %d", path, got, expect, (int)Nb);
    }

    double *edges = malloc(n_edges * sizeof(double));
    double *alpha = malloc(n_alpha * sizeof(double));
    double *coeff = malloc(n_alpha * sizeof(double));
    if (!edges || !alpha || !coeff) {
        free(edges); free(alpha); free(coeff);
        fclose(f);
        return fail(err, errlen, "%s: out of memory for Nb = %d", path, (int)Nb);
    }
    int ok = fseek(f, header_bytes, SEEK_SET) == 0 &&
             fread(edges, sizeof(double), n_edges, f) == n_edges &&
             fread(alpha, sizeof(double), n_alpha, f) == n_alpha;
    fclose(f);
    if (!ok) {
        free(edges); free(alpha); free(coeff);
        return fail(err, errlen, "%s: read error", path);
    }

    for (int l = 0; l < Nb; l++) {
        if (!(edges[l] > 0 && edges[l + 1] > edges[l]) || !isfinite(edges[l + 1])) {
            free(edges); free(alpha); free(coeff);
            return fail(err, errlen, "%s: edges not positive and increasing at %d", path, l);
        }
    }

    // [p][a][b][l] -> [a][b][p][l]; check the symmetry in (a, b) on the way
    double amax = 0, asym = 0;
    for (int p = 0; p < 4; p++)
        for (int a = 0; a < Nb; a++)
            for (int b = 0; b < Nb; b++)
                for (int l = 0; l < Nb; l++) {
                    double v = alpha[(((size_t)p * Nb + a) * Nb + b) * Nb + l];
                    double w = alpha[(((size_t)p * Nb + b) * Nb + a) * Nb + l];
                    if (!isfinite(v)) {
                        free(edges); free(alpha); free(coeff);
                        return fail(err, errlen, "%s: alpha[%d][%d][%d][%d] is not finite", path, p, a, b, l);
                    }
                    amax = fmax(amax, fabs(v));
                    asym = fmax(asym, fabs(v - w));
                    coeff[(((size_t)a * Nb + b) * 4 + p) * Nb + l] = v;
                }
    free(alpha);
    if (asym > 1e-12 * fmax(amax, 1e-300)) {
        free(edges); free(coeff);
        return fail(err, errlen, "%s: alpha is not symmetric in its two input legs (%.1e)", path,
                    asym / fmax(amax, 1e-300));
    }

    T->Nb = Nb;
    T->ends = ends;
    T->nu_re = nu[0];
    T->nu_im = nu[1];
    T->box = box;
    T->N = (long long)N;
    memcpy(T->kernel, h + 56, 32);
    T->kernel[32] = '\0';
    T->edges = edges;
    T->coeff = coeff;
    return 0;
}

int collider_table_same_bins(const ColliderTable *A, const ColliderTable *B)
{
    if (A->Nb != B->Nb || A->ends != B->ends) return 0;
    for (int l = 0; l <= A->Nb; l++) {
        if (fabs(A->edges[l] - B->edges[l]) > 1e-12 * fabs(A->edges[l])) return 0;
    }
    return 1;
}

void collider_nu_tag(char *buf, size_t len, double nu_re, double nu_im)
{
    if (nu_im == 0.0) snprintf(buf, len, "%g", nu_re);
    else snprintf(buf, len, "%gj", nu_im);
}
