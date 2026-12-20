// ====================================================================================
// THE COLLIDER QUADRATIC TERM: stages A, B, C (see collider_pass.h)
// ====================================================================================
// Follows Kernel_MPI's kernel_pass.c stage for stage (padding, mirror plane, plans, packing,
// receive offsets, y_base unpacking, return exchange, scatter, crop), with our filters
// (Lagrange shells), our store (one per shell slot, kept for all pairs) and our multiplier (the
// table's cubic in u). Arithmetic in the order of the Python reference pass (collider_mpi.py, not in this repository), so the two agree to
// rounding.

#include "collider_pass.h"
#include "collider_params.h"   // COLLIDER_MAX_MODELS

#include "communication/mpi_exchange.h"
#include "fft/fft_setup.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PAGE 4096
#define ROUND_UP_PAGE(x) ((((size_t)(x)) + PAGE - 1) & ~((size_t)(PAGE - 1)))

fftw_complex_t *collider_alloc_complex(int64_t count, const char *what)
{
    if (count <= 0) count = 1;
    size_t bytes = ROUND_UP_PAGE((size_t)count * sizeof(fftw_complex_t));
    fftw_complex_t *p = NULL;
    if (posix_memalign((void **)&p, ALIGN_BYTES, bytes) != 0) {
        fprintf(stderr, "[Collider_MPI] ERROR: out of memory for %s (%.3f GB)\n", what, bytes / 1.0e9);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return p;
}

static void *alloc_or_abort(size_t bytes, const char *what)
{
    void *p = calloc(1, bytes > 0 ? bytes : 1);
    if (p == NULL) {
        fprintf(stderr, "[Collider_MPI] ERROR: out of memory for %s (%.3f GB)\n", what, bytes / 1.0e9);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return p;
}

// Alltoallv with int64 counts (zd_alltoallv_int64), Kernel_MPI's error handling and its
// KERNEL_FORCE_STAGED_A2A switch
static void alltoallv(const fftw_complex_t *sendbuf, const int64_t *sc, const int64_t *sd,
                      fftw_complex_t *recvbuf, const int64_t *rc, const int64_t *rd, int num_ranks,
                      MPI_Comm comm)
{
    static int force_p2p = -1;
    if (force_p2p < 0) {
        const char *v = getenv("KERNEL_FORCE_STAGED_A2A");
        force_p2p = (v != NULL && atoi(v) != 0);
    }
    int err = zd_alltoallv_int64(sendbuf, sc, sd, recvbuf, rc, rd, MPI_COMPLEX_TYPE, num_ranks, comm, force_p2p);
    if (err != MPI_SUCCESS) {
        char msg[MPI_MAX_ERROR_STRING];
        int len = 0;
        MPI_Error_string(err, msg, &len);
        fprintf(stderr, "[Collider_MPI] ERROR: Alltoallv failed: %s\n", msg);
        MPI_Abort(MPI_COMM_WORLD, err);
    }
}

// Progress on rank 0, as the Python's: every 10% (verbose 1) or every step (verbose 2)
static void progress(const ColliderPass *P, const char *stage, int64_t done, int64_t total, double t0)
{
    if (P->K->rank != 0 || P->verbose < 1 || total <= 0) return;
    int64_t step = (P->verbose >= 2) ? 1 : (total / 10 > 0 ? total / 10 : 1);
    if (done % step != 0 && done != total) return;
    double elapsed = MPI_Wtime() - t0;
    double left = done > 0 ? elapsed / (double)done * (double)(total - done) : NAN;
    printf("[Collider_MPI]   %s: %lld/%lld (%3.0f%%), %.1f s elapsed, ~%.0f s left\n", stage, (long long)done,
           (long long)total, 100.0 * (double)done / (double)total, elapsed, left);
    fflush(stdout);
}

// ====================================================================================
// Setup
// ====================================================================================

void collider_pass_memory(int N_, int M_, int num_ranks, int64_t pencils, int pairs_, int Nb, int num_models,
                          int out_double, double bytes[6])
{
    const double c = (double)sizeof(fftw_complex_t);
    const double N = N_, M = M_, np = (double)pencils, pairs = pairs_;
    const int nA = (Nb + 1) / 2;
    bytes[0] = nA * N * np * c;
    bytes[1] = 2.0 * M * np * c;
    bytes[2] = (N / 2 + 1) * np * c;
    bytes[3] = pairs * N * N * (sizeof(int16_t) + sizeof(real_t));
    bytes[4] = num_models * pairs * N * N * (out_double ? 16.0 : 8.0);
    const double scratch_A = 4.0 * M * M * c + N * N * (sizeof(int16_t) + 4 * sizeof(double));
    const double scratch_C = (double)num_ranks * np * c + 2.0 * M * M * c;
    bytes[5] = scratch_A > scratch_C ? scratch_A : scratch_C;
}

void collider_pass_init(ColliderPass *P, const KernelLayout *K, MPI_Comm comm, const ColliderBasis *B,
                        const ColliderTable *tables, int num_models, double box_size, int out_double,
                        int verbose)
{
    memset(P, 0, sizeof(*P));
    P->K = K;
    P->comm = comm;
    P->B = B;
    P->tables = tables;
    P->num_models = num_models;
    P->Nb = B->Nb;
    P->nA = (B->Nb + 1) / 2;
    P->kf = 2.0 * M_PI / box_size;
    P->out_double = out_double;
    P->verbose = verbose;

    const int N = K->N, M = K->M;
    const int64_t plane = (int64_t)M * M, nn = (int64_t)N * N;

    if (K->recv_total != (int64_t)N * K->my_pencils) {
        fprintf(stderr, "[Collider_MPI] ERROR: recv_total %lld != N * my_pencils %lld\n",
                (long long)K->recv_total, (long long)N * K->my_pencils);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // ---- FFT plans, exactly as kernel_pass_init ----
    fftw_complex_t *plan_buf = collider_alloc_complex(plane, "fft plan buffer");
    memset(plan_buf, 0, sizeof(fftw_complex_t) * (size_t)plane);
    setup_fftw_plans_full(M, 1, plan_buf, &P->plan2d_bwd, &P->plan1d_bwd, NULL);
    FFTW_PLAN_WITH_NTHREADS(omp_get_max_threads());
    P->plan2d_fwd = FFTW_PLAN_DFT_2D(M, M, plan_buf, plan_buf, FFTW_FORWARD, FFTW_PLANNER_FLAGS);
    FFTW_PLAN_WITH_NTHREADS(1);
    fftw_complex_t *line = collider_alloc_complex(M, "fft 1d plan buffer");
    P->plan1d_fwd = FFTW_PLAN_DFT_1D(M, line, line, FFTW_FORWARD, FFTW_PLANNER_FLAGS);
    free(line);
    free(plan_buf);
    if (P->plan2d_bwd == NULL || P->plan1d_bwd == NULL || P->plan2d_fwd == NULL || P->plan1d_fwd == NULL) {
        fprintf(stderr, "[Collider_MPI] ERROR: failed to create the FFT plans\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // ---- the shell store, one slot per pair of shells ----
    P->store = (fftw_complex_t **)alloc_or_abort(sizeof(*P->store) * (size_t)P->nA, "store pointers");
    for (int a = 0; a < P->nA; a++) P->store[a] = collider_alloc_complex(K->recv_total, "shell store");

    // ---- output legs of my planes: bin l (-1 = not kept) and u, as ColliderPass.output_leg ----
    const int npairs = K->my_num_pairs;
    P->leg_l = (int16_t **)alloc_or_abort(sizeof(*P->leg_l) * (size_t)(npairs > 0 ? npairs : 1), "legs");
    P->leg_u = (real_t **)alloc_or_abort(sizeof(*P->leg_u) * (size_t)(npairs > 0 ? npairs : 1), "legs");
    for (int b = 0; b < npairs; b++) {
        const int y_p = kernel_batch_y_p(K, K->rank, b);
        int16_t *L = (int16_t *)alloc_or_abort(sizeof(int16_t) * (size_t)nn, "output bins");
        real_t *U = (real_t *)alloc_or_abort(sizeof(real_t) * (size_t)nn, "output u");
        #pragma omp parallel for schedule(static)
        for (int iz = 0; iz < N; iz++) {
            for (int ix = 0; ix < N; ix++) {
                const double k = collider_kmag(N, P->kf, y_p, iz, ix);
                int l;
                double u;
                const int in = collider_basis_output(B, k, &l, &u);
                const int keep = in && collider_nyquist_free(N, y_p, iz, ix);
                L[(int64_t)iz * N + ix] = (int16_t)(keep ? l : -1);
                U[(int64_t)iz * N + ix] = (real_t)(keep ? u : 0.0);
            }
        }
        P->leg_l[b] = L;
        P->leg_u[b] = U;
    }

    // ---- output planes, zeroed ----
    const size_t out_bytes = (size_t)nn * 2 * (out_double ? sizeof(double) : sizeof(float));
    P->out = (void **)alloc_or_abort(sizeof(*P->out) * (size_t)(num_models * (npairs > 0 ? npairs : 1)), "outputs");
    for (int i = 0; i < num_models * npairs; i++) P->out[i] = alloc_or_abort(out_bytes, "output plane");
}

void collider_pass_free(ColliderPass *P)
{
    const KernelLayout *K = P->K;
    FFTW_DESTROY_PLAN(P->plan2d_bwd);
    FFTW_DESTROY_PLAN(P->plan2d_fwd);
    FFTW_DESTROY_PLAN(P->plan1d_bwd);
    FFTW_DESTROY_PLAN(P->plan1d_fwd);
    if (P->store)
        for (int a = 0; a < P->nA; a++) free(P->store[a]);
    free(P->store);
    free(P->lines_i);
    free(P->lines_j);
    free(P->q_half);
    for (int b = 0; b < K->my_num_pairs; b++) {
        free(P->leg_l[b]);
        free(P->leg_u[b]);
    }
    free(P->leg_l);
    free(P->leg_u);
    for (int i = 0; i < P->num_models * K->my_num_pairs; i++) free(P->out[i]);
    free(P->out);
    memset(P, 0, sizeof(*P));
}

// ====================================================================================
// Stage A: shells into the slot stores
// ====================================================================================

void collider_stage_A(ColliderPass *P, fftw_complex_t *const *phi)
{
    const KernelLayout *K = P->K;
    const ColliderBasis *B = P->B;
    const int N = K->N, M = K->M, R = K->num_ranks, rank = K->rank, Nb = P->Nb;
    const int64_t plane = (int64_t)M * M, nn = (int64_t)N * N;

    int64_t *sendcounts = (int64_t *)alloc_or_abort(sizeof(int64_t) * R, "counts");
    int64_t *sdispls = (int64_t *)alloc_or_abort(sizeof(int64_t) * R, "counts");
    int64_t *recvcounts = (int64_t *)alloc_or_abort(sizeof(int64_t) * R, "counts");
    int64_t *rdispls = (int64_t *)alloc_or_abort(sizeof(int64_t) * R, "counts");
    int64_t *cursor = (int64_t *)alloc_or_abort(sizeof(int64_t) * R, "counts");
    fftw_complex_t *slices = collider_alloc_complex(2 * plane, "stage A slices");
    fftw_complex_t *send = collider_alloc_complex(2 * plane, "stage A send buffer");
    int16_t *base = (int16_t *)alloc_or_abort(sizeof(int16_t) * (size_t)nn, "stencil");
    double *w = (double *)alloc_or_abort(sizeof(double) * 4 * (size_t)nn, "stencil weights");

    const double t_start = MPI_Wtime();
    const int64_t total = (int64_t)K->num_batches * P->nA;
    int64_t done = 0;

    for (int b = 0; b < K->num_batches; b++) {
        const int count = K->src_batch_slice_counts[rank][b];
        const int y_p = kernel_batch_y_p(K, rank, b);

        // the stencil of plane y_p; the mirror plane N - y_p has the same |k| at the same [z][x]
        double t0 = MPI_Wtime();
        if (count > 0) {
            #pragma omp parallel for schedule(static)
            for (int iz = 0; iz < N; iz++) {
                for (int ix = 0; ix < N; ix++) {
                    const int64_t i = (int64_t)iz * N + ix;
                    int bs;
                    double wm[4];
                    collider_basis_stencil(B, collider_kmag(N, P->kf, y_p, iz, ix), &bs, wm);
                    base[i] = (int16_t)bs;
                    for (int m = 0; m < 4; m++) w[m * nn + i] = wm[m];
                }
            }
        }
        P->t_A_weights += MPI_Wtime() - t0;

        for (int src = 0; src < R; src++) {
            recvcounts[src] = (int64_t)K->src_batch_slice_counts[src][b] * K->my_pencils;
            rdispls[src] = K->recv_displs_src[src] + cursor[src];
        }

        for (int a = 0; a < P->nA; a++) {
            const int i_re = 2 * a, i_im = 2 * a + 1;     // shells in the real and imaginary parts
            t0 = MPI_Wtime();
            if (count > 0) {
                memset(slices, 0, sizeof(fftw_complex_t) * (size_t)(count * plane));
                const fftw_complex_t *src = phi[b];
                for (int s = 0; s < count; s++) {
                    fftw_complex_t *dst = slices + s * plane;
                    #pragma omp parallel for schedule(static)
                    for (int iz = 0; iz < N; iz++) {
                        const int pz = pad_idx(iz, N, M);
                        const int iz_m = (N - iz) % N;
                        for (int ix = 0; ix < N; ix++) {
                            const int64_t i = (int64_t)iz * N + ix;
                            const int m_re = i_re - base[i], m_im = i_im - base[i];
                            const double gr = (m_re >= 0 && m_re < 4) ? w[m_re * nn + i] : 0.0;
                            const double gi = (i_im < Nb && m_im >= 0 && m_im < 4) ? w[m_im * nn + i] : 0.0;
                            double vr, vi;
                            if (s == 0) {
                                vr = src[i][0];
                                vi = src[i][1];
                            } else {                         // phi(x, N - y_p, z) = conj(phi(-x, y_p, -z))
                                const int64_t im = (int64_t)iz_m * N + (N - ix) % N;
                                vr = src[im][0];
                                vi = -src[im][1];
                            }
                            fftw_complex_t *d = &dst[(int64_t)pz * M + pad_idx(ix, N, M)];
                            (*d)[0] = (real_t)(vr * gr - vi * gi);      // phi (psi_2a + i psi_2a+1)
                            (*d)[1] = (real_t)(vr * gi + vi * gr);
                        }
                    }
                }
            }
            double t1 = MPI_Wtime();
            if (count > 0)
                for (int s = 0; s < count; s++) FFTW_EXECUTE_DFT(P->plan2d_bwd, slices + s * plane, slices + s * plane);
            double t2 = MPI_Wtime();
            if (count > 0) {
                pack_slices_to_send_buffer(rank, R, M, 1, slices, count, NULL, send, sendcounts, sdispls,
                                           K->size_x, K->size_z, M);
            } else {
                for (int d = 0; d < R; d++) sendcounts[d] = sdispls[d] = 0;
            }
            double t3 = MPI_Wtime();
            alltoallv(send, sendcounts, sdispls, P->store[a], recvcounts, rdispls, R, P->comm);
            double t4 = MPI_Wtime();
            P->t_A_fill += t1 - t0;
            P->t_A_fft2 += t2 - t1;
            P->t_A_pack += t3 - t2;
            P->t_A_exchange += t4 - t3;
            progress(P, "stage A, exchanges", ++done, total, t_start);
        }
        for (int src = 0; src < R; src++) cursor[src] += recvcounts[src];
    }

    for (int src = 0; src < R; src++) {
        int64_t expected = 0;
        for (int b = 0; b < K->num_batches; b++)
            expected += (int64_t)K->src_batch_slice_counts[src][b] * K->my_pencils;
        if (cursor[src] != expected) {
            fprintf(stderr, "[Collider_MPI] ERROR: rank %d src %d cursor %lld != expected %lld\n", rank, src,
                    (long long)cursor[src], (long long)expected);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    free(base);
    free(w);
    free(slices);
    free(send);
    free(sendcounts);
    free(sdispls);
    free(recvcounts);
    free(rdispls);
    free(cursor);
}

// ====================================================================================
// Stage B: real-space y lines of a slot, product, forward y FFT
// ====================================================================================

// lines[p][y] = 1D backward FFT along y of slot a's pencil p (padded rows zero)
static void slot_lines(ColliderPass *P, int a, fftw_complex_t *lines)
{
    const KernelLayout *K = P->K;
    const int M = K->M;
    const int64_t np = K->my_pencils;
    const fftw_complex_t *S = P->store[a];
    const double t0 = MPI_Wtime();
    #pragma omp parallel for schedule(static)
    for (int64_t p = 0; p < np; p++) {
        fftw_complex_t *line = lines + p * M;
        for (int y = 0; y < M; y++) {
            const int64_t base = K->y_base[y];
            if (base < 0) {
                line[y][0] = 0;
                line[y][1] = 0;
            } else {
                line[y][0] = S[base + p][0];
                line[y][1] = S[base + p][1];
            }
        }
        FFTW_EXECUTE_DFT(P->plan1d_bwd, line, line);
    }
    P->t_B_lines += MPI_Wtime() - t0;
}

// q_half[y][p], y < N/2: forward y FFT of Phi_i Phi_j on pencil p (row N/2 stays zero)
static void pair_product(ColliderPass *P, const fftw_complex_t *Li, int ci, const fftw_complex_t *Lj, int cj,
                         fftw_complex_t *scratch)
{
    const KernelLayout *K = P->K;
    const int N = K->N, M = K->M, h = N / 2;
    const int64_t np = K->my_pencils;
    const double t0 = MPI_Wtime();
    #pragma omp parallel
    {
        fftw_complex_t *q = scratch + (int64_t)omp_get_thread_num() * M;
        #pragma omp for schedule(static)
        for (int64_t p = 0; p < np; p++) {
            const fftw_complex_t *li = Li + p * M, *lj = Lj + p * M;
            for (int y = 0; y < M; y++) {
                const real_t a = li[y][ci], b = lj[y][cj];
                q[y][0] = a * b;
                q[y][1] = 0;
            }
            FFTW_EXECUTE_DFT(P->plan1d_fwd, q, q);
            for (int j = 0; j < h; j++) {                  // y frequencies 0 .. N/2 - 1 (pad_idx(j) = j)
                P->q_half[(int64_t)j * np + p][0] = q[j][0];
                P->q_half[(int64_t)j * np + p][1] = q[j][1];
            }
        }
    }
    P->t_B_product += MPI_Wtime() - t0;
}

// ====================================================================================
// Stage C: q_half rows to the plane owners, 2D FFT, crop, multiply-add per model
// ====================================================================================

typedef struct {
    int64_t *sc, *sd, *rc, *rd;
    fftw_complex_t *send, *recv, *plane;
} ReturnBuffers;

static void stage_C(ColliderPass *P, int i, int j, ReturnBuffers *rb)
{
    const KernelLayout *K = P->K;
    const int N = K->N, M = K->M, R = K->num_ranks, rank = K->rank, Nb = P->Nb;
    const int64_t np = K->my_pencils;
    const double coef = (i == j ? 1.0 : 2.0) / ((double)M * (double)M * (double)M);
    const double *t[COLLIDER_MAX_MODELS];
    for (int m = 0; m < P->num_models; m++) t[m] = collider_table_pair(&P->tables[m], i, j);

    for (int b = 0; b < K->num_batches; b++) {
        const int my_y_p = kernel_batch_y_p(K, rank, b);
        double t0 = MPI_Wtime();
        int64_t so = 0;
        for (int d = 0; d < R; d++) {
            const int y_p = kernel_batch_y_p(K, d, b);
            rb->sd[d] = so;
            if (y_p >= 0) {
                memcpy(rb->send + so, P->q_half + (int64_t)y_p * np, sizeof(fftw_complex_t) * (size_t)np);
                rb->sc[d] = np;
                so += np;
            } else {
                rb->sc[d] = 0;
            }
        }
        int64_t ro = 0;
        for (int src = 0; src < R; src++) {
            rb->rc[src] = (my_y_p >= 0) ? kernel_region_size(&K->bounds[src]) : 0;
            rb->rd[src] = ro;
            ro += rb->rc[src];
        }
        double t1 = MPI_Wtime();
        alltoallv(rb->send, rb->sc, rb->sd, rb->recv, rb->rc, rb->rd, R, P->comm);
        double t2 = MPI_Wtime();
        P->t_C_pack += t1 - t0;
        P->t_C_exchange += t2 - t1;
        if (my_y_p < 0) continue;

        // scatter each source's pencils (pencil = x_idx * z_count + z_idx) into the [z][x] plane
        for (int src = 0; src < R; src++) {
            const GridBounds *g = &K->bounds[src];
            const int xc = g->x_end - g->x_start, zc = g->z_end - g->z_start;
            const fftw_complex_t *blk = rb->recv + rb->rd[src];
            #pragma omp parallel for schedule(static)
            for (int z_idx = 0; z_idx < zc; z_idx++) {
                fftw_complex_t *row = rb->plane + (int64_t)(g->z_start + z_idx) * M + g->x_start;
                for (int x_idx = 0; x_idx < xc; x_idx++) {
                    row[x_idx][0] = blk[(int64_t)x_idx * zc + z_idx][0];
                    row[x_idx][1] = blk[(int64_t)x_idx * zc + z_idx][1];
                }
            }
        }
        FFTW_EXECUTE_DFT(P->plan2d_fwd, rb->plane, rb->plane);
        double t3 = MPI_Wtime();

        // crop and accumulate: out[m] += (w_ij / M^3) g_ij(l, u) Q on kept modes
        const int16_t *L = P->leg_l[b];
        const real_t *U = P->leg_u[b];
        #pragma omp parallel for schedule(static)
        for (int iz = 0; iz < N; iz++) {
            const fftw_complex_t *row = rb->plane + (int64_t)pad_idx(iz, N, M) * M;
            for (int ix = 0; ix < N; ix++) {
                const int64_t o = (int64_t)iz * N + ix;
                const int l = L[o];
                if (l < 0) continue;
                const double u = (double)U[o];
                const fftw_complex_t *q = &row[pad_idx(ix, N, M)];
                const double qr = (double)(*q)[0], qi = (double)(*q)[1];
                for (int m = 0; m < P->num_models; m++) {
                    const double *tm = t[m];
                    const double g = tm[l] + u * (tm[Nb + l] + u * (tm[2 * Nb + l] + u * tm[3 * Nb + l]));
                    const double wg = coef * g;
                    if (P->out_double) {
                        double *out = (double *)collider_out_plane(P, m, b);
                        out[2 * o] += wg * qr;
                        out[2 * o + 1] += wg * qi;
                    } else {
                        float *out = (float *)collider_out_plane(P, m, b);
                        out[2 * o] += (float)(wg * qr);
                        out[2 * o + 1] += (float)(wg * qi);
                    }
                }
            }
        }
        double t4 = MPI_Wtime();
        P->t_C_fft2 += t3 - t2;
        P->t_C_accumulate += t4 - t3;
    }
}

// ====================================================================================
// Stages B and C over all pairs i <= j
// ====================================================================================

void collider_stages_BC(ColliderPass *P)
{
    const KernelLayout *K = P->K;
    const int N = K->N, M = K->M, R = K->num_ranks, Nb = P->Nb;
    const int64_t np = K->my_pencils, plane = (int64_t)M * M;

    if (P->num_models > COLLIDER_MAX_MODELS) {
        fprintf(stderr, "[Collider_MPI] ERROR: %d models > %d\n", P->num_models, COLLIDER_MAX_MODELS);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    P->lines_i = collider_alloc_complex((int64_t)M * np, "slot lines (i)");
    P->lines_j = collider_alloc_complex((int64_t)M * np, "slot lines (j)");
    P->q_half = collider_alloc_complex((int64_t)(N / 2 + 1) * np, "q_half");
    memset(P->q_half, 0, sizeof(fftw_complex_t) * (size_t)((N / 2 + 1) * np));   // row N/2 stays 0
    fftw_complex_t *scratch = collider_alloc_complex((int64_t)omp_get_max_threads() * M, "product lines");

    ReturnBuffers rb;
    rb.sc = (int64_t *)alloc_or_abort(sizeof(int64_t) * R, "counts");
    rb.sd = (int64_t *)alloc_or_abort(sizeof(int64_t) * R, "counts");
    rb.rc = (int64_t *)alloc_or_abort(sizeof(int64_t) * R, "counts");
    rb.rd = (int64_t *)alloc_or_abort(sizeof(int64_t) * R, "counts");
    rb.send = collider_alloc_complex((int64_t)R * np, "return send buffer");
    rb.recv = collider_alloc_complex(plane, "return recv buffer");
    rb.plane = collider_alloc_complex(plane, "return plane");

    const double t_start = MPI_Wtime();
    const int64_t total = (int64_t)Nb * (Nb + 1) / 2;
    int64_t done = 0;
    for (int i = 0; i < Nb; i++) {
        slot_lines(P, i / 2, P->lines_i);
        int slot_j = -1;                                  // slot held in lines_j
        for (int j = i; j < Nb; j++) {
            const fftw_complex_t *Lj = P->lines_i;
            if (j / 2 != i / 2) {
                if (slot_j != j / 2) {
                    slot_lines(P, j / 2, P->lines_j);
                    slot_j = j / 2;
                }
                Lj = P->lines_j;
            }
            pair_product(P, P->lines_i, i & 1, Lj, j & 1, scratch);
            stage_C(P, i, j, &rb);
            progress(P, "stages B+C, pairs", ++done, total, t_start);
        }
    }

    free(scratch);
    free(rb.sc);
    free(rb.sd);
    free(rb.rc);
    free(rb.rd);
    free(rb.send);
    free(rb.recv);
    free(rb.plane);
}

// ====================================================================================
// Output fix-up: y = 0 planes exactly Hermitian (kernel_fix_self_conjugate_plane's rule)
// ====================================================================================

#define FIX_PLANE(T)                                                                     \
    do {                                                                                 \
        T *s = (T *)pl;                                                                  \
        const int h = N / 2;                                                             \
        for (int z = 1; z < h; z++)                                                      \
            for (int x = 0; x < N; x++) {                                                \
                const int64_t from = 2 * ((int64_t)z * N + x);                           \
                const int64_t to = 2 * ((int64_t)(N - z) * N + (N - x) % N);             \
                s[to] = s[from];                                                         \
                s[to + 1] = -s[from + 1];                                                \
            }                                                                            \
        for (int x = 1; x < h; x++) {                                                    \
            s[2 * (N - x)] = s[2 * x];                                                   \
            s[2 * (N - x) + 1] = -s[2 * x + 1];                                          \
            s[2 * ((int64_t)h * N + N - x)] = s[2 * ((int64_t)h * N + x)];               \
            s[2 * ((int64_t)h * N + N - x) + 1] = -s[2 * ((int64_t)h * N + x) + 1];      \
        }                                                                                \
        s[1] = 0;                                                                        \
        s[2 * ((int64_t)h * N) + 1] = 0;                                                 \
        s[2 * h + 1] = 0;                                                                \
        s[2 * ((int64_t)h * N + h) + 1] = 0;                                             \
    } while (0)

void collider_fix_output(ColliderPass *P)
{
    const KernelLayout *K = P->K;
    const int N = K->N;
    for (int b = 0; b < K->my_num_pairs; b++) {
        if (kernel_batch_y_p(K, K->rank, b) != 0) continue;
        for (int m = 0; m < P->num_models; m++) {
            void *pl = collider_out_plane(P, m, b);
            if (P->out_double)
                FIX_PLANE(double);
            else
                FIX_PLANE(float);
        }
    }
}
#undef FIX_PLANE
