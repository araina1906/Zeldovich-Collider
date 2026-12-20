#ifndef COLLIDER_PASS_H
#define COLLIDER_PASS_H

// ====================================================================================
// THE COLLIDER QUADRATIC TERM: stages A, B, C (C port of ColliderPass in the Python reference pass (collider_mpi.py, not in this repository))
// ====================================================================================
//   Q(k) = sum_{i <= j} w_ij g_ij(k) FT[Phi_i Phi_j](k),   w_ij = 2 - delta_ij,
//   Phi_i = IFT[psi_i phi],  psi_i the cubic Lagrange basis (collider_basis.h),
//   g_ij the per-bin cubic of each model's table (collider_table.h), 1/M^3 folded into w.
//
// Layout, padding, exchanges and FFT plans are Kernel_MPI's (kernel_grid.h, kernel_pass.c):
//
//   A (once)      for each of my y-pairs: the Lagrange stencil of the plane; for each shell slot
//                 a = 0 .. nA-1 (nA = ceil(Nb/2)): phi (psi_2a + i psi_2a+1) padded to M x M,
//                 2D backward FFT, pack, Alltoallv into store[a] (Kernel_MPI's recv_buffer
//                 layout [src][batch][slice][pencil], N slices per pencil, y in Fourier space)
//   B (per pair)  per pencil: the y lines of slots i/2 and j/2 (unpack with y_base, 1D backward
//                 FFT: real part Phi_2a, imaginary part Phi_2a+1), the product Phi_i Phi_j,
//                 1D forward FFT, rows y = 0 .. N/2-1 into q_half (row N/2 stays 0: Nyquist).
//                 The lines of slot i/2 are kept for the whole j loop, those of slot j/2 until
//                 the slot changes (as the Python's shells = "fourier").
//   C (per pair)  per batch: q_half rows to the plane owners, scatter into M x M, 2D forward
//                 FFT, crop to N x N; on kept modes (in band, not Nyquist)
//                 out[m] += (w_ij / M^3) g^(m)_ij(l, u) Q, for every model m, in double
//                 (or single: out_double = 0).
// ====================================================================================

#include <mpi.h>
#include <stdint.h>

#include "precision.h"
#include "kernel_grid.h"
#include "collider_basis.h"
#include "collider_table.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const KernelLayout *K;
    MPI_Comm comm;
    const ColliderBasis *B;
    const ColliderTable *tables;     // [num_models], all on B's bins
    int num_models;
    int Nb, nA;
    double kf;                       // 2 pi / BoxSize
    int out_double;                  // output sums: 1 double, 0 single
    int verbose;                     // progress on rank 0: 0 none, 1 every 10%, 2 every step

    fftw_complex_t **store;          // [nA], each K->recv_total = N * my_pencils
    fftw_complex_t *lines_i, *lines_j;   // [my_pencils][M]: real-space y lines of two slots
    fftw_complex_t *q_half;          // [(N/2+1)][my_pencils]
    int16_t **leg_l;                 // [my_num_pairs] N*N [z][x]: output bin, -1 = not kept
    real_t **leg_u;                  // [my_num_pairs] N*N: u in the bin
    void **out;                      // [num_models * my_num_pairs] N*N complex, double or float

    fftw_plan_t plan2d_bwd, plan2d_fwd;  // M x M in place
    fftw_plan_t plan1d_bwd, plan1d_fwd;  // length M in place

    // wall times (s), as the Python's names
    double t_A_weights, t_A_fill, t_A_fft2, t_A_pack, t_A_exchange;
    double t_B_lines, t_B_product;
    double t_C_pack, t_C_exchange, t_C_fft2, t_C_accumulate;
} ColliderPass;

// Plans, buffers, the output legs of my planes and zeroed output planes. Collective.
void collider_pass_init(ColliderPass *P, const KernelLayout *K, MPI_Comm comm, const ColliderBasis *B,
                        const ColliderTable *tables, int num_models, double box_size, int out_double,
                        int verbose);

void collider_pass_free(ColliderPass *P);

// Stage A: the shell store from my phi planes (phi[b], b < my_num_pairs: plane y_p of batch b,
// N*N [z][x], with Kernel_MPI's fix-ups and the Nyquist modes zeroed). Collective.
void collider_stage_A(ColliderPass *P, fftw_complex_t *const *phi);

// Stages B and C for every pair i <= j. Collective. Frees nothing: call collider_pass_free.
void collider_stages_BC(ColliderPass *P);

// Output plane of model m and batch b (N*N complex; double if out_double, else float)
static inline void *collider_out_plane(const ColliderPass *P, int m, int b)
{
    return P->out[(int64_t)m * P->K->my_num_pairs + b];
}

// Make my y = 0 output planes exactly Hermitian (Kernel_MPI's kernel_fix_self_conjugate_plane,
// on the double or float planes)
void collider_fix_output(ColliderPass *P);

// Bytes of the large buffers on a rank with this many pencils and y-pairs: [0] shell store,
// [1] cached slot lines, [2] q_half, [3] output legs, [4] output planes (all models),
// [5] stage A or C scratch (the larger)
void collider_pass_memory(int N, int M, int num_ranks, int64_t pencils, int pairs, int Nb, int num_models,
                          int out_double, double bytes[6]);

// fftw_complex_t buffer, ALIGN_BYTES aligned (Kernel_MPI's kernel_alloc_complex); aborts if out of memory
fftw_complex_t *collider_alloc_complex(int64_t count, const char *what);

#ifdef __cplusplus
}
#endif

#endif
