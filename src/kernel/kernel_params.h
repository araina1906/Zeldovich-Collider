#ifndef KERNEL_PARAMS_H
#define KERNEL_PARAMS_H

// Kernel_MPI parameters, read from a plain .par file with ParseHeader -- the same parser
// Zeldovich_MPI and Abacus use. Expand .par2 files to .par first (GenParam, or
// scripts/par2_to_par.py); ParseHeader does not evaluate #include, @Var@ or expressions.

#include "kernel_terms.h"   // FnlType, FNL_COUNT, fnl_type_name

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double box_size;
    double num_z_ranks;
    double fnl[FNL_COUNT];   // ZD_f_NL_<fnl_type_name(i)>, indexed by FnlType
    double pad_M;            // KernelPadM, or -1
    // 1 if the key is in the file
    int found_box_size;
    int found_num_z_ranks;
    int found_fnl[FNL_COUNT];
    int found_pad_M;
    char png_dir[4096];  // ZD_PNG_DIR, or "png_slices"
    int file_float64;    // ZD_PNG_FileFloat64: 1 writes kernels as float64, 0 (default) float32
    double n_s;          // ZD_n_s
    int found_n_s;
    int powerspec_k;     // KernelPowerSpecK: 1 replaces |k| by P_phi(k)^(-1/3) ∝ |k|^((4-n_s)/3)
} KernelParams;

// Keys: BoxSize, NumZRanks, ZD_f_NL_local, ZD_f_NL_equil, ZD_f_NL_orthoCMB,
// ZD_f_NL_orthoLSS, ZD_f_NL_spin2_PNG (every ZD_f_NL_<fnl_type_name>), optional ZD_PNG_DIR
// (default "png_slices"), optional KernelPadM, optional ZD_PNG_FileFloat64 (default 0: write
// float32), optional ZD_n_s and KernelPowerSpecK.
// Other keys in the file are ignored. Returns 0 on success, non-zero if the file cannot
// be read or ZD_PNG_DIR does not fit. Missing keys are reported through the found_* flags,
// not here. A syntax error in the file makes ParseHeader print the error and exit.
int kernel_params_load(const char *path, KernelParams *kp);


#ifdef __cplusplus
}
#endif

#endif // KERNEL_PARAMS_H
