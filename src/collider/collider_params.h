#ifndef COLLIDER_PARAMS_H
#define COLLIDER_PARAMS_H

// ====================================================================================
// Collider_MPI parameters, read from the run file (a plain .par) with ParseHeader, the parser
// Zeldovich_MPI and Kernel_MPI use. Other keys in the file are ignored.
//
//   BoxSize, NumZRanks                  required (as for Kernel_MPI)
//   ZD_PNG_DIR                          input folder, default "png_slices"
//   ZD_PNG_FileFloat64                  0 (default): write float32 files, 1: float64
//   KernelPadM                          padded size M (default: Kernel_MPI's choice)
//   Collider_nu, Collider_Nb            the models; give the default table names
//   Collider_table                      tables, one per nu, or one template with {nu}
//                                       (default table_nu<tag>_Nb<Nb>.npz); the program reads
//                                       the .bin of the same stem
//   Collider_name                       output names, likewise (default collider_nu<tag>)
//   Collider_out_dir                    output folder (default: the input folder)
//   Collider_out_precision              "double" (default) or "single": the sums of the output
//                                       planes; the file type is ZD_PNG_FileFloat64
//   Collider_shells                     "fourier" (default; the only one in this version)
//   Collider_verbose                    progress lines: 0, 1 or 2
//   Collider_precision, Collider_workers  Python-only; noted and ignored (the build sets the
//                                       precision, OMP_NUM_THREADS the threads)
//   Collider_fNL                        f_NL values ("500" or "500 -500"): not used by Collider_MPI;
//                                       PNG_Combine makes one white-noise set per model and value
//                                       when it is given no --set, and one load
//                                       folder per model and value
//
// Lists ("1.2 2.2j", "a.npz b.npz") split at spaces and commas, as in collider/python-dep/zpng_io.py.
// Relative paths are left as they are: taken from the folder the program runs in.
// ====================================================================================

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define COLLIDER_MAX_MODELS 32
#define COLLIDER_PATH_MAX 4096
#define COLLIDER_NAME_MAX 256
#define COLLIDER_MAX_FNL 32

typedef struct {
    double box_size;
    int found_box_size;
    int num_z_ranks;                     // 0 if missing
    char png_dir[COLLIDER_PATH_MAX];
    char out_dir[COLLIDER_PATH_MAX];     // "" if not set
    int file_float64;
    int pad_M;                           // -1 if not set
    int num_nu;                          // Collider_nu entries (0 if not set)
    int Nb;                              // Collider_Nb, 0 if not set
    int num_tables;                      // 0: no table given and no default possible
    char table[COLLIDER_MAX_MODELS][COLLIDER_PATH_MAX];   // as written (.npz or .bin)
    int num_names;                       // 0: default names from the tables' nu
    char name[COLLIDER_MAX_MODELS][COLLIDER_NAME_MAX];
    int out_double;                      // 1 double, 0 single
    char shells[16];
    int verbose;
    char precision[16];                  // Collider_precision as written, "" if absent
    int workers;                         // Collider_workers, -1 if absent
    char nu_tag[COLLIDER_MAX_MODELS][64];   // file-name tag of each Collider_nu ("1.2", "2.2j")
    int num_fnl;                         // Collider_fNL entries (0 if not set)
    char fnl[COLLIDER_MAX_FNL][64];      // as written, each checked to be a finite number
} ColliderParams;

// Returns 0 on success; otherwise non-zero with a one-line message in err. A syntax error in
// the file makes ParseHeader print it and exit.
int collider_params_load(const char *path, ColliderParams *cp, char *err, size_t errlen);

// The models' kernel names without reading any table, as PNG_Combine names its sets:
// Collider_name if given, else collider_nu<tag> for every Collider_nu. Returns how many (0: no
// models in the file). Collider_MPI names unnamed models from its tables' nu instead, which is
// the same when the tables were made from Collider_nu.
int collider_params_model_names(const ColliderParams *cp, char (*names)[COLLIDER_NAME_MAX]);

#ifdef __cplusplus
}
#endif

#endif // COLLIDER_PARAMS_H
