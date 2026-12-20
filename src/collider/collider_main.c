/*
 * Collider_MPI: the collider quadratic term Q of our hybrid-binned kernel, in Kernel_MPI's place.
 * C port of the Python reference pass (run-collider-kernel.py + collider_mpi.py, not in this repository).
 * How to build and run the whole chain: collider/README.md.
 *
 * Reads   <PNG_DIR>/Phi_gaussian_y.{y}, y = 0 .. N/2     (Zeldovich_MPI's DUMP_GAUSSIAN_D output)
 *         <table>.bin, one per model                      (make-collider-table.py)
 * Writes  <OUT_DIR>/kernel_<name>_y.{y}, y = 0 .. N/2     (for PNG_Combine --set <name>)
 *
 * Usage:  mpiexec -n R Collider_MPI [run.par] [--png-dir DIR] [--out-dir DIR] [--layout]
 *
 *   --layout     print every rank's pencil block and y-pairs (as each rank sees them)
 *
 * Environment (as Kernel_MPI): PARAM_FILE, PNG_DIR, OUT_DIR override the run file's values;
 * command-line arguments override these. Relative paths are taken from the folder the program
 * runs in. Run-file keys: see collider_params.h.
 *
 * Ranks: R must be a multiple of NumZRanks and at most N/2 + 1 (any such R, not only
 * NumZRanks^2). The rank grid, pencil blocks and y-pair ownership are Kernel_MPI's
 * (zd_topology_init_standalone, kernel_layout_init), so the files do not depend on R.
 *
 * Precision: shells, products, FFTs and exchanges follow the build (-Ddouble_precision, default
 * single); the output planes are summed in double unless Collider_out_precision = "single".
 *
 * Run: setup, stage A (shells), stages B and C (every pair i <= j, every model), the y = 0 output
 * planes made Hermitian, every rank writes the planes it owns (temporary name, then renamed), and
 * rank 0 writes <OUT_DIR>/kernel_<name>.json per model (as run-collider-kernel.py, plus the C's
 * output precision and threads).
 */

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "config.h"
#include "precision.h"
#include "types.h"
#include "mpi_topology.h"
#include "png_slice_io.h"

#include "kernel_grid.h"
#include "kernel_io.h"

#include "collider_basis.h"
#include "collider_params.h"
#include "collider_pass.h"
#include "collider_table.h"

#ifdef USE_DOUBLE_PRECISION
#define BUILD_PRECISION "double"
#else
#define BUILD_PRECISION "single"
#endif

#define MSG_LEN 1024
#define MAX_WARN 32

// Everything rank 0 decides during setup, broadcast to all ranks as bytes (no pointers)
typedef struct {
    int status;                                   // 0: go on; otherwise err says why
    char err[MSG_LEN];
    int N, M, in_bytes, out_bytes, out_double, verbose, num_z_ranks;
    double box;
    char png_dir[COLLIDER_PATH_MAX];
    char out_dir[COLLIDER_PATH_MAX];
    int num_models, Nb, ends;
    double nu_re[COLLIDER_MAX_MODELS], nu_im[COLLIDER_MAX_MODELS];
    char name[COLLIDER_MAX_MODELS][COLLIDER_NAME_MAX];
    char table[COLLIDER_MAX_MODELS][COLLIDER_PATH_MAX];   // the .bin files read
    int num_warn;
    char warn[MAX_WARN][512];
} ColliderRun;

static int fail(ColliderRun *run, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(run->err, sizeof(run->err), fmt, ap);
    va_end(ap);
    run->status = 1;
    return 1;
}

static void warn(ColliderRun *run, const char *fmt, ...)
{
    if (run->num_warn >= MAX_WARN) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(run->warn[run->num_warn++], sizeof(run->warn[0]), fmt, ap);
    va_end(ap);
}

static int file_exists(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0;
}

// <stem>.bin for <stem>.<ext> (os.path.splitext rule: a leading dot is not an extension)
static void bin_path(const char *table, char *out, size_t len)
{
    snprintf(out, len, "%s", table);
    char *slash = strrchr(out, '/');
    char *base = slash ? slash + 1 : out;
    char *dot = strrchr(base, '.');
    int stem_has_text = 0;                                   // something other than dots before it
    for (char *c = base; dot != NULL && c < dot; c++) stem_has_text |= (*c != '.');
    if (stem_has_text) *dot = '\0';
    size_t n = strlen(out);
    if (n + 5 < len) memcpy(out + n, ".bin", 5);
}

static double peak_rss_gb(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return ru.ru_maxrss / 1.0e9;      // bytes on macOS
#else
    return ru.ru_maxrss / 1.0e6;      // kB on Linux
#endif
}

// mkdir -p
static int make_dirs(const char *dir)
{
    char buf[COLLIDER_PATH_MAX];
    snprintf(buf, sizeof(buf), "%s", dir);
    for (char *c = buf + 1; *c; c++) {
        if (*c != '/') continue;
        *c = '\0';
        if (mkdir(buf, 0777) != 0 && errno != EEXIST) return 1;
        *c = '/';
    }
    if (mkdir(buf, 0777) != 0 && errno != EEXIST) return 1;
    struct stat st;
    return (stat(buf, &st) == 0 && S_ISDIR(st.st_mode)) ? 0 : 1;
}

// One N x N output plane ([z][x], double or float) as bytes_per_real, written to a temporary
// name and renamed, so an interrupted run never leaves a half-written slice (as zpng_io.write_slice)
static int write_plane(const char *path, int N, const void *plane, int is_double, int bytes_per_real)
{
    char tmp[COLLIDER_PATH_MAX + COLLIDER_NAME_MAX + 96];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int)getpid());
    const size_t n = (size_t)N * N;
    int err = is_double ? png_slice_write_double(tmp, n, (const double *)plane, bytes_per_real)
                        : png_slice_write_float(tmp, n, (const float *)plane, bytes_per_real);
    if (err != 0) {
        remove(tmp);
        return 1;
    }
    if (rename(tmp, path) != 0) {
        remove(tmp);
        return 1;
    }
    return 0;
}

// A JSON string: quotes, backslashes and control characters escaped
static void json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (const unsigned char *c = (const unsigned char *)s; *c; c++) {
        if (*c == '"' || *c == '\\') fprintf(f, "\\%c", *c);
        else if (*c < 0x20) fprintf(f, "\\u%04x", *c);
        else fputc(*c, f);
    }
    fputc('"', f);
}

// Absolute form of a path (as os.path.abspath; the path itself if it cannot be resolved)
static void abs_path(const char *path, char *out, size_t len)
{
    char buf[PATH_MAX];
    if (realpath(path, buf) != NULL) snprintf(out, len, "%s", buf);
    else snprintf(out, len, "%s", path);
}

typedef struct {
    double tA, tBC, t_acc, total, rss;
    int ranks, threads;
    const char *param_file;
} RunRecord;

// <out_dir>/kernel_<name>.json for model m, the fields of run-collider-kernel.py's record
static int write_json(const ColliderRun *run, int m, const RunRecord *rec)
{
    char path[COLLIDER_PATH_MAX + COLLIDER_NAME_MAX + 64], tmp[COLLIDER_PATH_MAX + COLLIDER_NAME_MAX + 96];
    char buf[COLLIDER_PATH_MAX];
    snprintf(path, sizeof(path), "%s/kernel_%s.json", run->out_dir, run->name[m]);
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int)getpid());
    FILE *f = fopen(tmp, "w");
    if (f == NULL) return 1;
    char created[32];
    time_t now = time(NULL);
    strftime(created, sizeof(created), "%Y-%m-%dT%H:%M:%S", localtime(&now));

    fprintf(f, "{\n \"name\": ");
    json_str(f, run->name[m]);
    fprintf(f, ",\n \"nu\": [\n  %.17g,\n  %.17g\n ],\n \"Nb\": %d,\n \"ends\": \"%s\",\n \"table\": ",
            run->nu_re[m], run->nu_im[m], run->Nb, run->ends == COLLIDER_ENDS_CLAMP ? "clamp" : "extrapolate");
    abs_path(run->table[m], buf, sizeof(buf));
    json_str(f, buf);
    fprintf(f, ",\n \"models_in_pass\": [");
    for (int i = 0; i < run->num_models; i++) {
        fprintf(f, "%s\n  ", i ? "," : "");
        json_str(f, run->name[i]);
    }
    fprintf(f, "\n ],\n \"N\": %d,\n \"M\": %d,\n \"BoxSize\": %.17g,\n \"ranks\": %d,\n \"NumZRanks\": %d,\n",
            run->N, run->M, run->box, rec->ranks, run->num_z_ranks);
    fprintf(f, " \"precision\": \"%s\",\n \"out_precision\": \"%s\",\n \"shells\": \"fourier\",\n"
               " \"threads_per_rank\": %d,\n \"png_dir\": ",
            BUILD_PRECISION, run->out_double ? "double" : "single", rec->threads);
    abs_path(run->png_dir, buf, sizeof(buf));
    json_str(f, buf);
    fprintf(f, ",\n \"run_file\": ");
    abs_path(rec->param_file, buf, sizeof(buf));
    json_str(f, buf);
    fprintf(f, ",\n \"out_float64\": %s,\n \"time_stage_A\": %.17g,\n \"time_stages_BC\": %.17g,\n"
               " \"time_accumulate_all_models\": %.17g,\n \"time_total\": %.17g,\n"
               " \"peak_rss_gb_max_rank\": %.17g,\n \"warnings\": [",
            run->out_bytes == PNG_SLICE_F64 ? "true" : "false", rec->tA, rec->tBC, rec->t_acc, rec->total,
            rec->rss);
    for (int w = 0; w < run->num_warn; w++) {
        fprintf(f, "%s\n  ", w ? "," : "");
        json_str(f, run->warn[w]);
    }
    fprintf(f, "%s],\n \"created\": \"%s\",\n \"code\": \"Collider_MPI (C, Zeldovich-PNG/src/collider)\"\n}",
            run->num_warn ? "\n " : "", created);
    if (fclose(f) != 0 || rename(tmp, path) != 0) {
        remove(tmp);
        return 1;
    }
    return 0;
}

// ====================================================================================
// Rank 0: read and check everything (the checks of run-collider-kernel.py's setup)
// ====================================================================================

static int setup_rank0(const char *param_file, const char *png_dir_arg, const char *out_dir_arg,
                       int num_ranks, ColliderRun *run, ColliderTable *tables)
{
    char msg[MSG_LEN];
    ColliderParams *cp = (ColliderParams *)calloc(1, sizeof(ColliderParams));
    if (cp == NULL) return fail(run, "out of memory");
    if (collider_params_load(param_file, cp, msg, sizeof(msg)) != 0) {
        free(cp);
        return fail(run, "%s", msg);
    }
    if (!cp->found_box_size || cp->num_z_ranks == 0) {
        free(cp);
        return fail(run, "%s must define BoxSize and NumZRanks", param_file);
    }
    if (!(cp->box_size > 0)) {
        free(cp);
        return fail(run, "BoxSize = %g must be positive", cp->box_size);
    }
    run->box = cp->box_size;
    run->num_z_ranks = cp->num_z_ranks;
    run->out_double = cp->out_double;
    run->out_bytes = cp->file_float64 ? PNG_SLICE_F64 : PNG_SLICE_F32;
    run->verbose = cp->verbose;
    snprintf(run->png_dir, sizeof(run->png_dir), "%s",
             (png_dir_arg && png_dir_arg[0]) ? png_dir_arg : cp->png_dir);
    snprintf(run->out_dir, sizeof(run->out_dir), "%s",
             (out_dir_arg && out_dir_arg[0]) ? out_dir_arg : (cp->out_dir[0] ? cp->out_dir : run->png_dir));

    // Python-only keys: say what happens instead
    if (strcmp(cp->shells, "fourier") != 0) {
        free(cp);
        return fail(run, "Collider_shells = \"%s\": only \"fourier\" is in the C version so far", cp->shells);
    }
    if (cp->precision[0] && strcmp(cp->precision, BUILD_PRECISION) != 0) {
        warn(run, "note: Collider_precision = \"%s\" is for the Python pass; this build computes in %s "
                  "(-Ddouble_precision)", cp->precision, BUILD_PRECISION);
    }
    if (cp->workers >= 0) {
        warn(run, "note: Collider_workers is for the Python pass; threads per rank = OMP_NUM_THREADS (%d)",
             omp_get_max_threads());
    }

    // ---- the dump: N and type from Phi_gaussian_y.0, then every slice present with that size ----
    char path[COLLIDER_PATH_MAX + 64];
    snprintf(path, sizeof(path), "%s/Phi_gaussian_y.0", run->png_dir);
    int N = -1, in_bytes = 0;
    if (png_slice_detect(path, &N, &in_bytes) != 0) {
        free(cp);
        return fail(run, "%s missing or not N*N complex float32/float64 (run Zeldovich_MPI with DUMP_GAUSSIAN_D first)", path);
    }
    if (N % 2 != 0) { free(cp); return fail(run, "N = %d must be even", N); }
    for (int y = 0; y <= N / 2; y++) {
        snprintf(path, sizeof(path), "%s/Phi_gaussian_y.%d", run->png_dir, y);
        if (png_slice_format(path, (size_t)N * N) != in_bytes) {
            free(cp);
            return fail(run, "%s missing or not an %dx%d slice like Phi_gaussian_y.0", path, N, N);
        }
    }
    run->N = N;
    run->in_bytes = in_bytes;

    // ---- ranks and padding ----
    if (num_ranks % run->num_z_ranks != 0 || run->num_z_ranks < 0) {
        free(cp);
        return fail(run, "%d ranks is not a multiple of NumZRanks = %d", num_ranks, run->num_z_ranks);
    }
    if (num_ranks > N / 2 + 1) {
        free(cp);
        return fail(run, "%d ranks > N/2 + 1 = %d: every rank needs a y-pair", num_ranks, N / 2 + 1);
    }
    int M = (cp->pad_M > 0) ? cp->pad_M : kernel_choose_pad_M(N, 0);
    if (M < N || M % 4 != 0 || (M - N) % 2 != 0) {
        free(cp);
        return fail(run, "padded size M = %d invalid: need M >= N = %d, M %% 4 == 0, (M - N) even", M, N);
    }
    if (2 * M < 3 * N) warn(run, "WARNING: M = %d < 3N/2 = %d: the quadratic product will alias", M, 3 * N / 2);
    run->M = M;

    // ---- the tables: each one read and checked, then all on the same bins ----
    if (cp->num_tables == 0) {
        free(cp);
        return fail(run, "no table: set Collider_table (or Collider_nu and Collider_Nb) in the run file");
    }
    run->num_models = cp->num_tables;
    for (int m = 0; m < cp->num_tables; m++) {
        bin_path(cp->table[m], run->table[m], sizeof(run->table[m]));
        if (!file_exists(run->table[m])) {
            int npz = file_exists(cp->table[m]) && strcmp(cp->table[m], run->table[m]) != 0;
            fail(run, "table %s not found%s", run->table[m],
                 npz ? " (its .npz is there: make-collider-table.py --convert <the .npz> writes it)"
                     : " (run make-collider-table.py on the run file first)");
            for (int i = 0; i < m; i++) collider_table_free(&tables[i]);
            free(cp);
            return 1;
        }
        if (collider_table_read(run->table[m], &tables[m], msg, sizeof(msg)) != 0) {
            fail(run, "%s", msg);
            for (int i = 0; i < m; i++) collider_table_free(&tables[i]);
            free(cp);
            return 1;
        }
        const ColliderTable *T = &tables[m];
        if (isfinite(T->box)) {
            if (fabs(T->box - run->box) > 1e-6 * run->box) {
                fail(run, "%s built for BoxSize %g, the run file has %g: the bins would sit at the wrong k. "
                          "Rebuild the table with --box %g --N %d", run->table[m], T->box, run->box, run->box, N);
                for (int i = 0; i <= m; i++) collider_table_free(&tables[i]);
                free(cp);
                return 1;
            }
        } else {
            warn(run, "WARNING: %s has no box: its edges are taken in units of 1/(BoxSize length unit)", run->table[m]);
        }
        if (T->N != 0 && T->N != N) {
            warn(run, "WARNING: %s: band set for N = %lld, the dump has N = %d", run->table[m], T->N, N);
        }
        if (m > 0 && !collider_table_same_bins(&tables[0], T)) {
            fail(run, "%s and %s are on different bins (Nb, band or ends): one pass shares the shells, so every "
                      "table needs the same bins. Rebuild them from one run file, or run them separately",
                 run->table[m], run->table[0]);
            for (int i = 0; i <= m; i++) collider_table_free(&tables[i]);
            free(cp);
            return 1;
        }
        run->nu_re[m] = T->nu_re;
        run->nu_im[m] = T->nu_im;
    }
    run->Nb = tables[0].Nb;
    run->ends = tables[0].ends;

    const double kf = 2.0 * M_PI / run->box, kNyq = M_PI * N / run->box;
    const double *e = tables[0].edges;
    if (e[0] > kf) warn(run, "WARNING: band starts at %.3g k_f: the lowest modes are left out", e[0] / kf);
    if (e[run->Nb] < kNyq) warn(run, "WARNING: band ends at %.3g k_Nyq: higher modes are left out", e[run->Nb] / kNyq);

    // ---- output names: one per table, default collider_nu<tag> ----
    int bad = 0;
    if (cp->num_names == 0) {
        for (int m = 0; m < run->num_models; m++) {
            char tag[64];
            collider_nu_tag(tag, sizeof(tag), run->nu_re[m], run->nu_im[m]);
            snprintf(run->name[m], sizeof(run->name[m]), "collider_nu%s", tag);
        }
    } else if (cp->num_names != run->num_models) {
        fail(run, "%d output names for %d tables: give one name per table", cp->num_names, run->num_models);
        bad = 1;
    } else {
        for (int m = 0; m < run->num_models; m++) memcpy(run->name[m], cp->name[m], sizeof(run->name[m]));
    }
    for (int m = 0; m < run->num_models && !bad; m++) {
        if (run->name[m][0] == '\0' || strchr(run->name[m], '/') != NULL) {
            fail(run, "output name \"%s\" not allowed (empty or has '/')", run->name[m]);
            bad = 1;
        }
        for (int i = 0; i < m && !bad; i++) {
            if (strcmp(run->name[i], run->name[m]) == 0) {
                fail(run, "output name %s repeats: the models would overwrite each other", run->name[m]);
                bad = 1;
            }
        }
    }
    free(cp);
    if (bad) {
        for (int m = 0; m < run->num_models; m++) collider_table_free(&tables[m]);
        return 1;
    }
    return 0;
}

// ====================================================================================
// Main
// ====================================================================================

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int world_rank = 0, num_ranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
    double t_start = MPI_Wtime();

    // ---- arguments and environment (as Kernel_MPI) ----
    const char *param_file = getenv("PARAM_FILE") ? getenv("PARAM_FILE") : ".runtime/param.par";
    const char *png_dir_arg = getenv("PNG_DIR");
    const char *out_dir_arg = getenv("OUT_DIR");
    int show_layout = 0, bad_arg = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--png-dir") == 0 && i + 1 < argc) {
            png_dir_arg = argv[++i];
        } else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
            out_dir_arg = argv[++i];
        } else if (strcmp(argv[i], "--layout") == 0) {
            show_layout = 1;
        } else if (argv[i][0] != '-') {
            param_file = argv[i];
        } else {
            bad_arg = i;
        }
    }

    // ---- rank 0 reads and checks; everyone gets the result ----
    ColliderRun *run = (ColliderRun *)calloc(1, sizeof(ColliderRun));
    ColliderTable tables[COLLIDER_MAX_MODELS];
    memset(tables, 0, sizeof(tables));
    if (run == NULL) {
        fprintf(stderr, "[Collider_MPI] ERROR: out of memory\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (world_rank == 0) {
        if (bad_arg) fail(run, "unknown argument %s (usage: Collider_MPI [run.par] [--png-dir DIR] "
                               "[--out-dir DIR] [--layout])", argv[bad_arg]);
        else setup_rank0(param_file, png_dir_arg, out_dir_arg, num_ranks, run, tables);
    }
    MPI_Bcast(run, (int)sizeof(ColliderRun), MPI_BYTE, 0, MPI_COMM_WORLD);
    if (run->status != 0) {
        if (world_rank == 0) fprintf(stderr, "[Collider_MPI] ERROR: %s\n", run->err);
        free(run);
        MPI_Finalize();                                   // every rank leaves together
        return 1;
    }

    // ---- the tables' arrays to every rank ----
    const int N = run->N, M = run->M, Nb = run->Nb;
    const int64_t n_coeff = 4LL * Nb * Nb * Nb;
    if (n_coeff > INT_MAX) {
        if (world_rank == 0) fprintf(stderr, "[Collider_MPI] ERROR: Nb = %d too large\n", Nb);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int m = 0; m < run->num_models; m++) {
        ColliderTable *T = &tables[m];
        if (world_rank != 0) {
            T->Nb = Nb;
            T->ends = run->ends;
            T->nu_re = run->nu_re[m];
            T->nu_im = run->nu_im[m];
            T->edges = (double *)malloc(sizeof(double) * (size_t)(Nb + 1));
            T->coeff = (double *)malloc(sizeof(double) * (size_t)n_coeff);
            if (T->edges == NULL || T->coeff == NULL) {
                fprintf(stderr, "[Collider_MPI] ERROR: rank %d out of memory for the tables\n", world_rank);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        MPI_Bcast(T->edges, Nb + 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(T->coeff, (int)n_coeff, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }

    // ---- topology (Zeldovich_MPI's Cartesian grid) and layout (Kernel_MPI's) ----
    if (zd_topology_init_standalone(num_ranks, run->num_z_ranks) != 0) {
        if (world_rank == 0) fprintf(stderr, "[Collider_MPI] ERROR: topology init failed\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int rank = zd_cart_rank;
    KernelLayout K;
    kernel_layout_init(&K, N, M, num_ranks, rank, zd_cart_size_x, zd_cart_size_z);

    // ---- the run, as rank 0 of the grid sees it ----
    if (rank == 0) {
        int pairs_min = INT_MAX, pairs_max = 0;
        int64_t pen_min = INT64_MAX, pen_max = 0;
        for (int r = 0; r < num_ranks; r++) {
            int np = 0;
            for (int b = 0; b < K.num_batches; b++) np += (kernel_batch_y_p(&K, r, b) >= 0);
            if (np < pairs_min) pairs_min = np;
            if (np > pairs_max) pairs_max = np;
            int64_t pc = kernel_region_size(&K.bounds[r]);
            if (pc < pen_min) pen_min = pc;
            if (pc > pen_max) pen_max = pc;
        }
        double mem[6];
        collider_pass_memory(N, M, num_ranks, pen_max, pairs_max, Nb, run->num_models, run->out_double, mem);
        const double *e = tables[0].edges;

        printf("========================================================================\n");
        printf("Collider_MPI: %d model(s), nu = ", run->num_models);
        for (int m = 0; m < run->num_models; m++) {
            char tag[64];
            collider_nu_tag(tag, sizeof(tag), run->nu_re[m], run->nu_im[m]);
            printf("%s%s", m ? ", " : "", tag);
        }
        printf("; Nb = %d (%d pairs), ends = %s\n", Nb, Nb * (Nb + 1) / 2,
               run->ends == COLLIDER_ENDS_CLAMP ? "clamp" : "extrapolate");
        printf("  N = %d, M = %d (padding %.3fx), R = %d = %d x %d (NumZRanks = %d)\n",
               N, M, (double)M / N, num_ranks, zd_cart_size_x, zd_cart_size_z, run->num_z_ranks);
        printf("    y-pairs per rank %d-%d, %d batches; pencils per rank %lld-%lld\n",
               pairs_min, pairs_max, K.num_batches, (long long)pen_min, (long long)pen_max);
        printf("  BoxSize = %g, band [%.4g, %.4g] = [%.3g k_f, %.3g k_Nyq]\n", run->box, e[0], e[Nb],
               e[0] * run->box / (2 * M_PI), e[Nb] * run->box / (M_PI * N));
        printf("  precision %s (build), output sums %s, shells fourier, %d OpenMP thread(s) per rank\n",
               BUILD_PRECISION, run->out_double ? "double" : "single", omp_get_max_threads());
        printf("  memory on the largest rank: shell store %.3g GB, slot lines %.3g GB, q_half %.3g GB,\n"
               "    output legs %.3g GB, output planes %.3g GB (%.3g GB per model), scratch %.3g GB: total %.3g GB\n",
               1e-9 * mem[0], 1e-9 * mem[1], 1e-9 * mem[2], 1e-9 * mem[3], 1e-9 * mem[4],
               1e-9 * mem[4] / run->num_models, 1e-9 * mem[5],
               1e-9 * (mem[0] + mem[1] + mem[2] + mem[3] + mem[4] + mem[5]));
        printf("  in:  %s (Phi_gaussian %s)\n", run->png_dir, png_slice_type_name(run->in_bytes));
        printf("  out: %s (%s)\n", run->out_dir, png_slice_type_name(run->out_bytes));
        for (int m = 0; m < run->num_models; m++) {
            printf("    kernel_%s_y.*  <-  %s\n", run->name[m], run->table[m]);
        }
        for (int w = 0; w < run->num_warn; w++) printf("  %s\n", run->warn[w]);
        printf("========================================================================\n");
        fflush(stdout);
    }

    // ---- every rank's own view of its block and pairs (--layout) ----
    if (show_layout) {
        long long mine[8] = {K.my_bounds.x_start, K.my_bounds.x_end, K.my_bounds.z_start, K.my_bounds.z_end,
                             (long long)K.my_pencils, K.my_num_pairs, -1, -1};
        if (K.my_num_pairs > 0) {
            mine[6] = kernel_batch_y_p(&K, rank, 0);
            mine[7] = kernel_batch_y_p(&K, rank, K.my_num_pairs - 1);
        }
        long long *all = (rank == 0) ? (long long *)malloc(sizeof(mine) * (size_t)num_ranks) : NULL;
        MPI_Gather(mine, 8, MPI_LONG_LONG, all, 8, MPI_LONG_LONG, 0, zd_comm_2d);
        if (rank == 0) {
            for (int r = 0; r < num_ranks; r++) {
                const long long *v = all + 8 * r;
                printf("[layout] rank %d: x [%lld, %lld) z [%lld, %lld) pencils %lld; %lld y-pairs, y_p %lld-%lld\n",
                       r, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
            }
            fflush(stdout);
            free(all);
        }
    }

    // ---- read my y-slices (Kernel_MPI's fix-ups; Nyquist modes zeroed, as ICutils) ----
    const int64_t slice_elems = (int64_t)N * N;
    fftw_complex_t **phi = (fftw_complex_t **)calloc(K.my_num_pairs > 0 ? K.my_num_pairs : 1, sizeof(*phi));
    double sum2 = 0.0;
    for (int b = 0; b < K.my_num_pairs; b++) {
        int y_p = kernel_batch_y_p(&K, rank, b);
        char path[COLLIDER_PATH_MAX + 64];
        snprintf(path, sizeof(path), "%s/Phi_gaussian_y.%d", run->png_dir, y_p);
        phi[b] = (fftw_complex_t *)malloc(sizeof(fftw_complex_t) * (size_t)slice_elems);
        if (phi[b] == NULL) {
            fprintf(stderr, "[Collider_MPI] ERROR: rank %d out of memory for phi\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        int err = kernel_read_slice(path, N, phi[b]);
        if (err != 0) {
            fprintf(stderr, "[Collider_MPI] ERROR: rank %d cannot read %s (%s)\n",
                    rank, path, err == 1 ? "missing" : "wrong size");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (y_p == 0 || y_p == N / 2) kernel_fix_self_conjugate_plane(N, phi[b]);
        kernel_zero_nyquist(N, y_p, phi[b]);
        for (int64_t i = 0; i < slice_elems; i++) {
            sum2 += (double)phi[b][i][0] * phi[b][i][0] + (double)phi[b][i][1] * phi[b][i][1];
        }
    }
    double sum2_all = 0.0;
    int planes_all = 0;
    MPI_Reduce(&sum2, &sum2_all, 1, MPI_DOUBLE, MPI_SUM, 0, zd_comm_2d);
    MPI_Reduce(&K.my_num_pairs, &planes_all, 1, MPI_INT, MPI_SUM, 0, zd_comm_2d);

    if (rank == 0) {
        printf("[Collider_MPI] read %d planes of Phi_gaussian (y = 0 ... %d): sum |phi|^2 = %.17g\n",
               planes_all, N / 2, sum2_all);
        fflush(stdout);
    }

    // ---- the output folder (rank 0 makes it, as the Python's os.makedirs) ----
    int dir_ok = 1;
    if (rank == 0) dir_ok = make_dirs(run->out_dir) == 0;
    MPI_Bcast(&dir_ok, 1, MPI_INT, 0, zd_comm_2d);
    if (!dir_ok) {
        if (rank == 0) fprintf(stderr, "[Collider_MPI] ERROR: cannot make the output folder %s\n", run->out_dir);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // ---- the pass ----
    ColliderBasis basis;
    char msg[MSG_LEN];
    if (collider_basis_init(&basis, tables[0].edges, Nb, run->ends, msg, sizeof(msg)) != 0) {
        if (rank == 0) fprintf(stderr, "[Collider_MPI] ERROR: %s\n", msg);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    ColliderPass P;
    collider_pass_init(&P, &K, zd_comm_2d, &basis, tables, run->num_models, run->box, run->out_double,
                       run->verbose);

    MPI_Barrier(zd_comm_2d);
    const double t0 = MPI_Wtime();
    collider_stage_A(&P, phi);
    for (int b = 0; b < K.my_num_pairs; b++) free(phi[b]);
    free(phi);
    phi = NULL;
    MPI_Barrier(zd_comm_2d);
    const double tA = MPI_Wtime() - t0;
    if (rank == 0) {
        printf("[Collider_MPI] stage A (shells) done in %.3f s\n", tA);
        fflush(stdout);
    }

    collider_stages_BC(&P);
    MPI_Barrier(zd_comm_2d);
    const double tBC = MPI_Wtime() - t0 - tA;
    if (rank == 0) {
        printf("[Collider_MPI] stages B+C (%d pairs) done in %.3f s\n", Nb * (Nb + 1) / 2, tBC);
        fflush(stdout);
    }

    // ---- every rank writes the planes it owns; y = 0 made exactly Hermitian ----
    collider_fix_output(&P);
    for (int m = 0; m < run->num_models; m++) {
        for (int b = 0; b < K.my_num_pairs; b++) {
            const int y_p = kernel_batch_y_p(&K, rank, b);
            char path[COLLIDER_PATH_MAX + COLLIDER_NAME_MAX + 64];
            snprintf(path, sizeof(path), "%s/kernel_%s_y.%d", run->out_dir, run->name[m], y_p);
            if (write_plane(path, N, collider_out_plane(&P, m, b), run->out_double, run->out_bytes) != 0) {
                fprintf(stderr, "[Collider_MPI] ERROR: rank %d cannot write %s\n", rank, path);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
    }
    MPI_Barrier(zd_comm_2d);

    // ---- report: per-stage times (max and mean over ranks), as the Python's report_times ----
    const char *tname[] = {"A weights", "A fill", "A fft2", "A pack", "A exchange", "B lines", "B product",
                           "C pack", "C exchange", "C fft2", "C accumulate"};
    double tloc[11] = {P.t_A_weights, P.t_A_fill, P.t_A_fft2, P.t_A_pack, P.t_A_exchange, P.t_B_lines,
                       P.t_B_product, P.t_C_pack, P.t_C_exchange, P.t_C_fft2, P.t_C_accumulate};
    double tmax[11], tsum[11];
    MPI_Reduce(tloc, tmax, 11, MPI_DOUBLE, MPI_MAX, 0, zd_comm_2d);
    MPI_Reduce(tloc, tsum, 11, MPI_DOUBLE, MPI_SUM, 0, zd_comm_2d);
    double rss = peak_rss_gb(), rss_max = 0.0;
    MPI_Reduce(&rss, &rss_max, 1, MPI_DOUBLE, MPI_MAX, 0, zd_comm_2d);
    if (rank == 0) {
        for (int i = 0; i < 11; i++)
            printf("  %-13s max %8.3f s   mean %8.3f s\n", tname[i], tmax[i], tsum[i] / num_ranks);
        const RunRecord rec = {tA, tBC, tmax[10], MPI_Wtime() - t_start, rss_max, num_ranks,
                               omp_get_max_threads(), param_file};
        for (int m = 0; m < run->num_models; m++) {
            if (write_json(run, m, &rec) != 0) {
                fprintf(stderr, "[Collider_MPI] ERROR: cannot write %s/kernel_%s.json\n", run->out_dir, run->name[m]);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            printf("[Collider_MPI] wrote %s/kernel_%s_y.0 ... y.%d (+ kernel_%s.json)\n", run->out_dir,
                   run->name[m], N / 2, run->name[m]);
        }
        printf("[Collider_MPI] %d model(s): total %.3f s (accumulate, all models: %.3f s), "
               "peak RSS (max rank) %.3f GB\n", run->num_models, rec.total, tmax[10], rss_max);
        fflush(stdout);
    }

    collider_pass_free(&P);
    collider_basis_free(&basis);
    for (int m = 0; m < run->num_models; m++) collider_table_free(&tables[m]);
    free(run);
    kernel_layout_free(&K);
    zd_topology_cleanup();
    MPI_Finalize();
    return 0;
}
