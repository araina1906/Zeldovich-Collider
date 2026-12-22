// ====================================================================================
// PNG_Combine: white-noise files from Phi_gaussian and the f_NL kernels, without the
// full Zeldovich_MPI machinery. A streaming replacement for the LOAD_D_FROM_FILE load pass,
// which has since been removed from Zeldovich_MPI; PNG_Combine is now the only writer of these files.
// ====================================================================================
// For every primary y-plane (y = 0 .. N/2) and every mode (x, z) of that plane:
//
//     out = s * phi_G + f_NL * s * K_name,   s = (5/3) / sqrt(P_prim(|k|)),  s = 0 on masked modes
//
// written to {out_dir}/phi_<name>_fNL<f>_divided_y.<y>. This is the same arithmetic, mask and
// primordial spline as the former load pass (LOAD_D_FROM_FILE in generation/ZD_MPI_generation.c,
// now removed; see the comments marked "same as the load pass"). Before it was removed, the two
// gave bit-identical files at N=256 (local/equil/orthoCMB, f_NL = 100 and -2.5). The mask is
// still the generator's zeroed_mode in ZD_MPI_generation.c, so keep the two in step.
// Planes are independent: no FFTs, no exchange.
//
// Usage:
//   mpiexec -n R PNG_Combine param.par --set local:10,-10,30,-30 --set equil:150,-150 [--set ...]
//                            [--out-dir DIR] [--overwrite]
//   mpiexec -n R PNG_Combine param.par [--out-dir DIR] [--overwrite] [--no-load-dirs]
// Without --set the sets come from the run file's collider keys (src/collider/collider_params.h):
// every model (Collider_name, or collider_nu<tag> for every Collider_nu) times every value of
// Collider_fNL, e.g. Collider_nu = "1.2 2.2j", Collider_fNL = "500" gives
// --set collider_nu1.2:500 --set collider_nu2.2j:500. With --set, the run file's models are not used.
// <name> in --set <name>:<f_NL>[,...] is any kernel in ZD_PNG_DIR: Kernel_MPI's local, equil, orthoCMB
// and orthoLSS, or another kernel pass's output, e.g. collider_nu1.2 from the collider pass
// (Collider_MPI). The arithmetic does not depend on the shape.
// Inputs ({ZD_PNG_DIR}): Phi_gaussian_y.<y> and kernel_<name>_y.<y> for every name in --set,
// float32 or float64. Outputs: float32, or float64 with ZD_PNG_FileFloat64 = 1. Output directory
// defaults to ZD_PNG_DIR. Existing output files are never overwritten unless --overwrite is given:
// every rank checks its planes first and the run aborts before writing anything.
// Load folders: with ZD_white_noise_name set (collider runs), every set with f_NL != 0 also gets a
// folder load-<name>-fNL<f>/ whose <ZD_PNG_DIR>/<ZD_white_noise_name>_y.<y> link to the set, so one
// run file drives every load pass (`cd load-<name>-fNL<f> && Zeldovich_MPI ../run.par`); see
// plan_load_dirs below. --no-load-dirs skips them.
// ====================================================================================

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <unistd.h>

#include "ParseHeader.hh"
#include "collider_params.h"   // the run file's collider models (src/collider), when no --set
#include "png_slice_io.h"
#include "zeldovich_wrapper.h"

namespace fs = std::filesystem;

#define FAIL(...) do { fprintf(stderr, "[PNG_Combine] ERROR: " __VA_ARGS__); fflush(stderr); \
                       MPI_Abort(MPI_COMM_WORLD, 1); } while (0)

struct OutputSet {
    std::string kernel;   // <name>: input kernel_<name>_y.<y>
    double f_NL;
    std::string name;     // phi_<name>_fNL<f>_divided
};

// A kernel name becomes part of file names, so allow only letters, digits and _ . + -
static bool valid_kernel_name(const std::string &s)
{
    if (s.empty()) return false;
    for (char c : s) {
        if (!(std::isalnum((unsigned char)c) || c == '_' || c == '.' || c == '+' || c == '-')) return false;
    }
    return true;
}

// One --set spec, <name>:<f_NL>[,<f_NL>...], appended to sets (an output name only once). `what`
// says where it came from, for the error message.
static void add_sets(const std::string &spec, std::vector<OutputSet> &sets, const char *what)
{
    size_t colon = spec.find(':');
    std::string kname = (colon == std::string::npos) ? std::string() : spec.substr(0, colon);
    if (!valid_kernel_name(kname)) {
        FAIL("%s %s: expected <name>:<f_NL>[,<f_NL>...], with kernel_<name>_y.<y> in ZD_PNG_DIR "
             "(e.g. local, equil, orthoCMB, orthoLSS, collider_nu1.2; letters, digits and _ . + - only)\n",
             what, spec.c_str());
    }
    std::string list = spec.substr(colon + 1);
    size_t pos = 0;
    while (pos <= list.size()) {
        size_t comma = list.find(',', pos);
        std::string tok = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        char *end = NULL;
        errno = 0;
        double f = strtod(tok.c_str(), &end);
        if (tok.empty() || *end != '\0' || errno != 0 || !std::isfinite(f)) {
            FAIL("%s %s: '%s' is not a number\n", what, spec.c_str(), tok.c_str());
        }
        char fstr[64];
        png_format_fnl(fstr, sizeof(fstr), f);
        std::string name = "phi_" + kname + "_fNL" + fstr + "_divided";
        bool dup = false;
        for (auto &o : sets) dup |= (o.name == name);
        if (!dup) sets.push_back({kname, f, name});
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
}

// The sets of the run file (no --set given): rank 0 reads the collider keys and makes one spec per
// model, <name>:<every Collider_fNL>; every rank gets them. Empty if the file names no models or
// no Collider_fNL (the caller says so).
static std::vector<std::string> run_file_specs(const char *param_file, int rank, std::string &why)
{
    std::string joined;   // specs separated by '\n'
    if (rank == 0) {
        static ColliderParams cp;
        char err[1100];
        if (collider_params_load(param_file, &cp, err, sizeof(err)) != 0) {
            why = err;
        } else {
            static char names[COLLIDER_MAX_MODELS][COLLIDER_NAME_MAX];
            int nm = collider_params_model_names(&cp, names);
            if (nm == 0) why = "it names no models (Collider_nu or Collider_name)";
            else if (cp.num_fnl == 0) why = "it has no Collider_fNL";
            else {
                for (int m = 0; m < nm; m++) {
                    joined += std::string(names[m]) + ":";
                    for (int f = 0; f < cp.num_fnl; f++) joined += std::string(f ? "," : "") + cp.fnl[f];
                    joined += "\n";
                }
            }
        }
        if (joined.empty()) joined = "!" + why;   // rank 0's reason, for every rank's message
    }
    uint64_t len = joined.size();
    MPI_Bcast(&len, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    joined.resize(len);
    MPI_Bcast(&joined[0], (int)len, MPI_CHAR, 0, MPI_COMM_WORLD);
    std::vector<std::string> specs;
    if (!joined.empty() && joined[0] == '!') {
        why = joined.substr(1);
        return specs;
    }
    size_t pos = 0;
    while (pos < joined.size()) {
        size_t nl = joined.find('\n', pos);
        specs.push_back(joined.substr(pos, nl - pos));
        pos = nl + 1;
    }
    return specs;
}

// Same as the driver: rank 0 reads the parameter header, every rank gets the bytes.
static ParametersHandle load_params(const char *param_file, int rank)
{
    std::vector<char> bytes;
    uint64_t len = 0;
    if (rank == 0) {
        HeaderStream hs{fs::path(param_file)};
        hs.ReadHeader();
        if (hs.buffer != NULL && hs.bufferlength >= 2 && hs.bufferlength <= (size_t)INT_MAX) {
            bytes.assign(hs.buffer, hs.buffer + hs.bufferlength);
            len = hs.bufferlength;
        }
    }
    MPI_Bcast(&len, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if (len < 2) FAIL("cannot read parameter file %s\n", param_file);
    if (rank != 0) bytes.resize(len);
    MPI_Bcast(bytes.data(), (int)len, MPI_CHAR, 0, MPI_COMM_WORLD);
    ParametersHandle p = zeldovich_params_create_from_buffer(bytes.data(), bytes.size(), param_file);
    if (p == NULL) FAIL("cannot parse parameter file %s\n", param_file);
    return p;
}

// Same as the driver (zeldovich_mpi_driver.cpp, "Primordial power spectrum"): rank 0 reads the
// file, every rank builds the spline from the broadcast arrays with the box-only normalization.
static PowerSpectrumHandle load_primordial(ParametersHandle params, int rank)
{
    const char *fn = zeldovich_params_get_Pk_primordial_filename(params);
    std::string path = (fn != NULL && fn[0] != '\0') ? fn : "class_pk_primordial_dimensional.dat";
    std::vector<double> k, P;
    uint64_t n = 0;
    if (rank == 0) {
        if (zeldovich_pk_load_text_file_vectors(path.c_str(), params, k, P) == 0 && !k.empty()) n = k.size();
    }
    MPI_Bcast(&n, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if (n == 0) FAIL("cannot read the primordial power spectrum %s (ZD_Pk_primordial_filename)\n", path.c_str());
    if (rank != 0) { k.resize(n); P.resize(n); }
    MPI_Bcast(k.data(), (int)n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(P.data(), (int)n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    PowerSpectrumHandle ps = zeldovich_ps_create((int)n, params);
    if (ps == NULL || zeldovich_ps_init_primordial_from_raw_pk(ps, k.data(), P.data(), (size_t)n, params) != 0) {
        FAIL("cannot build the primordial power spectrum from %s\n", path.c_str());
    }
    if (rank == 0) printf("  primordial P(k): %s (%llu points)\n", path.c_str(), (unsigned long long)n);
    return ps;
}

// ---------------- load folders (collider runs; ZD_white_noise_name) ----------------
// The load pass (LOAD_WHITE_NOISE_FROM_FILE) reads ONE set, <ZD_PNG_DIR>/<ZD_white_noise_name>_y.<y>
// when every ZD_f_NL_<shape> is 0, with a relative ZD_PNG_DIR taken from the folder it runs in. So
// several sets can share one run file: each set with f_NL != 0 gets a folder load-<name>-fNL<f>/ (in
// the folder PNG_Combine runs from) holding N/2 + 1 relative links
//     load-<name>-fNL<f>/<ZD_PNG_DIR>/<ZD_white_noise_name>_y.<y>  ->  <out_dir>/phi_<name>_fNL<f>_divided_y.<y>
// and `cd load-<name>-fNL<f> && Zeldovich_MPI ../run.par` loads that set and writes its particles there.
// Rank 0 checks the folders before any plane is computed (a link pointing elsewhere, or a file in its
// place, stops the run; a link already pointing at the right file is kept) and makes them after every
// set is written. Not made with --no-load-dirs, when ZD_white_noise_name is unset (the load pass then
// picks phi_<shape>_fNL<f>_divided from ZD_f_NL_<shape>), or when the run file would make every pass
// read the same file (the reason is printed).
struct LoadDir {
    std::string dir;                    // load-<name>-fNL<f>
    std::string set;                    // phi_<name>_fNL<f>_divided
    fs::path link_dir;                  // dir/<ZD_PNG_DIR>
    std::vector<fs::path> links;        // link_dir/<ZD_white_noise_name>_y.<y>
    std::vector<fs::path> targets;      // relative to link_dir, as stored in the links
    std::vector<bool> present;          // link already there and pointing at the right file
};

// The load folders this run would make (rank 0). Empty, with `why` set, if the run file does not ask
// for them (why empty: ZD_white_noise_name unset, nothing to say). Conflicts are counted in `conflicts`,
// the first one described in `first_conflict`.
static std::vector<LoadDir> plan_load_dirs(ParametersHandle params, const std::vector<OutputSet> &sets,
                                           const std::string &png_dir, const std::string &out_dir, int nplanes,
                                           std::string &why, long long &conflicts, std::string &first_conflict)
{
    std::vector<LoadDir> dirs;
    conflicts = 0;
    const char *wn = zeldovich_params_get_white_noise_name(params);
    if (wn == NULL || wn[0] == '\0') return dirs;
    const std::string name = wn;
    if (name.find('/') != std::string::npos) {
        why = "ZD_white_noise_name = \"" + name + "\" is a path; give a plain name (e.g. \"white_noise\")";
        return dirs;
    }
    const fs::path pdir = fs::path(png_dir).lexically_normal();
    if (pdir.is_absolute() || (!pdir.empty() && *pdir.begin() == "..")) {
        why = "ZD_PNG_DIR = \"" + png_dir + "\" is outside the folder the load pass runs in, so every pass "
              "would read the same file; give a relative path such as \"png_slices\"";
        return dirs;
    }
    static const char *shapes[4] = {"local", "equil", "orthoCMB", "orthoLSS"};
    for (int i = 0; i < 4; i++) {
        if (zeldovich_params_get_f_NL_shape(params, i) != 0.0) {
            why = std::string("ZD_f_NL_") + shapes[i] + " is nonzero, so the load pass would read "
                  "phi_" + shapes[i] + "_fNL<f>_divided, not ZD_white_noise_name; set every ZD_f_NL_<shape> to 0";
            return dirs;
        }
    }
    for (const OutputSet &o : sets) {
        if (o.f_NL == 0.0) continue;                          // its load pass would repeat the dump
        char fstr[64];
        png_format_fnl(fstr, sizeof(fstr), o.f_NL);
        LoadDir d;
        d.dir = "load-" + o.kernel + "-fNL" + fstr;
        d.set = o.name;
        d.link_dir = (fs::path(d.dir) / pdir).lexically_normal();
        const fs::path abs_link_dir = fs::absolute(d.link_dir).lexically_normal();
        for (int y = 0; y < nplanes; y++) {
            const std::string ys = "_y." + std::to_string(y);
            const fs::path link = d.link_dir / (name + ys);
            const fs::path abs_target = fs::absolute(fs::path(out_dir) / (o.name + ys)).lexically_normal();
            const fs::path rel = abs_target.lexically_relative(abs_link_dir);
            bool ok = false;
            std::error_code ec;
            fs::file_status st = fs::symlink_status(link, ec);
            if (!ec && fs::exists(st)) {
                if (fs::is_symlink(st)) {
                    fs::path to = fs::read_symlink(link, ec);
                    fs::path abs_to = to.is_absolute() ? to : abs_link_dir / to;
                    std::error_code e1;
                    ok = !ec && (abs_to.lexically_normal() == abs_target
                                 || (fs::exists(abs_to, e1) && fs::exists(abs_target, e1) && fs::equivalent(abs_to, abs_target, e1)));
                    if (!ok && !conflicts++) first_conflict = link.string() + " points at " + to.string() + ", not " + rel.string();
                } else {
                    if (!conflicts++) first_conflict = link.string() + " exists and is not a link";
                }
            }
            d.links.push_back(link);
            d.targets.push_back(rel);
            d.present.push_back(ok);
        }
        dirs.push_back(d);
    }
    return dirs;
}

// Make the folders and the missing links (rank 0, after every set is written).
static void make_load_dirs(const std::vector<LoadDir> &dirs)
{
    for (const LoadDir &d : dirs) {
        std::error_code ec;
        fs::create_directories(d.link_dir, ec);
        if (ec) FAIL("cannot create %s: %s\n", d.link_dir.c_str(), ec.message().c_str());
        for (size_t y = 0; y < d.links.size(); y++) {
            if (d.present[y]) continue;
            fs::create_symlink(d.targets[y], d.links[y], ec);
            if (ec) FAIL("cannot link %s -> %s: %s\n", d.links[y].c_str(), d.targets[y].c_str(), ec.message().c_str());
        }
    }
}

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    const double t_start = MPI_Wtime();

    // ---------------- arguments ----------------
    const char *param_file = NULL;
    std::string out_dir_arg;
    bool overwrite = false;
    bool load_dirs_wanted = true;
    std::vector<OutputSet> sets;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--overwrite") {
            overwrite = true;
        } else if (a == "--no-load-dirs") {
            load_dirs_wanted = false;
        } else if (a == "--out-dir" && i + 1 < argc) {
            out_dir_arg = argv[++i];
        } else if (a == "--set" && i + 1 < argc) {
            add_sets(argv[++i], sets, "--set");
        } else if (a[0] != '-' && param_file == NULL) {
            param_file = argv[i];
        } else {
            FAIL("unknown argument %s\n", a.c_str());
        }
    }
    if (param_file == NULL) FAIL("usage: PNG_Combine param.par [--set <name>:<f_NL>[,...] ...] [--out-dir DIR] [--overwrite] [--no-load-dirs]\n");
    const bool sets_from_run_file = sets.empty();
    if (sets_from_run_file) {
        std::string why;
        for (const std::string &spec : run_file_specs(param_file, rank, why)) add_sets(spec, sets, "run file:");
        if (sets.empty()) {
            FAIL("no --set given, and no sets in %s: %s. Give --set <name>:<f_NL>[,...], or set Collider_nu "
                 "(or Collider_name) and Collider_fNL in the run file\n", param_file, why.c_str());
        }
    }

    // ---------------- parameters (same keys as the load pass, now removed) ----------------
    ParametersHandle params = load_params(param_file, rank);
    const int N = (int)zeldovich_params_get_ppd(params);
    const int Nhalf = N / 2;
    const double fundamental = zeldovich_params_get_fundamental(params);
    const double k_cutoff = zeldovich_params_get_k_cutoff(params);
    const int CornerModes = zeldovich_params_get_CornerModes(params);
    const double k2_cutoff = ((double)Nhalf * (double)Nhalf) / (k_cutoff * k_cutoff);   // same as the load pass (removed) and the generator
    const int out_bytes = zeldovich_params_get_png_file_bytes(params);
    const char *png_dir_p = zeldovich_params_get_png_dir(params);
    const std::string in_dir = (png_dir_p != NULL && png_dir_p[0] != '\0') ? png_dir_p : "png_slices";
    const std::string out_dir = out_dir_arg.empty() ? in_dir : out_dir_arg;
    if (N <= 0 || N % 2 != 0) FAIL("N = %d from the parameter file must be positive and even\n", N);
    PowerSpectrumHandle ps_prim = load_primordial(params, rank);

    std::vector<std::string> kernels;   // distinct kernel names, in the order first given
    for (auto &o : sets) {
        bool seen = false;
        for (auto &k : kernels) seen |= (k == o.kernel);
        if (!seen) kernels.push_back(o.kernel);
    }
    const int nplanes = Nhalf + 1;
    const size_t nvals = (size_t)N * (size_t)N;

    if (rank == 0) {
        printf("========================================================================\n");
        printf("PNG_Combine: N=%d  BoxSize=%g  ranks=%d  OMP threads/rank=%d\n", N,
               zeldovich_params_get_boxsize(params), nranks, omp_get_max_threads());
        printf("  k_cutoff=%g (k2_cutoff=%.1f)  CornerModes=%d  output type %s\n", k_cutoff, k2_cutoff,
               CornerModes, png_slice_type_name(out_bytes));
        printf("  in:  %s\n  out: %s%s\n", in_dir.c_str(), out_dir.c_str(), overwrite ? "  (--overwrite)" : "");
        printf("  sets from %s\n", sets_from_run_file ? "the run file (Collider_nu / Collider_name x Collider_fNL)" : "--set");
        for (auto &o : sets) printf("  set: %s  (kernel %s, f_NL = %.17g)\n", o.name.c_str(), o.kernel.c_str(), o.f_NL);
        printf("========================================================================\n");
        fflush(stdout);
        std::error_code ec;
        fs::create_directories(out_dir, ec);
        if (ec) FAIL("cannot create %s: %s\n", out_dir.c_str(), ec.message().c_str());
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // ---------------- planes of this rank; check inputs and outputs before writing ----------------
    std::vector<int> my_planes;
    for (int y = rank; y < nplanes; y += nranks) my_planes.push_back(y);
    auto path_of = [](const std::string &dir, const std::string &stem, int y) {
        return dir + "/" + stem + "_y." + std::to_string(y);
    };
    long long bad_inputs = 0, existing = 0;
    std::string first_bad, first_existing;
    for (int y : my_planes) {
        std::vector<std::string> ins = {path_of(in_dir, "Phi_gaussian", y)};
        for (auto &k : kernels) ins.push_back(path_of(in_dir, "kernel_" + k, y));
        for (auto &p : ins) {
            int fmt = png_slice_format(p.c_str(), nvals);
            if (fmt != PNG_SLICE_F32 && fmt != PNG_SLICE_F64) { if (!bad_inputs++) first_bad = p; }
        }
        for (auto &o : sets) {
            std::string p = path_of(out_dir, o.name, y);
            if (access(p.c_str(), F_OK) == 0) { if (!existing++) first_existing = p; }
        }
    }
    long long tot_bad = 0, tot_existing = 0;
    MPI_Allreduce(&bad_inputs, &tot_bad, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&existing, &tot_existing, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (tot_bad > 0) {
        if (bad_inputs) fprintf(stderr, "[PNG_Combine] rank %d: missing or wrong-size input, e.g. %s\n", rank, first_bad.c_str());
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 0) FAIL("%lld input files missing or not N*N complex float32/float64 (N=%d)\n", tot_bad, N);
        MPI_Barrier(MPI_COMM_WORLD);
    }
    if (tot_existing > 0 && !overwrite) {
        if (existing) fprintf(stderr, "[PNG_Combine] rank %d: output exists, e.g. %s\n", rank, first_existing.c_str());
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 0) FAIL("%lld output files already exist; nothing was written (use --overwrite to replace them)\n", tot_existing);
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // ---------------- load folders: check now, make them once every set is written ----------------
    std::vector<LoadDir> load_dirs;
    long long load_conflicts = 0;
    if (rank == 0 && load_dirs_wanted) {
        std::string why, first_conflict;
        load_dirs = plan_load_dirs(params, sets, in_dir, out_dir, nplanes, why, load_conflicts, first_conflict);
        if (load_conflicts > 0) {
            fprintf(stderr, "[PNG_Combine] load folder conflict, e.g. %s\n", first_conflict.c_str());
        } else if (!why.empty()) {
            printf("[PNG_Combine] load folders not made: %s\n", why.c_str());
        } else if (!load_dirs.empty()) {
            printf("[PNG_Combine] load folders (made after the sets are written):");
            for (auto &d : load_dirs) printf(" %s", d.dir.c_str());
            printf("\n");
        }
        fflush(stdout);
    }
    MPI_Bcast(&load_conflicts, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
    if (load_conflicts > 0) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank == 0) FAIL("%lld load-folder links point elsewhere or are not links; nothing was written (remove those "
                            "load-* folders first, or give --no-load-dirs)\n", load_conflicts);
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // ---------------- combine ----------------
    std::vector<double> phi(2 * nvals), s(nvals), phiGs(2 * nvals), K(2 * nvals), out(2 * nvals);
    double t_read = 0, t_comp = 0, t_write = 0;
    long long bytes_read = 0, bytes_written = 0;
    int done = 0;
    for (int y : my_planes) {
        double t0 = MPI_Wtime();
        std::string pphi = path_of(in_dir, "Phi_gaussian", y);
        int err = png_slice_read_double(pphi.c_str(), nvals, phi.data());
        if (err != 0) FAIL("rank %d: cannot read %s (error %d)\n", rank, pphi.c_str(), err);
        bytes_read += (long long)nvals * 2 * png_slice_format(pphi.c_str(), nvals);
        double t1 = MPI_Wtime();
        t_read += t1 - t0;

        // s and phi_G * s for this plane: same as the load pass (removed; it lived in the
        // ZD_MPI_generation.c z-loop). The k indices and zeroed_mode mask are still the
        // generator's. s = 0 on masked modes (phi^2 has power outside the k_cutoff sphere)
        // and where P_primordial <= 0.
        const int ky = (y > Nhalf) ? y - N : y;
        const int abs_ky = (ky < 0) ? -ky : ky;
        #pragma omp parallel for schedule(static)
        for (int z = 0; z < N; z++) {
            const int kz = (z > Nhalf) ? z - N : z;
            const int abs_kz = (kz < 0) ? -kz : kz;
            for (int x = 0; x < N; x++) {
                const int kx = (x > Nhalf) ? x - N : x;
                const int abs_kx = (kx < 0) ? -kx : kx;
                const int k2_int = kx * kx + ky * ky + kz * kz;
                const double k2 = (double)k2_int;
                const int is_nyquist = (abs_kx == Nhalf || abs_ky == Nhalf || abs_kz == Nhalf);
                const int zeroed_mode = (k2 == 0.0) || is_nyquist || (!CornerModes && (double)k2_int >= k2_cutoff);
                double sv = 0.0;
                if (!zeroed_mode) {
                    double k2_phys = k2 * fundamental * fundamental;
                    double kmag = sqrt(k2_phys);
                    double P_primordial = zeldovich_ps_power(ps_prim, kmag);
                    if (P_primordial > 0.0) sv = (5.0 / 3.0) / sqrt(P_primordial);
                }
                const size_t i = (size_t)z * (size_t)N + (size_t)x;
                s[i] = sv;
                phiGs[2 * i]     = phi[2 * i] * sv;
                phiGs[2 * i + 1] = phi[2 * i + 1] * sv;
            }
        }
        double t2 = MPI_Wtime();
        t_comp += t2 - t1;

        for (auto &kn : kernels) {
            double t3 = MPI_Wtime();
            std::string pk = path_of(in_dir, "kernel_" + kn, y);
            err = png_slice_read_double(pk.c_str(), nvals, K.data());
            if (err != 0) FAIL("rank %d: cannot read %s (error %d)\n", rank, pk.c_str(), err);
            bytes_read += (long long)nvals * 2 * png_slice_format(pk.c_str(), nvals);
            double t4 = MPI_Wtime();
            t_read += t4 - t3;
            for (auto &o : sets) {
                if (o.kernel != kn) continue;
                double t5 = MPI_Wtime();
                const double f_NL = o.f_NL;
                // same as the load pass (removed): divided = phiG_scaled + (f_NL * s) * kernel
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < nvals; i++) {
                    double fs = f_NL * s[i];
                    out[2 * i]     = phiGs[2 * i]     + fs * K[2 * i];
                    out[2 * i + 1] = phiGs[2 * i + 1] + fs * K[2 * i + 1];
                }
                double t6 = MPI_Wtime();
                t_comp += t6 - t5;
                std::string po = path_of(out_dir, o.name, y);
                if (!overwrite && access(po.c_str(), F_OK) == 0) FAIL("rank %d: %s appeared during the run\n", rank, po.c_str());
                err = png_slice_write_double(po.c_str(), nvals, out.data(), out_bytes);
                if (err != 0) FAIL("rank %d: cannot write %s (error %d)\n", rank, po.c_str(), err);
                bytes_written += (long long)nvals * 2 * out_bytes;
                t_write += MPI_Wtime() - t6;
            }
        }
        done++;
        if (rank == 0 && (done == 1 || done % (((int)my_planes.size() + 9) / 10 > 0 ? ((int)my_planes.size() + 9) / 10 : 1) == 0)) {
            printf("[PNG_Combine] rank 0: %d/%zu planes, %.1f s\n", done, my_planes.size(), MPI_Wtime() - t_start);
            fflush(stdout);
        }
    }

    // ---------------- summary ----------------
    double tmax[3] = {t_read, t_comp, t_write}, tm[3];
    MPI_Reduce(tmax, tm, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    long long b[2] = {bytes_read, bytes_written}, bt[2];
    MPI_Reduce(b, bt, 2, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    const double t_total = MPI_Wtime() - t_start;
    if (rank == 0) {
        printf("[PNG_Combine] %zu set(s) x %d planes written; total %.1f s (max over ranks: read %.1f s, "
               "compute %.1f s, write %.1f s)\n", sets.size(), nplanes, t_total, tm[0], tm[1], tm[2]);
        printf("[PNG_Combine] read %.3f TB, wrote %.3f TB, %.1f GB/s overall\n", bt[0] / 1e12, bt[1] / 1e12,
               (bt[0] + bt[1]) / 1e9 / t_total);
        if (!load_dirs.empty()) {
            make_load_dirs(load_dirs);
            std::string list;
            for (auto &d : load_dirs) {
                int have = 0;
                for (bool b : d.present) have += b;
                printf("[PNG_Combine] %s/: %d links made, %d already there -> %s\n", d.dir.c_str(),
                       (int)d.links.size() - have, have, d.set.c_str());
                list += " " + d.dir;
            }
            const int nz = abacus_params_get_NumZRanks(params);
            const std::string par_rel = fs::path(param_file).is_absolute() ? std::string(param_file)
                                                                           : "../" + std::string(param_file);
            // Zeldovich_MPI takes any multiple of NumZRanks up to N/2 + 1: suggest this run's count if it is one
            const int nranks_load = (nz > 0 && nranks % nz == 0 && nranks <= nplanes) ? nranks : std::max(nz, 1);
            printf("[PNG_Combine] run every load pass (from here; BL = your load build, -n: any multiple of NumZRanks = %d, up to %d):\n"
                   "  for d in%s; do (cd $d && mpirun -n %d $BL/src/Zeldovich_MPI %s > load.out 2> load.err) || break; done\n",
                   nz, nplanes, list.c_str(), nranks_load, par_rel.c_str());
        }
        fflush(stdout);
    }
    zeldovich_ps_destroy(ps_prim);
    zeldovich_params_destroy(params);
    MPI_Finalize();
    return 0;
}
