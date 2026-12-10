// Kernel_MPI parameter loading via ParseHeader (see kernel_params.h).

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>

#include "ParseHeader.hh"
#include "kernel_params.h"

namespace fs = std::filesystem;

namespace {

// Everything is DONT_CARE: a missing key is reported through the found_* flags so Kernel_MPI can
// MPI_Abort with its own message, instead of ParseHeader calling exit() on rank 0 only.
// NaN marks "not set".
class KernelParameters : public ParseHeader {
public:
    double box_size = std::nan("");
    double num_z_ranks = std::nan("");
    double fnl[FNL_COUNT];          // ZD_f_NL_<fnl_type_name(i)>
    std::string fnl_key[FNL_COUNT]; // the key names (kept alive for the parser)
    double pad_M = std::nan("");
    std::string png_dir = "png_slices";
    int file_float64 = 0;
    double n_s = std::nan("");
    int powerspec_k = 0;

    KernelParameters() {
        installscalar("BoxSize", box_size, DONT_CARE);
        installscalar("NumZRanks", num_z_ranks, DONT_CARE);
        // One ZD_f_NL_<shape> key per f_NL type, named by fnl_type_name (kernel_terms.c), so the
        // keys, the output file names and the shape list cannot drift apart.
        for (int i = 0; i < FNL_COUNT; i++) {
            fnl[i] = std::nan("");
            fnl_key[i] = std::string("ZD_f_NL_") + fnl_type_name((FnlType)i);
            installscalar(fnl_key[i], fnl[i], DONT_CARE);
        }
        installscalar("KernelPadM", pad_M, DONT_CARE);
        installscalar("ZD_PNG_DIR", png_dir, DONT_CARE);
        installscalar("ZD_PNG_FileFloat64", file_float64, DONT_CARE);
        installscalar("ZD_n_s", n_s, DONT_CARE);
        installscalar("KernelPowerSpecK", powerspec_k, DONT_CARE);
    }
};

void set(double v, double *dst, int *found)
{
    *found = !std::isnan(v);
    *dst = *found ? v : 0.0;
}

}  // namespace

extern "C" int kernel_params_load(const char *path, KernelParams *kp)
{
    if (path == NULL || kp == NULL) return 1;
    std::memset(kp, 0, sizeof(*kp));

    // HeaderStream exits on an unreadable file; check here so the caller can report it.
    FILE *fp = std::fopen(path, "rb");
    if (fp == NULL) return 1;
    std::fclose(fp);

    try {
        KernelParameters p;
        HeaderStream hs{fs::path(path)};
        p.ReadHeader(hs);
        hs.Close();

        set(p.box_size, &kp->box_size, &kp->found_box_size);
        set(p.num_z_ranks, &kp->num_z_ranks, &kp->found_num_z_ranks);
        set(p.n_s, &kp->n_s, &kp->found_n_s);
        kp->powerspec_k = p.powerspec_k ? 1 : 0;
        for (int i = 0; i < FNL_COUNT; i++) set(p.fnl[i], &kp->fnl[i], &kp->found_fnl[i]);
        set(p.pad_M, &kp->pad_M, &kp->found_pad_M);
        if (!kp->found_pad_M) kp->pad_M = -1.0;
        kp->file_float64 = p.file_float64 ? 1 : 0;

        const std::string dir = p.png_dir.empty() ? std::string("png_slices") : p.png_dir;
        if (dir.size() >= sizeof(kp->png_dir)) return 1;
        std::snprintf(kp->png_dir, sizeof(kp->png_dir), "%s", dir.c_str());
    } catch (...) {
        return 1;
    }
    return 0;
}
