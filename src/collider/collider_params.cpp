// Collider_MPI parameter loading via ParseHeader (see collider_params.h).

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "ParseHeader.hh"
#include "collider_params.h"
#include "collider_table.h"

namespace fs = std::filesystem;

namespace {

// Everything DONT_CARE: missing keys are reported by the caller with its own message.
// NaN / "" mark "not set".
class ColliderParameters : public ParseHeader {
public:
    double box_size = std::nan("");
    double num_z_ranks = std::nan("");
    std::string png_dir = "png_slices";
    int file_float64 = 0;
    double pad_M = std::nan("");
    std::string nu, table, name, out_dir;
    double Nb = std::nan("");
    std::string out_precision = "double";
    std::string shells = "fourier";
    int verbose = 0;
    std::string precision;
    double workers = std::nan("");
    std::string fnl;

    ColliderParameters() {
        installscalar("BoxSize", box_size, DONT_CARE);
        installscalar("NumZRanks", num_z_ranks, DONT_CARE);
        installscalar("ZD_PNG_DIR", png_dir, DONT_CARE);
        installscalar("ZD_PNG_FileFloat64", file_float64, DONT_CARE);
        installscalar("KernelPadM", pad_M, DONT_CARE);
        installscalar("Collider_nu", nu, DONT_CARE);
        installscalar("Collider_Nb", Nb, DONT_CARE);
        installscalar("Collider_table", table, DONT_CARE);
        installscalar("Collider_name", name, DONT_CARE);
        installscalar("Collider_out_dir", out_dir, DONT_CARE);
        installscalar("Collider_out_precision", out_precision, DONT_CARE);
        installscalar("Collider_shells", shells, DONT_CARE);
        installscalar("Collider_verbose", verbose, DONT_CARE);
        installscalar("Collider_precision", precision, DONT_CARE);
        installscalar("Collider_workers", workers, DONT_CARE);
        installscalar("Collider_fNL", fnl, DONT_CARE);
    }
};

struct Fail {
    std::string msg;
};

[[noreturn]] void fail(const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    throw Fail{buf};
}

// A run-file list split at spaces and commas (zpng_io.tokens)
std::vector<std::string> tokens(const std::string &v)
{
    std::vector<std::string> out;
    std::string cur;
    for (char c : v) {
        if (c == ' ' || c == ',' || c == '\t') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// One QSF index: "1.2" (real) or "2.2j" (imaginary), as its file-name tag
std::string nu_tag_of(const std::string &tok)
{
    std::string t = tok;
    bool imag = !t.empty() && (t.back() == 'j' || t.back() == 'J');
    if (imag) t.pop_back();
    char *end = nullptr;
    double v = std::strtod(t.c_str(), &end);
    if (t.empty() || end == t.c_str() || *end != '\0' || !std::isfinite(v)) {
        fail("Collider_nu: cannot read \"%s\" (write a real nu as 1.2, an imaginary one as 2.2j)", tok.c_str());
    }
    char buf[64];
    collider_nu_tag(buf, sizeof(buf), imag ? 0.0 : v, imag ? v : 0.0);
    return buf;
}

// A per-model value (zpng_io.per_nu): one template with {nu}, filled in for every nu, or a
// list of as many entries as there are nus (any number when nu is not set)
std::vector<std::string> per_nu(const std::string &v, const std::vector<std::string> &tags, const char *what)
{
    std::vector<std::string> items = tokens(v);
    if (items.size() == 1 && items[0].find("{nu}") != std::string::npos) {
        if (tags.empty()) fail("%s \"%s\" has {nu} but Collider_nu is not set", what, items[0].c_str());
        std::vector<std::string> out;
        for (const std::string &tag : tags) {
            std::string s = items[0];
            for (size_t p; (p = s.find("{nu}")) != std::string::npos;) s.replace(p, 4, tag);
            out.push_back(s);
        }
        return out;
    }
    if (!tags.empty() && items.size() != tags.size()) {
        fail("%s lists %zu entries for %zu values of Collider_nu", what, items.size(), tags.size());
    }
    return items;
}

void copy_list(const std::vector<std::string> &items, char (*dst)[COLLIDER_PATH_MAX], int *count, const char *what)
{
    if (items.size() > COLLIDER_MAX_MODELS) fail("%s: more than %d models", what, COLLIDER_MAX_MODELS);
    std::set<std::string> seen;
    for (size_t i = 0; i < items.size(); i++) {
        if (items[i].size() >= COLLIDER_PATH_MAX) fail("%s: entry too long", what);
        if (!seen.insert(items[i]).second) fail("%s has repeated entries (\"%s\")", what, items[i].c_str());
        std::snprintf(dst[i], COLLIDER_PATH_MAX, "%s", items[i].c_str());
    }
    *count = (int)items.size();
}

}  // namespace

extern "C" int collider_params_load(const char *path, ColliderParams *cp, char *err, size_t errlen)
{
    if (path == NULL || cp == NULL) return 1;
    std::memset(cp, 0, sizeof(*cp));
    if (err && errlen) err[0] = '\0';

    // HeaderStream exits on an unreadable file; check here so the caller can report it
    FILE *fp = std::fopen(path, "rb");
    if (fp == NULL) {
        if (err) std::snprintf(err, errlen, "cannot read the parameter file %s", path);
        return 1;
    }
    std::fclose(fp);

    try {
        ColliderParameters p;
        HeaderStream hs{fs::path(path)};
        p.ReadHeader(hs);
        hs.Close();

        cp->found_box_size = !std::isnan(p.box_size);
        cp->box_size = cp->found_box_size ? p.box_size : 0.0;
        if (!std::isnan(p.num_z_ranks)) {
            if (p.num_z_ranks != std::floor(p.num_z_ranks)) fail("NumZRanks = %g is not a whole number", p.num_z_ranks);
            cp->num_z_ranks = (int)p.num_z_ranks;
        }
        const std::string dir = p.png_dir.empty() ? std::string("png_slices") : p.png_dir;
        if (dir.size() >= COLLIDER_PATH_MAX || p.out_dir.size() >= COLLIDER_PATH_MAX) fail("a folder name is too long");
        std::snprintf(cp->png_dir, COLLIDER_PATH_MAX, "%s", dir.c_str());
        std::snprintf(cp->out_dir, COLLIDER_PATH_MAX, "%s", p.out_dir.c_str());
        cp->file_float64 = p.file_float64 ? 1 : 0;
        cp->pad_M = std::isnan(p.pad_M) ? -1 : (int)p.pad_M;

        std::vector<std::string> tags;
        for (const std::string &tok : tokens(p.nu)) tags.push_back(nu_tag_of(tok));
        if (tags.size() > COLLIDER_MAX_MODELS) fail("Collider_nu: more than %d models", COLLIDER_MAX_MODELS);
        cp->num_nu = (int)tags.size();
        for (size_t i = 0; i < tags.size(); i++) std::snprintf(cp->nu_tag[i], sizeof(cp->nu_tag[i]), "%s", tags[i].c_str());
        if (!std::isnan(p.Nb)) {
            if (p.Nb != std::floor(p.Nb) || p.Nb < 1) fail("Collider_Nb = %g is not a positive whole number", p.Nb);
            cp->Nb = (int)p.Nb;
        }

        std::vector<std::string> tables;
        if (!p.table.empty()) {
            tables = per_nu(p.table, tags, "Collider_table");
        } else if (!tags.empty() && cp->Nb > 0) {
            for (const std::string &tag : tags) tables.push_back("table_nu" + tag + "_Nb" + std::to_string(cp->Nb) + ".npz");
        }
        copy_list(tables, cp->table, &cp->num_tables, "Collider_table");

        if (!p.name.empty()) {
            std::vector<std::string> names = per_nu(p.name, tags, "Collider_name");
            if (names.size() > COLLIDER_MAX_MODELS) fail("Collider_name: more than %d models", COLLIDER_MAX_MODELS);
            std::set<std::string> seen;
            for (size_t i = 0; i < names.size(); i++) {
                if (names[i].size() >= COLLIDER_NAME_MAX) fail("Collider_name: \"%s\" is too long", names[i].c_str());
                if (!seen.insert(names[i]).second) fail("Collider_name has repeated entries (\"%s\")", names[i].c_str());
                std::snprintf(cp->name[i], COLLIDER_NAME_MAX, "%s", names[i].c_str());
            }
            cp->num_names = (int)names.size();
        }

        if (p.out_precision == "double") cp->out_double = 1;
        else if (p.out_precision == "single") cp->out_double = 0;
        else fail("Collider_out_precision = \"%s\", must be double or single", p.out_precision.c_str());
        if (p.shells.size() >= sizeof(cp->shells) || p.precision.size() >= sizeof(cp->precision)) {
            fail("Collider_shells or Collider_precision value too long");
        }
        std::snprintf(cp->shells, sizeof(cp->shells), "%s", p.shells.c_str());
        std::snprintf(cp->precision, sizeof(cp->precision), "%s", p.precision.c_str());
        if (p.verbose < 0 || p.verbose > 2) fail("Collider_verbose = %d, must be 0, 1 or 2", p.verbose);
        cp->verbose = p.verbose;
        cp->workers = std::isnan(p.workers) ? -1 : (int)p.workers;

        std::vector<std::string> fnls = tokens(p.fnl);
        if (fnls.size() > COLLIDER_MAX_FNL) fail("Collider_fNL: more than %d values", COLLIDER_MAX_FNL);
        for (size_t i = 0; i < fnls.size(); i++) {
            char *end = nullptr;
            double v = std::strtod(fnls[i].c_str(), &end);
            if (end == fnls[i].c_str() || *end != '\0' || !std::isfinite(v) || fnls[i].size() >= sizeof(cp->fnl[0])) {
                fail("Collider_fNL: \"%s\" is not a number", fnls[i].c_str());
            }
            std::snprintf(cp->fnl[i], sizeof(cp->fnl[i]), "%s", fnls[i].c_str());
        }
        cp->num_fnl = (int)fnls.size();
    } catch (const Fail &f) {
        if (err) std::snprintf(err, errlen, "%s: %s", path, f.msg.c_str());
        return 2;
    } catch (...) {
        if (err) std::snprintf(err, errlen, "%s: cannot be parsed", path);
        return 1;
    }
    return 0;
}

extern "C" int collider_params_model_names(const ColliderParams *cp, char (*names)[COLLIDER_NAME_MAX])
{
    if (cp->num_names > 0) {
        for (int i = 0; i < cp->num_names; i++) std::snprintf(names[i], COLLIDER_NAME_MAX, "%s", cp->name[i]);
        return cp->num_names;
    }
    for (int i = 0; i < cp->num_nu; i++) std::snprintf(names[i], COLLIDER_NAME_MAX, "collider_nu%s", cp->nu_tag[i]);
    return cp->num_nu;
}
