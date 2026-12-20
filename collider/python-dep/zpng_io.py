"""
Slice files, Hermitian helpers and the parameter file, in Zeldovich-PNG's formats.

Copied from Charlie Bramlage's Zeldovich-PNG (branch my-edits-on-meson):

    slice files          src/utils/png_slice_io.{c,h}
    self-conjugate fix   src/kernel/kernel_io.c (kernel_fix_self_conjugate_plane)
    parameter keys       src/kernel/kernel_params.cpp

Slice file: one file per y = 0 ... N/2, holding an N x N complex plane as interleaved (re, im),
x fastest then z, so element (x, z) is at index z*N + x. No header. float32 (N*N*8 bytes) and
float64 (N*N*16 bytes) are told apart by the file size. Planes y > N/2 follow from Hermitian
symmetry phi(-k) = phi(k)*. In memory a plane is an (N, N) complex array indexed [z, x], which is
the file's byte order.

Fourier convention (Zeldovich-MPI): unnormalised backward transform, phi(x) = sum_k phi_k e^{+ikx},
so phi_k = fftn(phi_x) / N^3 for a real field phi_x on an N^3 grid indexed [x, y, z].
"""


import os

import numpy as np


F32, F64 = 4, 8                       # bytes per real number in a slice file


# --------------------------------------------------------------------------------------------
# Slice files
# --------------------------------------------------------------------------------------------

def phi_path(folder, y):
    return os.path.join(folder, f"Phi_gaussian_y.{y}")


def kernel_path(folder, name, y):
    return os.path.join(folder, f"kernel_{name}_y.{y}")


def detect_slice(path):

    """(N, bytes_per_real) of a slice file from its size alone: N*N*8 bytes is float32, N*N*16
    float64. Raises if the file is missing or its size fits neither."""

    size = os.path.getsize(path)
    for b in (F32, F64):
        per = 2 * b
        if size % per == 0:
            n = int(round(np.sqrt(size // per)))
            if n > 0 and n * n * per == size:
                return n, b
    raise ValueError(f"{path}: {size} bytes is not N*N complex float32 or float64 for any N")


def slice_format(path, N):

    """Bytes per real number of the slice file at path, for a known N."""

    size = os.path.getsize(path)
    for b in (F32, F64):
        if size == N * N * 2 * b:
            return b
    raise ValueError(f"{path}: {size} bytes is not an {N}x{N} complex float32 ({N * N * 8}) "
                     f"or float64 ({N * N * 16}) slice")


def read_slice(path, N, dtype=np.complex128):

    """Read an N x N slice (either precision) as an (N, N) array indexed [z, x]."""

    b = slice_format(path, N)
    data = np.fromfile(path, dtype=np.complex64 if b == F32 else np.complex128)
    return data.reshape(N, N).astype(dtype, copy=False)


def write_slice(path, plane, float64=False):

    """Write an (N, N) plane indexed [z, x] as float32 (default) or float64. Written to a temporary
    file and renamed, so an interrupted run never leaves a half-written slice."""

    plane = np.ascontiguousarray(plane, dtype=np.complex128 if float64 else np.complex64)
    if plane.ndim != 2 or plane.shape[0] != plane.shape[1]:
        raise ValueError(f"expected a square plane, got shape {plane.shape}")
    tmp = f"{path}.tmp.{os.getpid()}"
    plane.tofile(tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------
# Hermitian helpers
# --------------------------------------------------------------------------------------------

def _neg(N):
    return (-np.arange(N)) % N            # index of -k for every k


def mirror_plane(P):

    """Plane N - y from plane y: phi(x, N - y, z) = conj(phi(-x, y, -z)). P is [z, x]."""

    m = _neg(P.shape[0])
    return np.conj(P[np.ix_(m, m)])


def fix_self_conjugate(P):

    """Make plane y = 0 or y = N/2 Hermitian within itself, in place (kernel_fix_self_conjugate_plane):
    rows z > N/2 are overwritten by the conjugate mirror of rows z < N/2, rows z = 0 and z = N/2
    are mirrored in x, and the four DC/Nyquist corners are made real. Returns P."""

    N = P.shape[0]
    h = N // 2
    m = _neg(N)
    z = np.arange(1, h)
    P[np.ix_(N - z, m)] = np.conj(P[z, :])             # P[N - z, (N - x) % N] = conj(P[z, x])
    x = np.arange(1, h)
    for row in (0, h):
        P[row, N - x] = np.conj(P[row, x])
    for zz in (0, h):
        for xx in (0, h):
            P[zz, xx] = P[zz, xx].real
    return P


def zero_nyquist(P, y):

    """Zero the Nyquist modes of plane y in place (kernel_zero_nyquist): the whole plane if
    y = N/2, otherwise its kx = N/2 column and kz = N/2 row. Real dumps already have these at 0."""

    h = P.shape[0] // 2
    if y == h:
        P[:] = 0
    else:
        P[:, h] = 0
        P[h, :] = 0
    return P


# --------------------------------------------------------------------------------------------
# Full 3D arrays <-> slices (for tests and synthetic inputs)
# --------------------------------------------------------------------------------------------

def slices_from_k(phi_k):

    """Planes y = 0 ... N/2 of a full (N, N, N) Fourier array indexed [x, y, z], each as [z, x]."""

    N = phi_k.shape[0]
    return np.ascontiguousarray(phi_k[:, :N // 2 + 1, :].transpose(1, 2, 0))


def k_from_slices(planes):

    """The full (N, N, N) array [x, y, z] from planes y = 0 ... N/2 ([y][z][x]), the rest by
    Hermitian symmetry."""

    N = planes.shape[1]
    h = N // 2
    full = np.empty((N, N, N), dtype=planes.dtype)
    full[:, :h + 1, :] = planes.transpose(2, 0, 1)
    for y in range(h + 1, N):
        full[:, y, :] = mirror_plane(planes[N - y]).T
    return full


def write_phi_slices(folder, phi_k, float64=True):

    """Write Phi_gaussian_y.{y}, y = 0 ... N/2, from a full Fourier array [x, y, z]."""

    os.makedirs(folder, exist_ok=True)
    for y, P in enumerate(slices_from_k(phi_k)):
        write_slice(phi_path(folder, y), P, float64=float64)


# --------------------------------------------------------------------------------------------
# Parameter file
# --------------------------------------------------------------------------------------------

def _value(tok):
    for conv in (int, float):
        try:
            return conv(tok)
        except ValueError:
            pass
    return tok


def read_par(path):

    """A plain .par file (already expanded from .par2: no #include or @Var@) as a dict.
    'key = value' lines; '#' starts a comment outside quotes; quoted strings lose their quotes;
    numbers become int or float; several space-separated values become a list."""

    params = {}
    with open(path) as f:
        for raw in f:
            line, quote = "", None
            for ch in raw:                                # strip the comment, respecting quotes
                if ch in "\"'" and quote in (None, ch):
                    quote = None if quote else ch
                elif ch == "#" and quote is None:
                    break
                line += ch
            if "=" not in line:
                continue
            key, val = (s.strip() for s in line.split("=", 1))
            if not key:
                continue
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                params[key] = val[1:-1]
            else:
                toks = val.split()
                params[key] = _value(toks[0]) if len(toks) == 1 else [_value(t) for t in toks]
    return params


def kernel_params(path):

    """The keys the kernel step uses, with Kernel_MPI's defaults: BoxSize and NumZRanks (required),
    ZD_PNG_DIR ('png_slices'), ZD_PNG_FileFloat64 (0)."""

    p = read_par(path)
    missing = [k for k in ("BoxSize", "NumZRanks") if k not in p]
    if missing:
        raise KeyError(f"{path} must define {' and '.join(missing)}")
    return dict(BoxSize=float(p["BoxSize"]), NumZRanks=int(p["NumZRanks"]),
                ZD_PNG_DIR=str(p.get("ZD_PNG_DIR", "png_slices")),
                ZD_PNG_FileFloat64=int(p.get("ZD_PNG_FileFloat64", 0)))


# --------------------------------------------------------------------------------------------
# Run file: one .par for the whole collider pipeline (mock -> table -> kernel)
# --------------------------------------------------------------------------------------------

def nu_tag(nu):
    """Short label for file names: 0.6 for light fields, 2j for heavy (nu = i mu)."""
    nu = complex(nu)
    return f"{nu.real:g}" if nu.imag == 0 else f"{nu.imag:g}j"


def _int(v):
    return int(round(float(v)))                       # Zeldovich writes some ints as 12345.


def tokens(v):
    """A run-file value as a list of strings: a list as it is, a string split at spaces and commas
    (so "1.2 2.2j" and "1.2, 2.2j" both give two)."""
    items = v if isinstance(v, list) else str(v).replace(",", " ").split()
    return [str(t) for t in items if str(t)]


def nu_list(v):
    """One or several QSF indices: 1.2, "2.2j", "1.2 2.2j 3j" -> [complex, ...]."""
    nus = [complex(t) for t in tokens(v)]
    if not nus:
        raise ValueError("no nu given")
    return nus


def fnl_list(v):
    """One or several f_NL values: 500, "500 -500" -> [float, ...]."""
    vals = [float(t) for t in tokens(v)]
    if not vals:
        raise ValueError("no f_NL given")
    return vals


def fnl_tag(f_NL):
    """f_NL as PNG_Combine writes it in file names (png_format_fnl): 500, -500, 0.5."""
    return f"{f_NL:.0f}" if f_NL == int(f_NL) and abs(f_NL) < 1e15 else f"{f_NL:g}"


def per_nu(v, nus, what):
    """A per-model run-file value: a template with {nu} (filled in with nu_tag for every nu), or a
    list of as many entries as there are nus (one entry when nu is not set)."""
    items = tokens(v)
    if len(items) == 1 and "{nu}" in items[0]:
        if not nus:
            raise ValueError(f"{what} {items[0]!r} has {{nu}} but Collider_nu is not set")
        return [items[0].replace("{nu}", nu_tag(nu)) for nu in nus]
    if nus and len(items) != len(nus):
        raise ValueError(f"{what} lists {len(items)} entries for {len(nus)} values of Collider_nu")
    return items


# key: (type, default). Zeldovich_MPI's own keys keep their names; ours start Mock_ / Collider_.
# A default of None means "not set" (the script that needs it says so, or uses its own default).
RUN_KEYS = {
    # box and grid, every step
    "BoxSize": (float, None), "NP": (_int, None), "NumZRanks": (_int, 1),
    "ZD_PNG_DIR": ("path", "png_slices"), "ZD_PNG_FileFloat64": (_int, 0),
    # step 1, the Gaussian dump (Mock_*: mock slices, make-gaussian-slices.py, not in this repository)
    "Mock_A": (float, 1.0), "ZD_n_s": (float, 1.0), "Mock_kpivot": (float, 0.05), "ZD_Seed": (_int, 0),
    # step 2, make-collider-table.py (Collider_nu may list several models; see run_params)
    "Collider_nu": (nu_list, None), "Collider_Nb": (_int, None),
    "Collider_kmin": (float, None), "Collider_kmax": (float, None),
    "ZD_k_cutoff": (float, 1.0), "Collider_margin": (float, 1e-3),
    "Collider_slopes": (str, "exact"), "Collider_ends": (str, "clamp"), "Collider_table": (str, None),
    # step 3, Collider_MPI (Collider_precision, Collider_workers: the Python reference pass only)
    "Collider_name": (str, None), "Collider_out_dir": ("path", None),
    "Collider_precision": (str, "single"), "Collider_shells": (str, "fourier"),
    "Collider_workers": (_int, None), "KernelPadM": (_int, None), "Collider_verbose": (_int, 0),
    # load passes (white noise and one load folder per model and f_NL: PNG_Combine)
    "Collider_fNL": (fnl_list, None), "ZD_white_noise_name": (str, None),
}
RUN_CHOICES = {"Collider_slopes": ("exact", "fd"), "Collider_ends": ("clamp", "extrapolate"),
               "Collider_precision": ("single", "double"), "Collider_shells": ("fourier", "real"),
               "Collider_verbose": (0, 1, 2)}


def run_params(path):

    """The run file as a dict over RUN_KEYS (typed, defaults filled in), plus
        N        the grid size, from NP = N^3 (None if NP is not set)
        par_dir  the folder of the file; relative paths (ZD_PNG_DIR, Collider_table,
                 Collider_out_dir) are taken relative to it, so the steps can run from anywhere

    Several collider models in one run: Collider_nu may list several values ("1.2 2.2j 3j"), and is
    then always a list of complex. Collider_table and Collider_name are lists too, one entry per nu:
    give a template with {nu} ("table_nu{nu}_Nb20.npz" -> table_nu1.2_Nb20.npz, ...) or list them
    all. Without nu, Collider_table may list tables directly. Collider_table defaults to
    table_nu<tag>_Nb<Nb>.npz in par_dir; Collider_name to None (the driver names each model
    collider_nu<tag>). Entries are split at spaces and commas, so paths cannot contain those.

    Keys not in RUN_KEYS (the rest of a Zeldovich .par) are ignored. Raises ValueError on a value
    of the wrong type, outside its choices, or a per-model list of the wrong length."""

    raw = read_par(path)
    par_dir = os.path.dirname(os.path.abspath(path))
    p = dict(par_dir=par_dir)
    for key, (conv, default) in RUN_KEYS.items():
        if key not in raw:
            p[key] = default
            continue
        v = raw[key]
        try:
            if conv == "path":
                v = os.path.normpath(os.path.join(par_dir, os.path.expanduser(str(v))))
            else:
                v = conv(v)
        except (TypeError, ValueError):
            raise ValueError(f"{path}: {key} = {raw[key]!r} is not a valid {getattr(conv, '__name__', conv)}")
        if key in RUN_CHOICES and v not in RUN_CHOICES[key]:
            raise ValueError(f"{path}: {key} = {v!r}, must be one of {', '.join(map(str, RUN_CHOICES[key]))}")
        p[key] = v
    if p["ZD_PNG_DIR"] == "png_slices":                       # the default, also relative to par_dir
        p["ZD_PNG_DIR"] = os.path.join(par_dir, "png_slices")

    p["N"] = None
    if p["NP"] is not None:
        N = round(p["NP"] ** (1 / 3))
        if N**3 != p["NP"]:
            raise ValueError(f"{path}: NP = {p['NP']} is not a cube N^3")
        p["N"] = N
    nus = p["Collider_nu"]
    try:
        if p["Collider_table"] is not None:
            p["Collider_table"] = [os.path.normpath(os.path.join(par_dir, os.path.expanduser(t)))
                                   for t in per_nu(p["Collider_table"], nus, "Collider_table")]
        elif nus is not None and p["Collider_Nb"] is not None:
            p["Collider_table"] = [os.path.join(par_dir, f"table_nu{nu_tag(nu)}_Nb{p['Collider_Nb']}.npz")
                                   for nu in nus]
        if p["Collider_name"] is not None:
            p["Collider_name"] = per_nu(p["Collider_name"], nus, "Collider_name")
    except ValueError as e:
        raise ValueError(f"{path}: {e}")
    for key in ("Collider_table", "Collider_name"):
        if p[key] is not None and len(set(p[key])) != len(p[key]):
            raise ValueError(f"{path}: {key} has repeated entries: {p[key]}")
    return p


# --------------------------------------------------------------------------------------------
# Hybrid table, binary form for the C pass (src/collider in Zeldovich-PNG)
# --------------------------------------------------------------------------------------------
#
# One file per model, written next to the .npz with the same stem and the extension .bin.
# Little-endian, no padding between fields:
#
#   offset  type        field
#        0  char[8]     magic "COLLTAB\0"
#        8  int32       version (1); a byte-swapped file reads as 16777216
#       12  int32       header_bytes (128): where the arrays start
#       16  int32       Nb
#       20  int32       ends: 0 clamp, 1 extrapolate
#       24  float64     Re nu
#       32  float64     Im nu
#       40  float64     box the band was set for (NaN: not recorded)
#       48  int64       N the band was set for (0: not recorded)
#       56  char[32]    kernel label, NUL-padded ("qsf", "local (K = 1)", ...)
#       88  (zeros up to header_bytes)
#      128  float64     edges[Nb + 1]
#           float64     alpha[4][Nb][Nb][Nb], C order: index [p][a][b][l], l fastest
#
# alpha is exactly the .npz's: K ~ sum_ab psi_a(k1) psi_b(k2) sum_p alpha[p, a, b, l] u^p.

TABLE_MAGIC = b"COLLTAB\0"
TABLE_VERSION = 1
TABLE_HEADER_BYTES = 128
TABLE_ENDS = ("clamp", "extrapolate")                  # code = position in this tuple
TABLE_LABEL_BYTES = 32

_TABLE_HEADER = np.dtype([("magic", "S8"), ("version", "<i4"), ("header_bytes", "<i4"), ("Nb", "<i4"),
                          ("ends", "<i4"), ("nu_re", "<f8"), ("nu_im", "<f8"), ("box", "<f8"),
                          ("N", "<i8"), ("kernel", f"S{TABLE_LABEL_BYTES}")])


def table_bin_path(npz_path):
    """The binary table that goes with a .npz table: same stem, extension .bin."""
    return os.path.splitext(npz_path)[0] + ".bin"


def table_bin_size(Nb):
    """Size in bytes of a binary table with Nb bins."""
    return TABLE_HEADER_BYTES + 8 * (Nb + 1) + 8 * 4 * Nb**3


def write_table_bin(path, alpha, edges, ends, nu, box=float("nan"), N=0, kernel=""):

    """Write a hybrid table in the binary form above. alpha (4, Nb, Nb, Nb), edges (Nb + 1,)."""

    edges = np.asarray(edges, dtype="<f8")
    alpha = np.ascontiguousarray(alpha, dtype="<f8")
    Nb = edges.size - 1
    if alpha.shape != (4, Nb, Nb, Nb):
        raise ValueError(f"alpha has shape {alpha.shape}, expected (4, {Nb}, {Nb}, {Nb}) for {Nb + 1} edges")
    if ends not in TABLE_ENDS:
        raise ValueError(f"ends must be one of {TABLE_ENDS}, not {ends!r}")
    label = str(kernel).encode()
    if len(label) >= TABLE_LABEL_BYTES:
        raise ValueError(f"kernel label {kernel!r} longer than {TABLE_LABEL_BYTES - 1} bytes")
    nu = complex(nu)

    head = np.zeros(1, dtype=_TABLE_HEADER)
    head[0] = (TABLE_MAGIC, TABLE_VERSION, TABLE_HEADER_BYTES, Nb, TABLE_ENDS.index(ends),
               nu.real, nu.imag, float(box), int(N), label)
    with open(path, "wb") as f:
        f.write(head.tobytes())
        f.write(bytes(TABLE_HEADER_BYTES - _TABLE_HEADER.itemsize))
        f.write(edges.tobytes())
        f.write(alpha.tobytes())


def read_table_bin(path):

    """Read a binary table: dict with alpha, edges, Nb, ends, nu, box, N, kernel."""

    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < TABLE_HEADER_BYTES:
        raise ValueError(f"{path}: {len(raw)} bytes, shorter than the {TABLE_HEADER_BYTES}-byte header")
    h = np.frombuffer(raw, dtype=_TABLE_HEADER, count=1)[0]
    if h["magic"] != TABLE_MAGIC.rstrip(b"\0"):
        raise ValueError(f"{path}: not a collider table (magic {bytes(raw[:8])!r})")
    if h["version"] != TABLE_VERSION:
        raise ValueError(f"{path}: version {h['version']}, this reader knows {TABLE_VERSION}")
    Nb, hb = int(h["Nb"]), int(h["header_bytes"])
    if Nb < 4 or not 0 <= h["ends"] < len(TABLE_ENDS) or hb < _TABLE_HEADER.itemsize:
        raise ValueError(f"{path}: bad header (Nb = {Nb}, ends = {h['ends']}, header_bytes = {hb})")
    if len(raw) != hb + 8 * (Nb + 1) + 8 * 4 * Nb**3:
        raise ValueError(f"{path}: {len(raw)} bytes, expected {hb + 8 * (Nb + 1) + 8 * 4 * Nb**3} for Nb = {Nb}")
    edges = np.frombuffer(raw, dtype="<f8", count=Nb + 1, offset=hb).copy()
    alpha = np.frombuffer(raw, dtype="<f8", count=4 * Nb**3, offset=hb + 8 * (Nb + 1)).reshape(4, Nb, Nb, Nb).copy()
    return dict(alpha=alpha, edges=edges, Nb=Nb, ends=TABLE_ENDS[h["ends"]],
                nu=complex(h["nu_re"], h["nu_im"]), box=float(h["box"]), N=int(h["N"]),
                kernel=h["kernel"].decode())


def table_npz_to_bin(npz_path, out=None):

    """Write the binary form of a .npz hybrid table (default: table_bin_path(npz_path)); returns the path."""

    T = np.load(npz_path)
    if "basis" in T.files and str(T["basis"]) != "hybrid":
        raise ValueError(f"{npz_path}: basis {T['basis']}, only hybrid tables have a binary form")
    out = out or table_bin_path(npz_path)
    write_table_bin(out, T["alpha"], T["edges"], str(T["ends"]), complex(T["nu"]),
                    box=float(T["box"]) if "box" in T.files else float("nan"),
                    N=int(T["N"]) if "N" in T.files else 0,
                    kernel=str(T["kernel"]) if "kernel" in T.files else "")
    return out
